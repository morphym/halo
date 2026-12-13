"""Offline deferred clipping preserves torch's norm rounding, stochastic updates and single-row dispatch math."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import modeling_utils
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from halo.env import offline_step_mode
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.offline.retention import RetentionPrice, SubblockRetention
from halo.trainers.grpo.offline.step_optimizer import defer_offline_clip, resolve_offline_step
from halo.trainers.grpo.offline.unpadding import dispatched_offline_logps
from tests.common.offline_unpadding import (
    SegmentedSDPAReference,
    build_offline_batch,
    build_qwen3,
    joined_rows,
    offline_dapo_loss,
    padded_offline_logps,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_five_deferred_clips_match_original_norms_and_optimizer_updates(dtype):
    torch.manual_seed(63)
    left = [torch.nn.Parameter(torch.randn(n, dtype=dtype)) for n in (8, 17, 513)]
    right = [torch.nn.Parameter(p.detach().clone()) for p in left]
    a = AdamWBF16([(f"w{i}", p) for i, p in enumerate(left)], use_triton=False, weight_decay=0.1)
    b = AdamWBF16([(f"w{i}", p) for i, p in enumerate(right)], use_triton=False, weight_decay=0.1)
    assert not a._use_hopper_tables and not b._use_hopper_tables
    for step in range(5):
        for p, q in zip(left, right, strict=True):
            p.grad = torch.full_like(p, 2.5 + step * 0.1)
            q.grad = p.grad.clone()
        original = torch.nn.utils.clip_grad_norm_(left, 1.0)
        with (
            mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host scalar read")),
            mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host copy")),
        ):
            actual = defer_offline_clip(b, right, 1.0)
        assert actual.ndim == 0 and actual.dtype == original.dtype and torch.equal(actual, original)
        assert torch.equal(b._grad_scale, torch.clamp(1.0 / (original + 1e-6), max=1.0).float())
        a.step()
        b.step()
        for p, q in zip(left, right, strict=True):
            assert torch.equal(p, q)
            for key in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(a.state[p][key], b.state[q][key])
        a.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in left + right)


def test_deferred_clip_rejects_an_optimizer_parameter_mismatch():
    p, q = (torch.nn.Parameter(torch.ones(8)) for _ in range(2))
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    opt = AdamWBF16([("p", p)])
    with pytest.raises(ValueError, match="exactly the optimizer"):
        defer_offline_clip(opt, [p, q], 1.0)


def test_step_mode_is_only_enabled_for_the_narrow_offline_hopper_run(monkeypatch):
    args = SimpleNamespace(
        bf16=True,
        fp16=False,
        gradient_accumulation_steps=1,
        logging_steps=1,
        logging_strategy="steps",
        optim="adamw_torch_fused",
    )
    monkeypatch.setenv("HALO_OFFLINE_STEP", "auto")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (9, 0))
    assert resolve_offline_step(args, unpadded=True, device=torch.device("cuda"))
    assert not resolve_offline_step(args, unpadded=True, device=torch.device("cuda"), bf16_optimizer=False)
    assert not resolve_offline_step(args, unpadded=False, device=torch.device("cuda"))
    assert not resolve_offline_step(args, unpadded=True, device=torch.device("cpu"))
    monkeypatch.setenv("HALO_OFFLINE_STEP", "on")
    with pytest.raises(ValueError, match="single-Hopper"):
        resolve_offline_step(args, unpadded=False, device=torch.device("cuda"))
    monkeypatch.setenv("HALO_OFFLINE_STEP", "off")
    assert not resolve_offline_step(None, unpadded=False, device=torch.device("cpu"))
    monkeypatch.setenv("HALO_OFFLINE_STEP", "invalid")
    with pytest.raises(ValueError, match="auto, on or off"):
        offline_step_mode()


@pytest.mark.parametrize("price", [1e-6, 0.75, 2.0])
def test_alternating_single_sdpa_and_packed_flash_dispatch_preserves_loss_and_gradients(monkeypatch, price):
    monkeypatch.setitem(
        modeling_utils.ALL_ATTENTION_FUNCTIONS._global_mapping, "flash_attention_3", sdpa_attention_forward
    )
    torch.manual_seed(71)
    baseline = SegmentedSDPAReference(build_qwen3())
    model = copy.deepcopy(baseline)
    model.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    retention = SubblockRetention(model.inner, total_memory=100, price=RetentionPrice(value=price))
    for batch_size in (1, 8, 1, 8):
        batch = build_offline_batch(batch_size)
        ids, mask, width = joined_rows(batch)
        expected = padded_offline_logps(baseline, ids, mask, width)
        expected_loss = offline_dapo_loss(expected, batch)
        expected_loss.backward()
        retention.prepare()
        got = dispatched_offline_logps(model, ids, mask, width, varlen_attention="flash_attention_3")
        assert model.config._attn_implementation == ("sdpa" if batch_size == 1 else "flash_attention_3")
        got_loss = offline_dapo_loss(got, batch)
        got_loss.backward()
        active = batch["completion_attention_mask"].bool()
        torch.testing.assert_close(got[active], expected[active], atol=1e-5, rtol=0)
        torch.testing.assert_close(got_loss, expected_loss, atol=1e-5, rtol=0)
        for (n, p), (other, q) in zip(baseline.named_parameters(), model.named_parameters(), strict=True):
            assert n == other
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=0, msg=n)
        baseline.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
