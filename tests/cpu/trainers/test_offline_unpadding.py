"""Compaction preserves targets, RoPE inputs, DAPO weighting, gradients and document isolation."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from halo.env import offline_unpadding_mode
from halo.trainers.grpo.objective.offline_loss import offline_loss_normalizer
from halo.trainers.grpo.offline import unpadding
from halo.trainers.grpo.offline.retention import RetentionPrice, SubblockRetention
from tests.common.offline_unpadding import (
    SegmentedSDPAReference,
    build_offline_batch,
    build_qwen3,
    joined_rows,
    offline_dapo_loss,
    padded_offline_logps,
)


@pytest.mark.parametrize("batch_size", [1, 8])
def test_skewed_geometry_matches_padded_targets_and_positions(batch_size):
    batch = build_offline_batch(batch_size, large=True)
    ids, mask, width = joined_rows(batch)
    packed = unpadding.build_offline_packed_rows(ids, mask, width)
    lengths = mask.sum(dim=1)
    counts = batch["completion_attention_mask"].sum(dim=1)
    expected_ids = torch.cat([row[valid.bool()] for row, valid in zip(ids, mask, strict=True)])
    expected_positions = torch.cat([torch.arange(ids.size(1))[valid.bool()] for valid in mask])
    targets = torch.cat(
        [
            row[valid.bool()]
            for row, valid in zip(batch["completion_input_ids"], batch["completion_attention_mask"], strict=True)
        ]
    )
    assert torch.equal(packed.rows.input_ids[0], expected_ids)
    assert torch.equal(packed.rows.position_ids[0], expected_positions)
    assert torch.equal(packed.targets[0], targets)
    assert torch.equal(packed.rows.input_ids[:, packed.rows.hidden_index + 1], packed.targets)
    cu = packed.rows.kwargs["cu_seq_lens_q"]
    assert cu.dtype == torch.int32 and cu is packed.rows.kwargs["cu_seq_lens_k"]
    assert torch.equal(cu.long(), torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)]))
    assert packed.rows.kwargs["max_length_q"] == packed.rows.kwargs["max_length_k"] == int(lengths.max())
    assert torch.equal(
        batch["advantage"][packed.completion_index // width], torch.repeat_interleave(batch["advantage"], counts)
    )
    baseline = offline_loss_normalizer(
        counts.float(), batch["group_size"], loss_type="dapo", max_completion_length=width
    )
    expected = (counts.float() / batch["group_size"].float()).sum()
    assert torch.equal(baseline, expected)


@pytest.mark.parametrize("batch_size,large", [(1, True), (8, True)])
@pytest.mark.parametrize("price", [1e-6, 0.75, 2.0])
def test_fp32_loss_and_all_gradients_match_with_retention(batch_size, large, price):
    torch.manual_seed(71)
    baseline = SegmentedSDPAReference(build_qwen3())
    candidate = copy.deepcopy(baseline)
    candidate.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    retention = SubblockRetention(candidate.inner, total_memory=100, price=RetentionPrice(value=price))
    batch = build_offline_batch(batch_size, large=large)
    inputs = joined_rows(batch)
    expected_logps = padded_offline_logps(baseline, *inputs)
    expected_loss = offline_dapo_loss(expected_logps, batch)
    expected_loss.backward()
    retention.prepare()
    actual_logps = unpadding.packed_offline_logps(candidate, *inputs)
    actual_loss = offline_dapo_loss(actual_logps, batch)
    with (
        mock.patch.object(torch.cuda, "memory_allocated", return_value=25),
        mock.patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=AssertionError("peak reset")),
    ):
        retention.capture_pressure()
        actual_loss.backward()
        retention.commit()
    valid = batch["completion_attention_mask"].bool()
    assert actual_logps.dtype == expected_logps.dtype == torch.float32
    assert (actual_logps[valid] - expected_logps[valid]).abs().max() < 1e-5
    assert (actual_loss - expected_loss).abs() < 1e-5
    for (name, p), (other, q) in zip(baseline.named_parameters(), candidate.named_parameters(), strict=True):
        assert name == other and p.grad is not None and q.grad is not None
        assert (p.grad - q.grad).abs().max() < 1e-5, name


def test_head_receives_only_completion_rows_and_documents_are_isolated():
    torch.manual_seed(73)
    model = SegmentedSDPAReference(build_qwen3()).eval()
    batch = build_offline_batch(8)
    ids, mask, width = joined_rows(batch)
    body, head_shapes = [], []
    body_hook = model.inner.model.register_forward_hook(
        lambda m, a, output: body.append(output.last_hidden_state.detach().clone())
    )
    head_hook = model.inner.lm_head.register_forward_pre_hook(lambda m, a: head_shapes.append(a[0].shape))
    with torch.no_grad():
        expected = unpadding.packed_offline_logps(model, ids, mask, width)
        changed = ids.clone()
        changed[0] = (changed[0] % 63) + 1
        actual = unpadding.packed_offline_logps(model, changed, mask, width)
    body_hook.remove()
    head_hook.remove()
    assert all(s[:2] == (1, int(batch["completion_attention_mask"].sum())) for s in head_shapes)
    assert torch.equal(expected[1:], actual[1:])
    first_end = int(mask[0].sum())
    assert torch.equal(body[0][:, first_end:], body[1][:, first_end:])
    assert not torch.equal(body[0][:, :first_end], body[1][:, :first_end])


def test_bf16_compaction_preserves_fp32_scoring_and_gradients():
    torch.manual_seed(101)
    baseline = SegmentedSDPAReference(build_qwen3(dtype=torch.bfloat16, tied=True))
    candidate = copy.deepcopy(baseline)
    retention = SubblockRetention(candidate.inner, total_memory=100, price=RetentionPrice(value=0.75))
    batch = build_offline_batch(8)
    inputs = joined_rows(batch)
    expected = padded_offline_logps(baseline, *inputs)
    expected_loss = offline_dapo_loss(expected, batch)
    expected_loss.backward()
    retention.prepare()
    actual = unpadding.packed_offline_logps(candidate, *inputs)
    actual_loss = offline_dapo_loss(actual, batch)
    actual_loss.backward()
    valid = batch["completion_attention_mask"].bool()
    assert expected.dtype == actual.dtype == torch.float32
    torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0.02)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0.03, atol=2e-4)
    for (name, p), (other, q) in zip(baseline.named_parameters(), candidate.named_parameters(), strict=True):
        assert name == other and p.grad is not None and q.grad is not None
        torch.testing.assert_close(q.grad, p.grad, rtol=0.03, atol=2e-3, msg=name)


@pytest.mark.parametrize("batch_size", [1, 8])
def test_empty_completion_loss_stays_connected(batch_size):
    model = SegmentedSDPAReference(build_qwen3())
    batch = build_offline_batch(batch_size)
    batch["completion_attention_mask"].zero_()
    actual = unpadding.packed_offline_logps(model, *joined_rows(batch))
    loss = offline_dapo_loss(actual, batch)
    assert loss.item() == 0 and loss.requires_grad
    loss.backward()
    assert all(p.grad is not None and not bool(p.grad.any()) for p in model.parameters())


def test_holes_and_empty_prompts_are_refused():
    ids, mask, width = joined_rows(build_offline_batch(8))
    mask[0, -width - 2] = 0
    with pytest.raises(ValueError, match="contiguous"):
        unpadding.build_offline_packed_rows(ids, mask, width)
    mask[:, :-width] = 0
    with pytest.raises(ValueError, match="nonempty left-padded prompts"):
        unpadding.build_offline_packed_rows(ids, mask, width)


def test_env_modes_and_configuration_gate(monkeypatch):
    config = SimpleNamespace(model_type="qwen3", attention_dropout=0.0)
    args = SimpleNamespace(n_gpu=1, bf16=True)
    monkeypatch.setattr(unpadding, "supports_flash_attention", lambda: True)
    monkeypatch.setenv("HALO_OFFLINE_UNPADDING", "auto")
    assert unpadding.resolve_offline_unpadding(config, args, is_vlm=False, peft=False)
    for name, value in (
        ("kl_beta", 0.1),
        ("use_chunked_grpo_logprobs", True),
        ("torch_compile", True),
        ("gradient_accumulation_steps", 2),
        ("n_gpu", 2),
    ):
        changed = copy.copy(args)
        setattr(changed, name, value)
        assert not unpadding.resolve_offline_unpadding(config, changed, is_vlm=False, peft=False)
    assert not unpadding.resolve_offline_unpadding(config, args, is_vlm=True, peft=False)
    assert not unpadding.resolve_offline_unpadding(config, args, is_vlm=False, peft=True)
    assert not unpadding.resolve_offline_unpadding(config, args, is_vlm=False, peft=False, lowp=True)
    other = SimpleNamespace(model_type="gemma", rope_parameters=object())
    assert not unpadding.resolve_offline_unpadding(other, args, is_vlm=False, peft=False)
    dynamic = SimpleNamespace(model_type="qwen3", attention_dropout=0.0, rope_parameters={"rope_type": "dynamic"})
    assert not unpadding.resolve_offline_unpadding(dynamic, args, is_vlm=False, peft=False)
    assert not unpadding.resolve_offline_unpadding(config, args, is_vlm=False, peft=False, attn_implementation="sdpa")
    monkeypatch.setenv("HALO_OFFLINE_UNPADDING", "on")
    with pytest.raises(ValueError, match="varlen"):
        unpadding.resolve_offline_unpadding(config, args, is_vlm=False, peft=False, attn_implementation="sdpa")
    monkeypatch.setenv("HALO_OFFLINE_UNPADDING", "invalid")
    with pytest.raises(ValueError, match="auto, on or off"):
        offline_unpadding_mode()
    monkeypatch.setenv("HALO_OFFLINE_UNPADDING", "off")
    assert not unpadding.resolve_offline_unpadding(None, None, is_vlm=True, peft=True)


def test_attention_selection_requires_selected_varlen_build(monkeypatch):
    selected = []
    monkeypatch.setattr(unpadding, "flash_kernel", lambda name, **kw: selected.append((name, kw)))
    for backend in ("flash_attention_3", "flash_attention_2"):
        monkeypatch.setattr(unpadding, "preferred_flash_impl", lambda **kw: backend)
        assert unpadding.resolve_offline_unpadding_attention(None) == backend
        assert selected[-1] == (backend, {"varlen": True})
    monkeypatch.setattr(unpadding, "flash_kernel", mock.Mock(side_effect=ImportError("missing varlen")))
    with pytest.raises(ImportError, match="missing varlen"):
        unpadding.resolve_offline_unpadding_attention("flash_attention_3")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
