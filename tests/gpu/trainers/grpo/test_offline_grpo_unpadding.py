#!/usr/bin/env python
"""Native FA3/FA2 packed scoring preserves the padded SDPA objective and isolates every document."""

import copy
import functools
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention.backend_setup import ensure_cudnn_sdpa_off_on_affected_hopper
from halo.trainers.grpo.offline.retention import RetentionPrice, SubblockRetention
from halo.trainers.grpo.offline.unpadding import (
    build_offline_packed_rows,
    dispatched_offline_logps,
    packed_offline_logps,
    resolve_offline_unpadding,
    resolve_offline_unpadding_attention,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.offline_unpadding import (
    FloatOutputCausalLM,
    build_offline_batch,
    build_qwen3,
    joined_rows,
    offline_dapo_loss,
    padded_offline_logps,
)


def check_native_scoring(batch_size, price):
    torch.manual_seed(79)
    baseline = FloatOutputCausalLM(build_qwen3(dtype=torch.bfloat16, device="cuda", head_dim=128, heads=4, tied=True))
    candidate = copy.deepcopy(baseline)
    backend = resolve_offline_unpadding_attention(None)
    candidate.inner.config._attn_implementation = backend
    candidate.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    retention = SubblockRetention(
        candidate.inner,
        total_memory=torch.cuda.get_device_properties(0).total_memory,
        price=RetentionPrice(value=price),
    )
    assert resolve_offline_unpadding(
        candidate.inner.config,
        SimpleNamespace(n_gpu=1, bf16=True),
        is_vlm=False,
        peft=False,
        attn_implementation=backend,
    )
    batch = build_offline_batch(batch_size, large=True, device="cuda")
    ids, mask, width = joined_rows(batch)
    packed = build_offline_packed_rows(ids, mask, width)
    expected = padded_offline_logps(baseline, ids, mask, width)
    expected_loss = offline_dapo_loss(expected, batch)
    expected_loss.backward()
    retention.prepare()
    calls, head_rows = [], []
    original = flash_utils.lazy_import_flash_attention

    def traced_import(*args, **kwargs):
        functions, processors = original(*args, **kwargs)
        kernel = functions[1]

        @functools.wraps(kernel)
        def traced_varlen(*fargs, **fkwargs):
            calls.append(
                {
                    key: value.detach().clone() if torch.is_tensor(value) else value
                    for key, value in fkwargs.items()
                    if key in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k", "causal")
                }
            )
            return kernel(*fargs, **fkwargs)

        return (functions[0], traced_varlen, *functions[2:]), processors

    hook = candidate.inner.lm_head.register_forward_pre_hook(lambda m, a: head_rows.append(a[0].shape))
    with mock.patch.object(flash_utils, "lazy_import_flash_attention", traced_import):
        actual = packed_offline_logps(candidate, ids, mask, width)
        actual_loss = offline_dapo_loss(actual, batch)
        retention.capture_pressure()
        actual_loss.backward()
        retention.commit()
    hook.remove()
    assert len(calls) >= candidate.inner.config.num_hidden_layers
    assert head_rows == [(1, int(batch["completion_attention_mask"].sum()), candidate.inner.config.hidden_size)]
    for call in calls:
        assert call["causal"] is True
        assert torch.equal(call["cu_seqlens_q"], packed.rows.kwargs["cu_seq_lens_q"])
        assert torch.equal(call["cu_seqlens_k"], call["cu_seqlens_q"])
        assert call["max_seqlen_q"] == call["max_seqlen_k"] == packed.rows.kwargs["max_length_q"]
    valid = batch["completion_attention_mask"].bool()
    assert actual.dtype == expected.dtype == torch.float32
    # Backend and GEMM shapes change BF16 rounding; the root's FP32 scoring remains unchanged.
    torch.testing.assert_close(actual[valid], expected[valid], atol=0.02, rtol=0)
    torch.testing.assert_close(actual_loss, expected_loss, atol=2e-4, rtol=0.03)
    gradients = []
    for (name, p), (other, q) in zip(baseline.named_parameters(), candidate.named_parameters(), strict=True):
        assert name == other and p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=0.03, msg=name)
        gradients.append((p.grad.flatten().float(), q.grad.flatten().float()))
    a, b = (torch.cat([pair[i] for pair in gradients]) for i in (0, 1))
    assert F.cosine_similarity(a, b, dim=0) > 0.999
    assert 0.98 < (b.norm() / a.norm()) < 1.02


def check_document_isolation():
    torch.manual_seed(83)
    backend = resolve_offline_unpadding_attention(None)
    model = FloatOutputCausalLM(
        build_qwen3(dtype=torch.bfloat16, device="cuda", head_dim=128, heads=4, tied=True, attention=backend)
    )
    model.eval()
    batch = build_offline_batch(8, large=True, device="cuda")
    ids, mask, width = joined_rows(batch)
    hidden = []
    hook = model.inner.model.register_forward_hook(
        lambda m, a, output: hidden.append(output.last_hidden_state.detach().clone())
    )
    with torch.no_grad():
        expected = packed_offline_logps(model, ids, mask, width)
        changed = ids.clone()
        changed[0] = changed[0] % 63 + 1
        actual = packed_offline_logps(model, changed, mask, width)
    hook.remove()
    first_end = int(mask[0].sum())
    assert torch.equal(expected[1:], actual[1:])
    assert torch.equal(hidden[0][:, first_end:], hidden[1][:, first_end:])
    assert not torch.equal(hidden[0][:, :first_end], hidden[1][:, :first_end])


def check_alternating_dispatch(price):
    torch.manual_seed(101)
    baseline = FloatOutputCausalLM(build_qwen3(dtype=torch.bfloat16, device="cuda", head_dim=128, heads=4, tied=True))
    candidate = copy.deepcopy(baseline)
    candidate.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    retention = SubblockRetention(
        candidate.inner,
        total_memory=torch.cuda.get_device_properties(0).total_memory,
        price=RetentionPrice(value=price),
    )
    backend = resolve_offline_unpadding_attention(None)
    assert backend == "flash_attention_3"
    calls = []
    original = flash_utils.lazy_import_flash_attention

    def traced_import(*args, **kwargs):
        functions, processors = original(*args, **kwargs)
        kernel = functions[1]

        @functools.wraps(kernel)
        def varlen(*a, **k):
            calls.append(k)
            return kernel(*a, **k)

        return (functions[0], varlen, *functions[2:]), processors

    for batch_size in (1, 8, 1, 8):
        batch = build_offline_batch(batch_size, large=True, device="cuda")
        ids, mask, width = joined_rows(batch)
        expected = padded_offline_logps(baseline, ids, mask, width)
        expected_loss = offline_dapo_loss(expected, batch)
        expected_loss.backward()
        retention.prepare()
        count = len(calls)
        with mock.patch.object(flash_utils, "lazy_import_flash_attention", traced_import):
            actual = dispatched_offline_logps(candidate, ids, mask, width, varlen_attention=backend)
            actual_loss = offline_dapo_loss(actual, batch)
            assert candidate.config._attn_implementation == ("sdpa" if batch_size == 1 else backend)
            actual_loss.backward()
        assert (len(calls) == count) if batch_size == 1 else (len(calls) > count)
        active = batch["completion_attention_mask"].bool()
        torch.testing.assert_close(actual[active], expected[active], atol=0.02, rtol=0)
        torch.testing.assert_close(actual_loss, expected_loss, atol=2e-4, rtol=0.03)
        pairs = []
        for (name, p), (other, q) in zip(baseline.named_parameters(), candidate.named_parameters(), strict=True):
            assert name == other and p.grad is not None and q.grad is not None
            torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=0.03, msg=name)
            pairs.append((p.grad.flatten().float(), q.grad.flatten().float()))
        a, b = (torch.cat([x[j] for x in pairs]) for j in (0, 1))
        assert F.cosine_similarity(a, b, dim=0) > 0.999
        assert 0.98 < b.norm() / a.norm() < 1.02
        baseline.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)


@gpu_test_main(exact_world_size=1, prefix="offline_unpadding", partial_state=False)
def run(ctx):
    ensure_cudnn_sdpa_off_on_affected_hopper()
    torch.set_float32_matmul_precision("highest")
    checks = {}
    for price in (1e-6, 0.75, 2.0):
        record_check(checks, f"alternating_sdpa_varlen_{price}", functools.partial(check_alternating_dispatch, price))
    for batch in (1, 8):
        for price in (1e-6, 0.75, 2.0):
            record_check(
                checks, f"batch{batch}_retention{price}", functools.partial(check_native_scoring, batch, price)
            )
    record_check(checks, "documents_are_exactly_isolated", check_document_isolation)
    return {"checks": checks, "metrics": {"attention": resolve_offline_unpadding_attention(None)}}


if __name__ == "__main__":
    run()
