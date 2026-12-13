#!/usr/bin/env python
"""Hopper descriptor refresh, immutable legacy kernel, and cache invalidation without a CUDA device."""

import ast
import collections
import copy
import types

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16 as adam
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import _fp32, per_parameter_step
from tests.common.repo import probe_findings

_MARKER = "HOPPER_ADAM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.optimizers.test_adamw_bf16_hopper import interpreted_mismatches
print({_MARKER!r} + "|".join(interpreted_mismatches()))
"""


def interpreted_mismatches():
    findings = []
    names = [0, (1 << 63) - 1, 1 << 63, (1 << 64) - 1]
    signed = [n if n < (1 << 63) else n - (1 << 64) for n in names]
    index = torch.zeros(8, 4, dtype=torch.int64)
    index[7] = torch.tensor(signed)
    hparams = torch.empty(8, 4)
    scalars = (0.9, 0.999, 0.01, 0.5, 1e-8, 0.999, 1.0 - 0.9, 1.0 - 0.999)
    for step in (1, 5, (1 << 31) + 7, (1 << 40) + 13):
        adam._refresh_hopper_tables[(1,)](index, hparams, 4, step, *map(_fp32, scalars), BLOCK=256)
        expected = [sr_seed_pair(adam._SR_KEY, step, name)[0] for name in names]
        if index[adam._ROW_SEED.value].tolist() != expected:
            findings.append(f"unsigned names/step {step}")
        if not torch.equal(hparams, torch.tensor(scalars).reshape(8, 1).expand(8, 4)):
            findings.append(f"scalars/step {step}")

    generator = torch.Generator().manual_seed(17)
    sizes = (128, 1024, 17408, 1025)
    original = [torch.randn(n, generator=generator).bfloat16() for n in sizes]
    fused = [(p.clone(), torch.zeros_like(p), torch.zeros_like(p)) for p in original]
    oracle = [(p.clone(), torch.zeros_like(p), torch.zeros_like(p)) for p in original]
    for grad_dtype in (torch.bfloat16, torch.float32):
        for step in range(1, 6):
            group = {"lr": 0.003 / step, "betas": (0.9, 0.99999), "eps": 1e-8, "weight_decay": 0.1}
            hp = (*adam._step_hparams(group, step), 1.0 - group["betas"][0], 1.0 - group["betas"][1])
            updates = collections.defaultdict(list)
            scale = torch.tensor(0.3) if step == 3 else None
            for i, ((p, ea, easq), (op, oea, oeasq), n) in enumerate(zip(fused, oracle, sizes, strict=True)):
                grad = torch.randn(n, generator=generator).to(grad_dtype)
                name = sr_param_index(f"weight{i}")
                seed = sr_seed_pair(adam._SR_KEY, step, name)[0]
                tensors = (p, grad, ea, easq)
                update = adam._FusedUpdate(p, tensors, hp, seed, adam._divisibility(tensors))
                updates[update.group_key].append((update, name))
                per_parameter_step(op, grad, oea, oeasq, *hp[2:6], *hp[:2], seed, scale)
            for members in updates.values():
                batch, hashes = zip(*members, strict=True)
                table, values, programs = adam._launch_tables(batch)
                signed = [n if n < (1 << 63) else n - (1 << 64) for n in hashes]
                table = torch.cat((table, torch.tensor([signed], dtype=torch.int64)))
                adam._refresh_hopper_tables[(1,)](table, values, len(batch), step, *map(_fp32, hp), BLOCK=256)
                adam._launch_fused(batch, table, values, programs, scale, None, adam._HOPPER_TENSORS_PER_LAUNCH)
            for i, (got, want) in enumerate(zip(fused, oracle, strict=True)):
                for role, (a, b) in enumerate(zip(got, want, strict=True)):
                    if not torch.equal(a, b):
                        findings.append(f"{grad_dtype}/step {step}/tensor {i}/role {role}")
    return findings


def test_refresh_matches_name_step_seeds_and_per_parameter_updates_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self):
        return True


def test_hopper_gate_requires_physical_cuda_and_sm90(monkeypatch):
    adam._uses_hopper_tables.cache_clear()
    try:
        for capability, expected in (((9, 0), True), ((10, 0), False), ((10, 3), False), ((7, 5), False)):
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
            adam._uses_hopper_tables.cache_clear()
            assert adam._uses_hopper_tables(torch.device("cuda", 0)) is expected
            assert not adam._uses_hopper_tables(torch.device("cpu"))
    finally:
        adam._uses_hopper_tables.cache_clear()


def test_cache_reuses_geometry_but_invalidates_active_mask_names_and_state(monkeypatch):
    monkeypatch.setattr(adam, "_uses_hopper_tables", lambda device: True)
    calls = []

    def launch(updates, names, step, previous, scale, skip):
        signature = adam._hopper_signature(updates, names)
        rebuilt = previous is None or previous.signature != signature
        calls.append((step, tuple(names), rebuilt))
        return types.SimpleNamespace(signature=signature), rebuilt

    monkeypatch.setattr(adam, "_hopper_fused_step", launch)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(3)]
    grads = [torch.ones_like(p) for p in params]
    optimizer = adam.AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], use_hopper_tables=True)
    for p, g in zip(params, grads, strict=True):
        p.grad = g
    for step in range(1, 6):
        optimizer.param_groups[0]["lr"] = 0.01 / step
        optimizer.step()
        assert optimizer._hopper_table_builds == 1
    params[1].grad = None
    optimizer.step()
    assert optimizer.state[params[1]]["step"] == 6
    assert optimizer._hopper_table_builds == 2
    params[1].grad = grads[1]
    optimizer.step()
    assert optimizer._hopper_table_builds == 3
    params[0].grad = grads[0].clone()
    optimizer.step()
    assert optimizer._hopper_table_builds == 4
    optimizer.param_groups[0]["param_names"][0] = "renamed"
    optimizer.step()
    assert optimizer._hopper_table_builds == 5
    saved = copy.deepcopy(optimizer.state_dict())
    assert set(saved) == {"state", "param_groups"}
    optimizer.load_state_dict(saved)
    optimizer.step()
    assert optimizer._hopper_table_builds == 6
    assert len(optimizer._hopper_tables) == 1
    assert all(not rebuilt for _, _, rebuilt in calls[1:5])


def test_signature_contains_no_tensor_references():
    p = torch.zeros(32, dtype=torch.bfloat16)
    tensors = (p, torch.ones_like(p), torch.zeros_like(p), torch.zeros_like(p))
    update = adam._FusedUpdate(p, tensors, (), 1, adam._divisibility(tensors))
    signature = adam._hopper_signature([update], [sr_param_index("weight")])
    # Literal round-trip rejects hidden tensors/updates and leaves no reference retaining an old gradient.
    assert ast.literal_eval(repr(signature)) == signature


@pytest.mark.parametrize("role", ["parameter", "gradient", "moment"])
def test_aliasing_updates_keep_legacy_order(monkeypatch, role):
    monkeypatch.setattr(adam, "_uses_hopper_tables", lambda device: True)
    storage = torch.zeros(96, dtype=torch.bfloat16)
    first = nn.Parameter(storage[:64])
    second = nn.Parameter(storage[32:]) if role == "parameter" else nn.Parameter(torch.zeros(64).bfloat16())
    first.grad, second.grad = torch.ones_like(first), torch.ones_like(second)
    state = {}
    if role == "gradient":
        second.grad = first.detach()
    if role == "moment":
        state[second] = {"exp_avg": first.detach(), "exp_avg_sq": torch.zeros_like(second)}
    assert adam._hopper_safe_devices([{"params": [first, second]}], state) == set()
    second = nn.Parameter(torch.zeros(64).bfloat16())
    second.grad = first.grad  # Sharing a read-only gradient is safe.
    assert adam._hopper_safe_devices([{"params": [first, second]}], {}) == {torch.device("cpu")}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
