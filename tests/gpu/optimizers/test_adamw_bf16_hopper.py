#!/usr/bin/env python
"""Persistent tables match legacy single-tensor CUDA updates, including exact SR and cache invalidation."""

import copy
import gc
import sys
import weakref
from unittest import mock

import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16 as adam
from halo.trainers.grpo.offline.step_optimizer import defer_offline_clip
from tests.common.harness import gpu_test_main, record_check


def _build():
    generator = torch.Generator().manual_seed(13)
    shapes = ((128,), (33, 65), (512, 256), (17408,), (0,), *((32,) for _ in range(300)))
    params = [nn.Parameter(torch.randn(shape, generator=generator).cuda().bfloat16()) for shape in shapes]
    groups = [
        {"params": params[:3], "param_names": [f"weight{i}" for i in range(3)], "weight_decay": 0.1},
        {
            "params": params[3:],
            "param_names": [f"weight{i}" for i in range(3, len(params))],
            "weight_decay": 0.0,
            "lr": 0.003,
        },
    ]
    return adam.AdamWBF16(groups, lr=0.01, use_hopper_tables=True), params


def _equal(left, right, a, b):
    for i, (p, q) in enumerate(zip(a, b, strict=True)):
        assert torch.equal(p, q), f"parameter {i}"
        assert left.state[p]["step"] == right.state[q]["step"], f"step {i}"
        for role in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(left.state[p][role], right.state[q][role]), f"{role} {i}"


def test_five_steps_reuse_tables_and_match_legacy_bits():
    single, a = _build()
    cached, b = _build()
    generator = torch.Generator(device="cuda").manual_seed(91)
    grads_a, grads_b = [torch.empty_like(p) for p in a], [torch.empty_like(p) for p in b]
    original_tables = None
    original_builds = None
    for step in range(1, 10):
        absent = step == 6
        for i, (p, q) in enumerate(zip(a, b, strict=True)):
            values = torch.randn(p.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
            grads_a[i].copy_(values)
            grads_b[i].copy_(values)
            p.grad = None if absent and i == 0 else grads_a[i]
            q.grad = None if absent and i == 0 else grads_b[i]
        for optimizer in (single, cached):
            optimizer.param_groups[0]["lr"] = 0.01 / step
            if step == 3:
                optimizer.defer_grad_scale(torch.tensor(0.3, device="cuda"))
        with mock.patch.object(adam, "_uses_hopper_tables", return_value=False):
            single.step()
        # The same kernel is exercised on T4 as a cheap parity check; production dispatch enables only SM90.
        with (
            mock.patch.object(adam, "_uses_hopper_tables", return_value=True),
            mock.patch.object(adam, "_launch_tables", wraps=adam._launch_tables) as builder,
        ):
            cached.step()
        torch.cuda.synchronize()
        _equal(single, cached, a, b)
        tables = {
            key: (entry.index.data_ptr(), entry.hparams.data_ptr()) for key, entry in cached._hopper_tables.items()
        }
        if step == 1:
            original_builds, original_tables = cached._hopper_table_builds, tables
            assert original_builds > 0 and builder.call_count == original_builds
        elif step <= 5:
            assert cached._hopper_table_builds == original_builds and builder.call_count == 0
            assert tables == original_tables
        elif step in (6, 7):
            assert builder.call_count > 0, "the active-mask change was not observed"
        if step == 7:
            for optimizer in (single, cached):
                optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        if step == 8:
            assert builder.call_count > 0, "restored moment storage was not observed"
            for i in range(len(b)):
                moved_a, moved_b = grads_a[i].clone(), grads_b[i].clone()
                if moved_b.numel():
                    assert moved_b.data_ptr() != grads_b[i].data_ptr()
                grads_a[i], grads_b[i] = moved_a, moved_b
        if step == 9:
            assert builder.call_count > 0, "changed gradient addresses were not observed"

    before_a = [p.detach().clone() for p in a]
    before_b = [p.detach().clone() for p in b]
    for optimizer in (single, cached):
        optimizer.skip_next_step_if(torch.tensor(True, device="cuda"))
    with mock.patch.object(adam, "_uses_hopper_tables", return_value=False):
        single.step()
    with mock.patch.object(adam, "_uses_hopper_tables", return_value=True):
        cached.step()
    torch.cuda.synchronize()
    for optimizer in (single, cached):
        optimizer.settle_step(True)
    _equal(single, cached, a, b)
    assert all(torch.equal(p, old) for p, old in zip(a, before_a, strict=True))
    assert all(torch.equal(p, old) for p, old in zip(b, before_b, strict=True))
    with mock.patch.object(adam, "_uses_hopper_tables", return_value=False):
        single.step()
    with mock.patch.object(adam, "_uses_hopper_tables", return_value=True):
        cached.step()
    torch.cuda.synchronize()
    _equal(single, cached, a, b)


def test_cached_tables_do_not_keep_discarded_gradients_alive():
    param = nn.Parameter(torch.ones(32, device="cuda", dtype=torch.bfloat16))
    optimizer = adam.AdamWBF16([("weight", param)], use_hopper_tables=True)
    gradient = torch.ones_like(param)
    reference = weakref.ref(gradient)
    param.grad = gradient
    with mock.patch.object(adam, "_uses_hopper_tables", return_value=True):
        optimizer.step()
    torch.cuda.synchronize()
    param.grad = None
    del gradient
    gc.collect()
    assert reference() is None, "a persistent table retained a full gradient tensor"


def test_aliasing_parameter_views_preserve_single_tensor_order():
    optimizers, members = [], []
    for _ in range(2):
        storage = torch.linspace(-0.3, 0.3, 96, device="cuda").bfloat16()
        params = [nn.Parameter(storage[:64]), nn.Parameter(storage[32:])]
        optimizers.append(adam.AdamWBF16([("left", params[0]), ("right", params[1])], use_hopper_tables=True))
        members.append(params)
    for step in range(1, 6):
        for params in members:
            for i, p in enumerate(params):
                p.grad = torch.full_like(p, 0.01 * (step + i))
        with mock.patch.object(adam, "_uses_hopper_tables", return_value=False):
            optimizers[0].step()
        with mock.patch.object(adam, "_uses_hopper_tables", return_value=True):
            optimizers[1].step()
        torch.cuda.synchronize()
        _equal(*optimizers, *members)
    assert optimizers[1]._hopper_table_builds == 0


def test_deferred_clipping_matches_single_tensor_updates():
    single, left = _build()
    cached, right = _build()
    single._use_hopper_tables = False
    generator = torch.Generator(device="cuda").manual_seed(71)
    a, b = [torch.empty_like(p) for p in left], [torch.empty_like(p) for p in right]
    builds = None
    for step in range(1, 6):
        for i, (p, q) in enumerate(zip(left, right, strict=True)):
            values = torch.randn(p.shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.15
            a[i].copy_(values)
            b[i].copy_(values)
            p.grad, q.grad = a[i], b[i]
        expected_norm = torch.nn.utils.clip_grad_norm_(left, 1.0)
        got_norm = defer_offline_clip(cached, right, 1.0)
        assert 50 < float(got_norm) < 80
        assert torch.equal(expected_norm, got_norm)
        expected_coefficient = torch.clamp(1.0 / (expected_norm + 1e-6), max=1.0)
        assert torch.equal(cached._grad_scale, expected_coefficient.float())
        single.step()
        with mock.patch.object(adam, "_uses_hopper_tables", return_value=True):
            cached.step()
        torch.cuda.synchronize()
        _equal(single, cached, left, right)
        if step == 1:
            builds = cached._hopper_table_builds
            assert builds > 0
        else:
            assert cached._hopper_table_builds == builds
    single.zero_grad(set_to_none=True)
    cached.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in left + right)


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_hopper", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "deferred_clip_exact_updates_and_reuse", test_deferred_clipping_matches_single_tensor_updates)
    record_check(checks, "exact_steps_and_table_reuse", test_five_steps_reuse_tables_and_match_legacy_bits)
    record_check(checks, "discarded_gradients_released", test_cached_tables_do_not_keep_discarded_gradients_alive)
    record_check(checks, "aliasing_keeps_legacy_order", test_aliasing_parameter_views_preserve_single_tensor_order)
    return {"checks": checks, "metrics": {"table_width": adam._HOPPER_TENSORS_PER_LAUNCH}}


if __name__ == "__main__":
    if torch.cuda.get_device_capability() not in ((7, 5), (9, 0)):
        print("SKIP: cached Hopper table parity runs on SM90 or its T4 test target")
        sys.exit(0)
    run()
