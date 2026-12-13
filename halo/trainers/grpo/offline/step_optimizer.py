"""Single-device offline step: original device norm rounding and clipping deferred into the Hopper update."""

import torch

from halo.env import offline_step_mode
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.registry import STOCK_ADAMW_OPTIMIZERS, optim_name


def resolve_offline_step(args, *, unpadded: bool, device, bf16_optimizer: bool = True) -> bool:
    mode = offline_step_mode()
    if mode == "off":
        return False
    supported = (
        unpadded
        and bf16_optimizer
        and optim_name(args.optim) in STOCK_ADAMW_OPTIMIZERS
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and args.bf16
        and not args.fp16
        and args.gradient_accumulation_steps == 1
        and args.logging_steps == 1
        and str(getattr(args.logging_strategy, "value", args.logging_strategy)) == "steps"
    )
    if not supported and mode == "on":
        raise ValueError("HALO_OFFLINE_STEP=on requires the unpadded BF16 single-Hopper run with per-step logging")
    return supported


@torch.no_grad()
def defer_offline_clip(optimizer: AdamWBF16, parameters, max_norm: float) -> torch.Tensor:
    """Keep torch's per-tensor norm dtype, stack order, final reduction and coefficient arithmetic unchanged.

    The batched norm reads gradients once; only the small norm vector is reduced afterwards. No scalar is read
    on the host. In particular, an all-BF16 gradient list retains torch's BF16 norms and coefficient, not a flat
    FP32 sum whose last bits can change clipping. The unchanged update rounds scale/product to the grad dtype.
    """
    params = list(parameters)
    clipped = {id(p) for p in params if p.grad is not None}
    stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
    if clipped != stepped:
        raise ValueError("Deferred offline clipping requires exactly the optimizer's active parameters")
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        device = next(p for group in optimizer.param_groups for p in group["params"]).device
        return torch.zeros((), device=device)
    total_norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0, error_if_nonfinite=False, foreach=True)
    optimizer.defer_grad_scale(torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0))
    return total_norm
