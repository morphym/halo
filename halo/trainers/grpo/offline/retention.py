"""Pressure-driven attention/MLP activation retention for dense, single-device offline GRPO."""

import functools
import gc
import logging
import math
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from halo.env import offline_retention_mode
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import is_looped
from halo.models.moe.config_fields import has_routed_experts
from halo.optimizers.registry import STOCK_ADAMW_OPTIMIZERS, optim_name
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)


def retention_value(index: int, kind: str, layers: int) -> float:
    if not 0 <= index < layers or kind not in ("attn", "mlp"):
        raise ValueError("Retention needs a decoder index and an attn/mlp block")
    return (2.0 if kind == "attn" else 1.0) / (layers - index)


@dataclass
class RetentionPrice:
    value: float = 2.0
    target: float = 0.72
    rate: float = 1.0
    minimum: float = 1e-6
    maximum: float = 2.0

    def retains(self, index: int, kind: str, layers: int) -> bool:
        return retention_value(index, kind, layers) > self.value

    def update(self, allocated: int, total: int) -> None:
        if total <= 0 or allocated < 0:
            raise ValueError("Retention pressure needs positive total memory and nonnegative allocated memory")
        exponent = max(-1.0, min(1.0, self.rate * (allocated / total - self.target)))
        self.value = min(self.maximum, max(self.minimum, self.value * math.exp(exponent)))

    def tighten(self) -> bool:
        old = self.value
        self.value = min(self.maximum, max(self.minimum, self.value * 4))
        return self.value > old


def install_subblock_retention(block, controller, index: int, kind: str) -> None:
    block._halo_offline_retention = (controller, index, kind)
    forward = type(block).forward
    if getattr(forward, "_halo_offline_retention", False):
        return

    @functools.wraps(forward)
    def run(module, *args, **kwargs):
        policy = getattr(module, "_halo_offline_retention", None)
        if policy is None or not module.training or not torch.is_grad_enabled():
            return forward(module, *args, **kwargs)
        owner, layer_index, block_kind = policy
        if retention_value(layer_index, block_kind, len(owner.layers)) > owner.active_price:
            return forward(module, *args, **kwargs)
        return checkpoint(functools.partial(forward, module), *args, use_reentrant=False, **kwargs)

    run._halo_offline_retention = True
    patch_layer_forward(type(block), run)


class SubblockRetention:
    """A forward's checkpoint decisions stay fixed until its backward completes. No peak counter is reset."""

    def __init__(self, model, total_memory: int, price: RetentionPrice | None = None):
        self.layers = plan_layers(model)
        if not self.layers or any(not hasattr(layer, name) for layer in self.layers for name in ("self_attn", "mlp")):
            raise ValueError("Retention needs checkpointable decoder layers with self_attn and mlp modules")
        self.device = next(model.parameters()).device
        self.total_memory = total_memory
        self.price = price or RetentionPrice()
        self.active_price = self.price.value
        self.pending_metrics = None
        self.forward_allocated = None
        self.history = []
        self.restored = False
        for index, layer in enumerate(self.layers):
            for kind, block in (("attn", layer.self_attn), ("mlp", layer.mlp)):
                install_subblock_retention(block, self, index, kind)

    def prepare(self) -> None:
        self.active_price = self.price.value
        self.pending_metrics = None
        self.forward_allocated = None
        for layer in self.layers:
            layer.gradient_checkpointing = False

    def capture_pressure(self) -> None:
        self.forward_allocated = torch.cuda.memory_allocated(self.device)

    def restore(self, state) -> None:
        """Candidate checkpoints carry the next price in the trainer's ordinary per-step log history."""
        if self.restored:
            return
        self.restored = True
        for record in reversed(getattr(state, "log_history", ())):
            if "retention/next_price" in record:
                if record.get("step") != state.global_step:
                    raise ValueError("Retention resume needs its last optimizer step's per-step log history")
                value = record["retention/next_price"]
                if not math.isfinite(value) or not self.price.minimum <= value <= self.price.maximum:
                    raise ValueError("Retention checkpoint price is outside its finite bounds")
                self.price.value = value
                break

    def tighten(self) -> bool:
        """Skip prices that would replay the same failed checkpoint policy."""
        previous = tuple(
            self.price.retains(i, kind, len(self.layers)) for i in range(len(self.layers)) for kind in ("attn", "mlp")
        )
        while self.price.tighten():
            current = tuple(
                self.price.retains(i, kind, len(self.layers))
                for i in range(len(self.layers))
                for kind in ("attn", "mlp")
            )
            if current != previous:
                return True
        return False

    def commit(self) -> dict[str, float]:
        if self.forward_allocated is None:
            raise RuntimeError("Retention completed a backward without observing its forward memory")
        policy = RetentionPrice(value=self.active_price)
        record = {
            "retention/price": self.active_price,
            "retention/attention_blocks": sum(
                policy.retains(i, "attn", len(self.layers)) for i in range(len(self.layers))
            ),
            "retention/mlp_blocks": sum(policy.retains(i, "mlp", len(self.layers)) for i in range(len(self.layers))),
            "retention/forward_pressure": self.forward_allocated / self.total_memory,
        }
        self.price.update(self.forward_allocated, self.total_memory)
        record["retention/next_price"] = self.price.value
        self.history.append(record)
        return record


def build_offline_retention(model, args, *, is_vlm: bool):
    """Auto leaves unsupported layouts unchanged; an explicit on raises before training."""
    mode = offline_retention_mode()
    if mode == "off":
        return None
    config = model.config
    layers = plan_layers(model)
    kwargs = args.gradient_checkpointing_kwargs or {}
    reasons = []
    if not args.gradient_checkpointing:
        reasons.append("gradient checkpointing is disabled")
    if kwargs.get("use_reentrant") is not False or kwargs.get("offload") or kwargs.get("every_n_layers", 1) != 1:
        reasons.append("non-reentrant whole-layer checkpointing without offload or a fixed layer policy is required")
    if (
        get_global_world_size() != 1
        or args.n_gpu != 1
        or getattr(args, "deepspeed", None)
        or getattr(args, "fsdp", None)
    ):
        reasons.append("one training device is required")
    if is_vlm or has_routed_experts(config) or is_looped(config):
        reasons.append("only dense text decoders without looped layers are supported")
    if (
        args.torch_compile
        or getattr(args, "gradient_checkpointing_plan", "off") != "off"
        or args.gradient_accumulation_steps != 1
    ):
        reasons.append("compile, another checkpoint plan or gradient accumulation is enabled")
    if (
        optim_name(getattr(args, "optim", "adamw_torch_fused")) not in STOCK_ADAMW_OPTIMIZERS
        or getattr(args, "logging_steps", 1) != 1
        or getattr(args, "logging_strategy", "steps") != "steps"
    ):
        reasons.append("a stock AdamW selection and per-step logging are required")
    if args.kl_beta != 0 or args.use_chunked_grpo_logprobs:
        reasons.append("the full-logits beta=0 policy path is required")
    if getattr(config, "use_cache", True) or any(not p.requires_grad for p in model.parameters()):
        reasons.append("cache must be disabled and every model parameter trainable")
    if getattr(config, "attention_dropout", 0) or any(
        isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()
    ):
        reasons.append("dropout must be disabled")
    if not layers or any(not hasattr(layer, name) for layer in layers for name in ("self_attn", "mlp")):
        reasons.append("checkpointable self_attn/mlp decoder layers are required")
    if next(model.parameters()).device.type != "cuda":
        reasons.append("CUDA is required")
    if reasons:
        message = "; ".join(reasons)
        if mode == "on":
            raise ValueError(f"HALO_OFFLINE_RETENTION=on is unsupported: {message}")
        logger.info("Offline activation retention is inactive: %s", message)
        return None
    logger.info(
        "Offline activation retention enabled: allocated-memory target 72%%, non-reentrant attention/MLP checkpoints"
    )
    return SubblockRetention(model, torch.cuda.get_device_properties(next(model.parameters()).device).total_memory)


class OfflineRetentionStepMixin:
    """Retry below the distributed recorder, with no optimizer update or partial gradients committed."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        retention = self._activation_retention
        if retention is None:
            return super().training_step(model, inputs, num_items_in_batch)
        retention.restore(getattr(self, "state", None))
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Retention retry requires an optimizer step starting with cleared gradients")
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(retention.device)
        while True:
            retention.prepare()
            failed = False
            try:
                loss = super().training_step(model, inputs, num_items_in_batch)
            except torch.OutOfMemoryError:
                if not retention.tighten():
                    raise
                failed = True
            if not failed:
                if retention.pending_metrics is not None:
                    self._record_sign_metrics(*retention.pending_metrics)
                retention.pending_metrics = None
                self._retention_metrics = retention.commit()
                return loss
            # Outside the exception handler, so no traceback keeps the failed autograd graph alive.
            retention.pending_metrics = None
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, retention.device)
            logger.warning(
                "Retrying the same offline microbatch after OOM with retention price %.6g", retention.price.value
            )
