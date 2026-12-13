"""Offline completion scoring without padded backbone or vocabulary rows; the root forward retains its dtype policy."""

from typing import NamedTuple

import torch
from trl.trainer.utils import selective_log_softmax

from halo.env import offline_unpadding_mode
from halo.hardware import supports_flash_attention
from halo.models.attention.selection import flash_kernel, preferred_flash_impl
from halo.models.segment_markers import SegmentMarkers
from halo.runtime.ranks import get_global_world_size
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows


def resolve_offline_unpadding(
    config, args, *, is_vlm: bool, peft: bool, lowp: bool = False, attn_implementation=None
) -> bool:
    """Auto leaves unsupported runs alone; explicit on refuses them before training or weight loading."""
    mode = offline_unpadding_mode()
    if mode == "off":
        return False
    if is_vlm or getattr(config, "model_type", None) != "qwen3" or getattr(config, "auto_map", None):
        if mode == "on":
            raise ValueError("HALO_OFFLINE_UNPADDING=on: the in-library dense Qwen3 text decoder is required")
        return False
    reasons = []
    if lowp:
        reasons.append("low-precision activation quantization is unsupported")
    if (
        get_global_world_size() != 1
        or getattr(args, "n_gpu", 0) != 1
        or getattr(args, "deepspeed", None)
        or getattr(args, "fsdp", None)
    ):
        reasons.append("one unsharded training device is required")
    if peft or getattr(args, "kl_beta", 0.0) != 0 or getattr(args, "use_chunked_grpo_logprobs", False):
        reasons.append("full fine-tuning with beta zero and the full-logits scorer is required")
    if getattr(args, "torch_compile", False) or getattr(args, "gradient_accumulation_steps", 1) != 1:
        reasons.append("compile and gradient accumulation are unsupported")
    if getattr(config, "attention_dropout", 0.0) != 0:
        reasons.append("attention dropout must be zero")
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) not in (
        "default",
        "linear",
        "yarn",
        "llama3",
    ):
        reasons.append("static RoPE frequencies are required")
    if not supports_flash_attention() or not (getattr(args, "bf16", False) or getattr(args, "fp16", False)):
        reasons.append("an SM80-or-newer GPU and half-precision training are required")
    if attn_implementation not in (None, "flash_attention_2", "flash_attention_3"):
        reasons.append("a varlen FA2 or FA3 attention backend is required")
    if reasons and mode == "on":
        raise ValueError("HALO_OFFLINE_UNPADDING=on: " + "; ".join(reasons))
    return not reasons


def resolve_offline_unpadding_attention(pinned: str | None) -> str:
    """FA3 on Hopper and FA2 elsewhere. A missing selected build raises instead of switching to dense attention."""
    implementation = pinned or preferred_flash_impl(allow_fa4=False)
    if implementation not in ("flash_attention_2", "flash_attention_3"):
        raise ValueError("Offline unpadding requires FA2 or FA3")
    flash_kernel(implementation, varlen=True)
    return implementation


class OfflinePackedRows(NamedTuple):
    rows: PackedRows
    targets: torch.Tensor
    completion_index: torch.Tensor
    output_shape: tuple[int, int]


def build_offline_packed_rows(input_ids, attention_mask, completion_width: int) -> OfflinePackedRows:
    """Validate the left-prompt/right-completion padding contract, preserving padded-column RoPE positions.

    Explicit cu-seqlens isolate documents independently of their RoPE positions. Empty completions keep a prompt
    in the backbone and no head rows; even an entirely masked loss stays connected to every trainable parameter.
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape or input_ids.size(0) == 0:
        raise ValueError("Offline unpadding requires nonempty matching [batch, tokens] ids and attention masks")
    if not 0 < completion_width < input_ids.size(1):
        raise ValueError("Offline unpadding requires positive prompt and completion window widths")
    host_mask = attention_mask.detach().cpu()
    if not bool(((host_mask == 0) | (host_mask == 1)).all()):
        raise ValueError("Offline unpadding requires binary attention masks")
    host_mask = host_mask.bool()
    prompt_width = input_ids.size(1) - completion_width
    prompts = host_mask[:, :prompt_width].sum(dim=1).tolist()
    completions = host_mask[:, prompt_width:].sum(dim=1).tolist()
    spans = [(prompt_width - p, prompt_width + c) for p, c in zip(prompts, completions, strict=True)]
    columns = torch.arange(input_ids.size(1))
    expected = torch.stack([(columns >= lo) & (columns < hi) for lo, hi in spans])
    if min(prompts) <= 0 or not torch.equal(host_mask.bool(), expected):
        raise ValueError(
            "Offline unpadding requires nonempty left-padded prompts and contiguous right-padded completions"
        )
    if sum(p + c for p, c in zip(prompts, completions, strict=True)) >= 2**31:
        raise ValueError("Offline unpadding cu-seqlens must fit in int32")
    rows = build_packed_rows(input_ids, spans, completions, SegmentMarkers(cu_seq_lens=True), varlen=True)
    # Qwen3's padded forward defaults to column positions, not attention_mask.cumsum(). Keep those exact inputs.
    offsets = torch.cat([torch.full((hi - lo,), lo, dtype=torch.long) for lo, hi in spans]).unsqueeze(0)
    rows = rows._replace(position_ids=rows.position_ids + offsets.to(input_ids.device, non_blocking=True))
    targets = rows.input_ids[:, rows.hidden_index + 1]
    destination = torch.cat([i * completion_width + torch.arange(c) for i, c in enumerate(completions)])
    return OfflinePackedRows(
        rows, targets, destination.to(input_ids.device, non_blocking=True), (input_ids.size(0), completion_width)
    )


def packed_offline_logps(model, input_ids, attention_mask, completion_width: int):
    """Compact hidden rows through the root model's Tensor-valued logits_to_keep, preserving autocast/output casting.

    Only the tiny log-probability grid is restored for the unchanged objective and its exact row-wise reduction.
    No padded hidden state or vocabulary row is reconstructed, and no chunked head kernel changes precision.
    """
    packed = build_offline_packed_rows(input_ids, attention_mask, completion_width)
    rows = packed.rows
    logits = model(
        input_ids=rows.input_ids,
        attention_mask=None,
        position_ids=rows.position_ids,
        logits_to_keep=rows.hidden_index,
        use_cache=False,
        **rows.kwargs,
    ).logits
    if logits.shape[:2] != packed.targets.shape:
        raise RuntimeError("Offline unpadding requires Tensor-valued logits_to_keep to compact the head")
    logps = selective_log_softmax(logits, packed.targets) if packed.targets.numel() else logits.sum(dim=-1)
    return (
        logps.new_zeros(packed.output_shape)
        .flatten()
        .index_copy(0, packed.completion_index, logps.flatten())
        .view(packed.output_shape)
    )


def dispatched_offline_logps(model, input_ids, attention_mask, completion_width: int, *, varlen_attention: str):
    """One loaded Qwen3 switches before forward and keeps its backend through checkpoint recomputation/backward.

    The ordinary single-row offline collator has no inter-row padding. Its completion predictors are a contiguous
    slice; selecting them inside the root forward preserves output casting without packing, host mask reads or
    varlen metadata. Passing the original mask also preserves loss correctness for manually masked single rows.
    """
    if input_ids.size(0) != 1:
        model.config._attn_implementation = varlen_attention
        return packed_offline_logps(model, input_ids, attention_mask, completion_width)
    if not 0 < completion_width < input_ids.size(1):
        raise ValueError("Single-row offline scoring requires positive prompt and completion widths")
    model.config._attn_implementation = "sdpa"
    predictors = torch.arange(input_ids.size(1) - completion_width - 1, input_ids.size(1) - 1, device=input_ids.device)
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=predictors,
        use_cache=False,
    ).logits
    return selective_log_softmax(logits, input_ids[:, -completion_width:])
