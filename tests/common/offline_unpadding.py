"""Synthetic offline rows and the CPU-only segmented SDPA oracle for compact full-logits scoring."""

import torch
from accelerate.utils.operations import convert_to_fp32
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_token_objective,
)


def build_offline_batch(batch: int, *, large: bool = False, device="cpu"):
    prompts = (16, 512, 16, 128, 16, 16, 256, 16) if large else (16, 12, 8, 19, 9, 11, 7, 14)
    completions = (1083, 1, 1, 8, 64, 3, 16, 2) if large else (1, 9, 2, 3, 1, 4, 2, 5)
    generator = torch.Generator().manual_seed(193)
    features = [
        {
            "prompt_input_ids": torch.randint(1, 64, (prompts[i],), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, 64, (completions[i],), generator=generator).tolist(),
            "group_id": i // 4,
            "group_size": (4, 2, 1, 3)[i % 4],
            "advantage": (-0.7, 1.0, 0.0, 0.4)[i % 4],
        }
        for i in range(batch)
    ]
    # Batch 1 still carries a live policy gradient even while the negative rows in batch 8 test the floor.
    features[0]["advantage"] = 0.7
    result = OfflineGRPODataCollatorWithPadding()(features)
    return {key: value.to(device) for key, value in result.items()}


def joined_rows(batch):
    return (
        torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1),
        torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1),
        batch["completion_input_ids"].size(1),
    )


def build_qwen3(*, dtype=torch.float32, device="cpu", attention="sdpa", head_dim=8, heads=2, tied=False):
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=head_dim * heads,
        intermediate_size=head_dim * heads * 2,
        num_hidden_layers=2,
        num_attention_heads=heads,
        num_key_value_heads=1,
        head_dim=head_dim,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=tied,
        max_position_embeddings=4096,
        attn_implementation=attention,
    )
    return Qwen3ForCausalLM(config).to(device=device, dtype=dtype).train()


class FloatOutputCausalLM(nn.Module):
    """Accelerate's output conversion without altering the head's compute dtype."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @property
    def config(self):
        return self.inner.config

    def forward(self, **kwargs):
        return convert_to_fp32(self.inner(**kwargs))


class SegmentedSDPAReference(FloatOutputCausalLM):
    """CPU oracle: explicit cu-seqlens become a block-diagonal causal mask; RoPE positions stay untouched."""

    def forward(self, **kwargs):
        cu = kwargs.pop("cu_seq_lens_q", None)
        if cu is not None:
            kwargs.pop("cu_seq_lens_k")
            kwargs.pop("max_length_q")
            kwargs.pop("max_length_k")
            tokens = kwargs["input_ids"].size(1)
            documents = torch.repeat_interleave(torch.arange(cu.numel() - 1), cu.diff().long())
            positions = torch.arange(tokens)
            allowed = (documents[:, None] == documents[None, :]) & (positions[:, None] >= positions[None, :])
            kwargs["attention_mask"] = {"full_attention": allowed[None, None]}
        return super().forward(**kwargs)


def padded_offline_logps(model, input_ids, attention_mask, completion_width):
    logits = model(
        input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=completion_width + 1, use_cache=False
    ).logits[:, :-1]
    return selective_log_softmax(logits[:, -completion_width:], input_ids[:, -completion_width:])


def offline_dapo_loss(logps, batch):
    advantages = batch["advantage"]
    loss, _ = offline_token_objective(
        clamp_negative_advantage_logps(logps, advantages, -4.0),
        logps,
        advantages,
        policy_gradient_formulation="prob_weighted",
    )
    return offline_loss(
        loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type="dapo",
        max_completion_length=batch["completion_input_ids"].size(1),
    )
