# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Reference row: qwen3-4b-offline-grpo-1gpu
- Team lead: @morphym
- Private development branch: work-offline-retention
- Public submission branch: not published

## What changed and why

A pressure controller chooses attention and MLP sub-block checkpoints using allocated memory sampled after the forward. Lower pressure retains more activations; higher pressure checkpoints more sub-blocks. Checkpoint decisions stay fixed through backward, and retries clear partial gradients and restore RNG state before repeating a microbatch. Optimizer, padding, attention backend, head and loss code remain unchanged.

## Result

Candidate GPU validation is pending. No optimization result is claimed.

## How to reproduce

The benchmark config remains unchanged. Reference base and candidate will be measured on one H200 with the same data, seed and command.

## What it builds on

Halo's decoder-layer discovery and checkpoint-forward helper, and PyTorch non-reentrant checkpointing. Other reused work has not been declared.

## Limits

The enabled path requires dense single-device full fine-tuning, no dropout or cache, non-reentrant checkpointing, accumulation one and beta zero. Forward allocation is a pressure sample, not a peak-memory bound.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
