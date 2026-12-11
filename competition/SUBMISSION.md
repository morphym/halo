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

The official one-H200 comparison passed all checks at both required points with three interleaved repeats per side. Batch 1 improved from 4.4837 to 7.0790 completions/s/GPU (1.5788×), and batch 8 from 11.3230 to 14.1599 (1.2505×). The geometric-mean gain is 1.4051×. Peak allocated memory was 31.48/31.48 GiB at batch 1 and 31.65/79.73 GiB at batch 8, base/candidate.

Step-1 losses matched exactly in every repeat; finite losses, batch digests and mean losses passed the reference checks. The measured code commit is `3637a480c0f3ecd6125904ad37a91cb46bd0e9dc`. The [report](artifacts/offline-retention/REPORT.md), [exact summary](artifacts/offline-retention/baseline-and-diagnostics.json) and raw recordings are committed under `competition/artifacts/offline-retention`.

The final focused CPU check passed 29 tests. The wider CPU suite hit its time limit at 46%; one GPT-OSS BF16 cosine failure also reproduced on the unchanged base, and two other failure markers remain untriaged because their tracebacks were not printed before timeout. The optional final batch-8 timing replay hit the H200 job's hard stop after the clean comparison had completed.

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. From this checkout:

```bash
HALO_OFFLINE_RETENTION=on python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/retention-data --out /tmp/retention-results --timeout 300
python scripts/benchmarks/reference/compare.py report /tmp/retention-results
```

The row maps to optimization category `other` under the competition README. The config, data generator and reference kit remain unchanged.

## What it builds on

Halo's decoder-layer discovery and checkpoint-forward helper, and PyTorch non-reentrant checkpointing. The model is Qwen3-4B-Instruct-2507, and the data is the reference row's pinned UltraFeedback rollout set; revisions are in the report.

## Limits

The enabled path requires dense single-device full fine-tuning, no dropout or cache, non-reentrant checkpointing, accumulation one and beta zero. Forward allocation is a pressure sample, not a peak-memory bound.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
