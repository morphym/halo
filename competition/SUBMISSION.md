# Submission

## Track

- Track: opt-hf; category: other
- Model: Qwen/Qwen3-4B-Instruct-2507
- Reference row: qwen3-4b-offline-grpo-1gpu
- Team lead: @morphym
- Private development branch: work-offline-unpadding
- Public submission branch: not published

## Method

This refinement starts strictly from retention-only `f5b2d67a`. It concatenates valid prompt and completion tokens into one backbone input, isolates documents with explicit int32 FlashAttention cumulative sequence lengths (including batch 1), and selects only hidden rows predicting valid completions before the vocabulary projection. Hopper uses FA3; other supported GPUs use FA2. The existing root-model output casting, TRL selective log-softmax, offline probability-weighted floor objective and DAPO denominator remain intact. A small log-probability grid is restored for the unchanged loss; padded hidden states and vocabulary rows are never restored.

Pinned Qwen3 uses padded-column RoPE positions, so the implementation preserves those exact positions. Document boundaries are carried separately through cumulative lengths. The original padded entry point deliberately defaults to SDPA on Hopper; the eligible offline packed path selects FA3 before loading weights.

No AdamW changes, last-layer prompt bypass, negative-floor pruning, sampler changes or reference-kit changes are included. `HALO_OFFLINE_UNPADDING=auto` enables the path only for supported configurations; `on` refuses unsupported configurations and `off` restores padded scoring.

## Measurement status

Native GPU and official reference measurements are pending. The earlier retention-only results under `artifacts/offline-retention` do not measure this candidate. The current feature has passed focused CPU geometry, FP32 loss/all-parameter gradient, BF16, document-isolation and retention-combination tests. Broader convention checks are being attributed against the unchanged retention base; parked unrelated fixes remain excluded.

## Reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200:

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto \
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/unpadding-data --out /tmp/unpadding-results --timeout 300
python scripts/benchmarks/reference/compare.py report /tmp/unpadding-results
```

The same comparison against `f5b2d67a1eef80f51ec66516a33a22f5a3d7ee8b` isolates the incremental gain.

## Materials and platforms

Builds on Halo packed-row/segment-marker helpers and activation-retention code, Transformers Qwen3 Tensor-valued `logits_to_keep` and FlashAttention dispatch, TRL selective log-softmax, FlashAttention 3/2 and PyTorch checkpointing. Model/data revisions and the original sampler/config are pinned by the unchanged reference row.

Hugging Face Jobs provides CPU validation and planned H200 testing. No partner track is entered.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
