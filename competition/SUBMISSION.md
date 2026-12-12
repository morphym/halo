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

## Results

Original Halo → candidate: batch 1 **4.5555 → 6.5454 completions/s/GPU** (1.4368×), batch 8 **11.4041 → 37.6629** (3.3026×), geometric mean **2.178349×**. Both required points passed every official check across three interleaved repeats per side.

Retention-only f5b2d67a → candidate: batch 1 **7.2211 → 6.6006** (0.9141×; **8.59% slower**), batch 8 **14.2526 → 37.6072** (2.6386×). The incremental geometric-mean gain is **1.553026× (+55.30%)**. No point was discarded or counted within noise. Batch-8 peak allocated memory fell from **79.7291 to 46.0119 GiB** versus retention-only; original Halo's fully checkpointed baseline uses 31.6493 GiB.

Measured code: `c2ab25331849fb431984fabc00854efaed64675c`. All seven native FA3 checks and six 100-step diagnostic replays completed. The H200 job exited successfully. See [the report](artifacts/offline-unpadding/REPORT.md), [exact summary](artifacts/offline-unpadding/baseline-and-diagnostics.json), [original comparison](artifacts/offline-unpadding/h200/unpadding-results/cumulative/result.json) and [incremental comparison](artifacts/offline-unpadding/h200/unpadding-results/incremental/result.json).

The final CPU follow-up passed 185 tests and reproduced two inherited failures on f5b2d67a. The unfiltered convention suite timed out in an unrelated routed-MoE fixture; a full-suite pass is not claimed. The parked fixes remain excluded. Native FA2 on another GPU was not measured.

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

Hugging Face Jobs provides CPU validation and completed H200 testing. No partner track is entered.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
