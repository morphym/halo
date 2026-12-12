# Unpadded Qwen3 offline GRPO

Team lead: @morphym

Measured code: `c2ab25331849fb431984fabc00854efaed64675c`. This branch starts strictly from retention-only `f5b2d67a`; it includes no Hopper optimizer changes, last-layer prompt bypass, negative-floor backward pruning or sampler changes.

## Results

One H200, pinned `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, unchanged `qwen3-4b-offline-grpo-1gpu`, seed 42, 100 steps per launch. Each comparison has three interleaved repeats per side at both required points, plus the official discarded warm-ups. The reference kit, dataset generator and row config are unchanged.

### Original Halo → retention + unpadding/FA3/compacted head

Judged geometric-mean gain: **2.178349×** (+117.83%). Row verdict: **PASS**. Raw geometric-mean rate ratio: 2.178349×. The judge counts a point within its measured noise margin as 1.0.

| Batch | Base completions/s/GPU | Candidate | Raw ratio | Judged ratio | Base/candidate peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| 1 | 4.555489 | 6.545432 | 1.4368× | 1.4368× | 31.4813 / 31.4813 |
| 8 | 11.404138 | 37.662922 | 3.3026× | 3.3026× | 31.6493 / 46.0119 |

### Retention-only f5b2d67a → this refinement

Judged geometric-mean gain: **1.553026×** (+55.30%). Row verdict: **PASS**. Raw geometric-mean rate ratio: 1.553026×. The judge counts a point within its measured noise margin as 1.0.

| Batch | Base completions/s/GPU | Candidate | Raw ratio | Judged ratio | Base/candidate peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| 1 | 7.221137 | 6.600625 | 0.9141× | 0.9141× | 31.4813 / 31.4813 |
| 8 | 14.252565 | 37.607183 | 2.6386× | 2.6386× | 79.7291 / 46.0119 |

Batch-1 diagnostic backbone time rises from 79.739 to 93.938 ms versus retention-only; batch-8 backbone time falls from 503.371 to 164.110 ms and head/loss from 23.673 to 12.443 ms. The combined refinement is measured here, without separate per-lever ablations.

The memory reduction is relative to retention-only. Original Halo uses full layer checkpointing; this candidate retains more activations to avoid recomputation, so its batch-8 peak can exceed original Halo even after removing all padding.

Relative to retention-only, batch 1 changes by -8.59% and batch 8 by +163.86%. This refinement has a real batch-1 regression; the geometric-mean gain comes from the larger batch-8 improvement. Both points are retained in the report and judge result.

## Unchanged mathematical objective

For completion token t of row i, let `q_it = log p_theta(c_it | P_i, c_i,<t)`, `w_i = 1/G_i`, and `qbar_it = max(q_it, c_s)` when `A_i < 0`, otherwise `qbar_it = q_it`. The reference probability-weighted objective is:

```math
L = \frac{\sum_i w_i\sum_{t=1}^{C_i} -A_i\exp(\bar q_{it})}{\sum_i w_i C_i}.
```

No objective, floor schedule, reduction order over the restored row grid, advantage, group size or optimizer-step composition changes. The existing loss receives the same `[B,C_max]` log-probability grid and supervision mask. Only this small grid is restored; no padded hidden or vocabulary row is reconstructed. Floor-clamped tokens still use the original autograd path; this refinement does not implement their backward pruning.

Valid prompt/completion spans are concatenated into `[1,sum_i(P_i+C_i)]`. Explicit int32 query/key cumulative lengths isolate documents, including batch 1. Hidden rows `[offset_i+P_i-1, ..., offset_i+P_i+C_i-2]` predict precisely the original completion target IDs. Tensor-valued `logits_to_keep` selects those rows inside the root causal-LM forward before `lm_head`, preserving Accelerate output casting and the unchanged TRL selective log-softmax.

The pinned Qwen3 baseline uses padded-column RoPE positions rather than an attention-mask cumulative sum. The implementation preserves those exact valid-column positions. Explicit cumulative lengths, not position resets, carry document boundaries. This corrects the supplied position-ID assumption while retaining the intended math.

## Attention and precision

Halo's padded entry-point default intentionally chooses SDPA on Hopper. The eligible offline packed path instead resolves FA3 before model loading and forwards all four explicit varlen metadata fields. The native test observed actual `flash_attn_varlen_func` calls with causal attention. Other supported GPUs select FA2; only the selector/failure gates, not a separate native FA2 GPU run, were tested here.

Projection and scoring follow the original root forward dtype policy. This preserves FP32 scoring under Accelerate; it does not make FA3 and differently shaped BF16 GEMMs bitwise identical to padded SDPA. The CPU FP32 oracle passes loss, log-probability and every parameter-gradient comparisons below 1e-5; native BF16 checks use the tolerances recorded in the GPU test. Cross-document hidden states and log-probabilities are exactly unchanged when another document is modified.

## Correctness gates

| Comparison / batch | Base step-1 loss | Candidate step-1 loss | Base / candidate mean loss | Allowed mean difference | Checks |
|---|---:|---:|---:|---:|---|
| original / 1 | 0.872187912 | 0.871632934 | 0.009921234 / 0.009572368 | 0.001318145 | all PASS |
| original / 8 | 0.114651307 | 0.115016751 | -0.118811446 / -0.119106856 | 0.003030776 | all PASS |
| retention / 1 | 0.872187912 | 0.871632934 | 0.009837564 / 0.010070643 | 0.001223267 | all PASS |
| retention / 8 | 0.114651307 | 0.115016751 | -0.119377577 / -0.118841260 | 0.005582056 | all PASS |

Finite losses, batch digests, step-1 loss and mean loss are the unchanged official gates. Individual repeats and update records are in [baseline-and-diagnostics.json](baseline-and-diagnostics.json) and the raw result files. No check or tolerance was changed.

## Diagnostic phase split

CUDA elapsed milliseconds per step, averaged over steps 6–100. These intervals include CPU launch gaps. Backbone backward includes recomputation and gradient accumulation. Diagnostic reductions and synchronization occur after the step-end event; the clean official comparisons supply throughput and peak VRAM.

| Side / batch | Backbone | Head + loss | Optimizer | Other, including clipping | Total |
|---|---:|---:|---:|---:|---:|
| original-b1 | 159.536 | 4.560 | 32.944 | 14.506 | 211.545 |
| retention-b1 | 79.739 | 3.888 | 32.754 | 16.289 | 132.670 |
| head-b1 | 93.938 | 4.818 | 32.965 | 16.360 | 148.081 |
| original-b8 | 641.956 | 23.963 | 20.229 | 11.102 | 697.250 |
| retention-b8 | 503.371 | 23.673 | 20.388 | 12.278 | 559.709 |
| head-b8 | 164.110 | 12.443 | 20.906 | 12.354 | 209.813 |

### Actual token work

| Candidate batch | Original rectangular body slots | Real body tokens | Actual body tokens | Completion slots | Real/actual head rows | Body/completion padding |
|---|---:|---:|---:|---:|---:|---:|
| head-b1 | 47177 | 47177 | 47177 | 36861 | 36861 | 0.00% / 0.00% |
| head-b8 | 840624 | 368300 | 368300 | 576024 | 289158 | 56.19% / 49.80% |

The baseline projects `B*(C_max+1)` head rows before discarding its final unused prediction. Across these steps that is 36,956 versus 36,861 candidate rows at batch 1, and 576,784 versus 289,158 at batch 8. Thus compaction also removes one unused head row per sequence, beyond completion padding.

Counts above sum steps 6–100, not the entire dataset. Every diagnostic candidate step asserts a single packed row, complete varlen metadata, exactly one backbone token per valid input token and exactly one head row per valid completion target.

## Tests and limits

- All seven native H200 FA3 checks passed: batch 1/8 × retain-all/partial/recompute, plus exact document isolation. The native trace also checks cumulative lengths, maximum lengths, causal mode and compact head shape.
- The initial CPU snapshot passed 193 focused/regression tests. The final measured source follow-up ran 187 tests: 185 passed and two inherited failures reproduced on f5b2d67a. This includes the final 41 focused geometry, FP32/BF16 loss/gradient, retention, preload and row-span tests. See [CPU attribution review](cpu/attribution-review.json).
- The inherited failures are GPT-OSS routing-replay BF16 cosine and the missing standalone main in the original retention test. Their assertion text and tensor values match the base after removing only process-specific hexadecimal addresses. The original attribution helper returned exit 1 because it compared those addresses; raw logs, XML and that result are retained.
- The unfiltered convention suite timed out at 79% in the unrelated routed-MoE fixture. The remaining convention files completed in the follow-up. A full-suite pass is not claimed; the parked fixes remain excluded.
- Production scope is single-GPU in-library dense Qwen3, full fine-tuning, beta zero, accumulation one, zero attention dropout, static RoPE, half precision and FA3/FA2. Compile, sharded runs and low-precision activation quantization are excluded. Missing selected flash kernels raise. Memory-pressure retention is feedback, not a peak-memory guarantee.

## Reproduce

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=1 \
  tests/gpu/trainers/grpo/test_offline_grpo_unpadding.py

for base in d18283633f241412d888c2d9a3c3858698be38bd \
            f5b2d67a1eef80f51ec66516a33a22f5a3d7ee8b; do
  HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto \
  python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
    --base "$base" --repeats 3 --root /tmp/unpadding-data \
    --out "/tmp/unpadding-results/$base" --timeout 300
done
```

`HALO_OFFLINE_UNPADDING=off` restores the padded scorer. Default `auto` enables only eligible runs; explicit `on` rejects unsupported configurations. The launcher, diagnostic replay and artifact packer are [run-h200.sh](run-h200.sh), [diagnostics.py](diagnostics.py) and [pack.py](pack.py). The staged launcher expects its source bundle, exact-commit text file and helper scripts under `/tmp`; it starts native tests immediately and exits automatically after the final replay.

## Provenance and platforms

Hugging Face GPU job: [6b1d8a7083f78225c4a1a621](https://huggingface.co/jobs/Pawitt/6b1d8a7083f78225c4a1a621). The measured commit is `c2ab25331849fb431984fabc00854efaed64675c`; subsequent commits contain evidence and submission metadata only. Artifact checksums and final job status are retained alongside the raw output. No public submission or partner-track claim is made.

Builds on Halo packed-row/segment-marker helpers and activation retention, Transformers Qwen3 Tensor-valued logits selection and flash dispatch, TRL selective log-softmax, FlashAttention 3/2 and PyTorch checkpointing. Model `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554`; the original reference row pins the UltraFeedback rollout data and its revision/checksum. Exact software versions and generated-data checksums are in the JSON summary.

Platforms used: local Mac for authoring, Git, lint and artifact analysis; Hugging Face CPU Jobs for tests/source-contract inspection; one Hugging Face H200 job for native GPU checks, official comparisons and diagnostic training replays. No GPU was held for code development.

The inherited retention-only interpreter inventory is stored losslessly as `../offline-retention/run/retention-results/interpreter.json.gz` to keep individual checkout files below 10 MB. Its decompressed SHA-256 is `f23c7534215e5a0651027203fe692ee118584784023ee84b2fcf7502bf3615ce`. The original f5b2d67a history and measured runtime remain intact.
