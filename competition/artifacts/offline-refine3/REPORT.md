# Offline GRPO: deferred clipping, cached Hopper AdamW and batch-dependent attention

Team lead: @morphym

Measured source: `c7ca21d4a10f97dabb1acfaf2cbda663c02c98a3`. This refinement stacks on the measured c2ab2533 runtime. Original Halo is d1828363. Model: Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554. Image: public.ecr.aws/whitecircle/halo:hopper-1.3.0; one H200; seed 42.

## Throughput and memory

Each comparison uses three interleaved repeats per side, both required reference points, 100 steps per launch and the unchanged discarded warm-ups. Rates below are completions/s/GPU. The same unchanged reference kit/config/data is used; no point is omitted. The judge counts a point within its measured noise margin as 1.0.

### Original Halo → refinement 3

Judged geometric-mean gain: **2.541194×** (+154.12%). Verdict: **PASS**. Raw geometric-mean rate ratio: 2.541194×.

| Batch | Base | Candidate | Raw ratio | Judged ratio | Peak allocated GiB, base/candidate |
|---|---:|---:|---:|---:|---:|
| 1 | 4.615446 | 8.604913 | 1.8644× | 1.8644× | 31.4813 / 31.4813 |
| 8 | 11.414384 | 39.536231 | 3.4637× | 3.4637× | 31.6493 / 46.0119 |

### Previous refinement c2ab2533 → refinement 3

Judged geometric-mean gain: **1.166893×** (+16.69%). Verdict: **PASS**. Raw geometric-mean rate ratio: 1.166893×.

| Batch | Base | Candidate | Raw ratio | Judged ratio | Peak allocated GiB, base/candidate |
|---|---:|---:|---:|---:|---:|
| 1 | 6.634865 | 8.634258 | 1.3013× | 1.3013× | 31.4813 / 31.4813 |
| 8 | 37.901831 | 39.657880 | 1.0463× | 1.0463× | 46.0119 / 46.0119 |

## Phase diagnostics

CUDA elapsed milliseconds per step, averaged over steps 6–100 of separate diagnostic replays. Intervals include launch gaps; backbone backward includes recomputation and gradient accumulation. The clean comparisons above provide throughput and peak memory. Host durations can overlap GPU work and must not be added to CUDA intervals.

| Side / batch | Backbone | Head + loss | Optimizer | Other, including clipping | Total |
|---|---:|---:|---:|---:|---:|
| previous-b1 | 101.669 | 5.209 | 36.926 | 17.136 | 160.940 |
| head-b1 | 84.512 | 4.214 | 22.670 | 10.537 | 121.934 |
| previous-b8 | 162.279 | 12.172 | 21.036 | 12.521 | 208.008 |
| head-b8 | 166.638 | 12.471 | 15.843 | 6.822 | 201.774 |

| Side / batch | Clip norm/scale CUDA ms | Zero-grad CUDA interval ms | Clip host ms | Zero-grad host ms | Actual attention |
|---|---:|---:|---:|---:|---|
| previous-b1 | 11.198 | 1.458 | 4.631 | 1.475 | flash_attention_3 |
| head-b1 | 5.914 | 0.003 | 4.218 | 1.547 | sdpa |
| previous-b8 | 9.479 | 0.055 | 23.065 | 1.447 | flash_attention_3 |
| head-b8 | 3.687 | 0.003 | 12.184 | 1.507 | flash_attention_3 |

Clip and zero-grad CUDA intervals are subsets of the Other column, not additional phases. Dataloader fetch/collation occurs before the step-start event. Input preparation, callbacks, retention bookkeeping and remaining launch gaps can still contribute to Other. A zero-grad CUDA interval can be short while host gradient release overlaps queued GPU work.

Batch 1 optimizer: 22.670 ms; requested 6–10 ms target **not reached**.
Batch 8 optimizer: 15.843 ms; requested 6–10 ms target **not reached**.

The batch-1 backbone improves from 101.669 to 84.512 ms in the same-job diagnostic comparison, but the requested absolute ≤79 ms target is also not reached. The backend trace confirms SDPA for every candidate B1 step and FA3 for every candidate B8 step.

The 6–10 ms optimizer figure was a target, not a measured HBM floor. This report retains the observed values even where a target is missed. The combined refinement is measured; no per-lever speedup attribution is claimed.

## Norm and update math

The original probability-weighted offline objective, negative-advantage floor schedule and DAPO group/token denominator are unchanged. Model rows, token IDs, sampler ordering, learning rate, optimizer moments and stochastic-rounding seeds are unchanged. This refinement performs no last-layer prompt bypass or negative-floor backward pruning.

For clipping, the implementation calls PyTorch get_total_norm with its original foreach per-tensor norms, original order/dtypes, and final vector reduction. All-BF16 gradients therefore retain BF16 per-tensor norms, BF16 total norm and coefficient arithmetic. The pinned CPU probe returns 57.75 for a BF16 example versus 57.987064 for FP32; replacing this with a flat FP32 sum would change clipping. The gradient-read work is one batched foreach pass followed by a small norm-vector reduction, rather than a promised single global-reduction kernel.

```text
n = torch.nn.utils.get_total_norm(active_grads, norm_type=2, foreach=True)
c = torch.clamp(max_norm / (n + 1e-6), max=1)
optimizer.defer_grad_scale(c)
```

No norm/coefficient scalar is read on the host in that path. The original update kernel casts the device coefficient to gradient dtype, rounds the scaled gradient to that dtype, then performs the same FP32 moment/update math and BF16 stores. Per-parameter name/step seeds and within-tensor Philox offsets are preserved by the cached metadata refresh. Native tests compare complete weights and moments exactly, not just norm statistics.

The original update kernel, launch function, legacy SM90 capability gate and both upstream optimizer test files remain unchanged. AdamWBF16 constructors default to legacy dispatch; the eligible offline trainer enables the per-instance Hopper policy behind HALO_OFFLINE_STEP. Cached descriptors are small additional allocations, not literally zero VRAM.

## Gradient lifetime, loss checks and dispatch

Model.zero_grad still discards gradients. No in-kernel zeroing or persistent model-sized gradient buffer was introduced. Active-mask/address changes invalidate descriptors; the cache retains integer signatures and descriptor buffers rather than old gradient tensors. Stable native-test buffers reuse tables without rebuilding on steps 2–5. Real training can rebuild descriptors because gradients are released and reallocated.

| Diagnostic candidate | Mean table builds/step | Norm dtypes |
|---|---:|---|
| head-b1 | 2.000 | torch.bfloat16 |
| head-b8 | 2.000 | torch.bfloat16 |

B=1 uses contiguous SDPA and completion-only root-model logits selection. B>1 keeps the preceding unpadded FA3 varlen scorer. A backend is selected before forward and remains installed through backward/checkpoint recomputation; only the next forward can change it. Native alternating-batch tests use one loaded model and cover retain-all, partial checkpointing and full recomputation. Model weights are not reloaded. Sequential training calls are supported; concurrent forwards on the same model are not.

The eligible run uses per-step logging. HF scalar NaN/Inf loss filtering is disabled to avoid its Python CUDA-scalar conditions mid-step. Raw non-finite losses remain visible at log boundaries, and the existing norm-based optimizer skip/rollback guard and official finite-loss check remain active. There is no benchmark-step-number special case. This is not a claim of no synchronization anywhere: logging boundaries still synchronize, and multi-row packing retains its existing host-mask copy.

## Official correctness gates

| Comparison / batch | Base step-1 loss | Candidate step-1 loss | Base/candidate mean loss | Allowed mean difference | Checks |
|---|---:|---:|---:|---:|---|
| original / 1 | 0.872187912 | 0.872187912 | 0.009787103 / 0.009514948 | 0.000991552 | all PASS |
| original / 8 | 0.114651307 | 0.115016751 | -0.118752079 / -0.118464982 | 0.004229070 | all PASS |
| previous / 1 | 0.871632934 | 0.872187912 | 0.009777577 / 0.009925837 | 0.001236546 | all PASS |
| previous / 8 | 0.115016751 | 0.115016751 | -0.119463807 / -0.119450187 | 0.003170347 | all PASS |

Every repeat and loss verdict is retained in [baseline-and-diagnostics.json](baseline-and-diagnostics.json) and the original result files. No check, band or tolerance was changed. BF16 attention/GEMM backend changes need numerical parity, not a claim of bitwise-identical complete training trajectories.

## Tests

172 focused CPU tests passed, including the byte-identical test_adamw_bf16_fused_launch.py and test_optimizer_sr.py, clipping update equivalence, checkpointing, non-finite step guard and alternating attention. The full convention suite completed with 766 passed, 4 tokenizer-cache skips, and two inherited failures reproduced on c2ab2533; there were no new convention failures. The parked GPT-OSS replay and retention-test-entry-point fixes remain excluded.

All 14 native H200 checks passed: 10 attention/gradient/isolation checks and four optimizer/cache checks. The five-step deferred-clip test uses norm approximately 60 with max_norm=1, identical gradient values/seeds and weight decay; weights, both moments and coefficients match exactly. Stable cache tables do not rebuild on steps 2–5. Additional tests cover grad=None, moved storage, restored state, skipped steps, discarded-gradient lifetime and aliasing.

## Reproduce

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto \
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/refine3-data --out /tmp/refine3-results --timeout 300
python scripts/benchmarks/reference/compare.py report /tmp/refine3-results
```

Repeat against c2ab25331849fb431984fabc00854efaed64675c to isolate this refinement. HALO_OFFLINE_STEP=off restores the preceding runtime path. Native tests, [launcher](run-h200.sh), [diagnostic replay](diagnostics.py) and [artifact packer](pack.py) are retained. The staged launcher expects its source bundle, exact-commit text file and helpers under /tmp. It starts testing immediately after staging and exits after the last replay.

## Provenance and scope

Hugging Face job: [6b1e4ba383f78225c4a2396b](https://huggingface.co/jobs/Pawitt/6b1e4ba383f78225c4a2396b). Measured source: `c7ca21d4a10f97dabb1acfaf2cbda663c02c98a3`. The completed job status and SHA-256-verified archive are retained. Later evidence-only commits preserve this runtime. No public submission or partner-track claim is made.

Scope: eligible in-library dense Qwen3 text full fine-tuning on one Hopper, BF16, stock AdamW selection, accumulation one, per-step logging, zero KL/dropout and the existing unpadding constraints. Other runs keep legacy behavior under auto; explicit on rejects unsupported runs. The original and previous-refinement reference kit/config/data remain unchanged. Exact versions and dataset checksums are in the JSON summary.

Builds on Halo's BF16 optimizer, stochastic rounding, step guard, packed-row helpers and retention; PyTorch foreach norms/checkpointing; Transformers Qwen3 and attention dispatch; TRL selective log-softmax; FlashAttention. The cached Hopper implementation comes from this project's earlier work-hopper-adamw branch.

Platforms used: local Mac for authoring, Git, lint and artifact analysis; Hugging Face CPU Jobs for contracts and CPU validation; one H200 job for native tests, both official comparisons and phase replays. Code was finished and privately published before the GPU was rented.
