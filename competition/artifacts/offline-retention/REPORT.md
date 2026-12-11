# Activation retention in Qwen3-4B offline GRPO

The official reference comparison measured a **1.4051× geometric-mean throughput gain (+40.51%)** across batch sizes 1 and 8 on one H200. All required correctness checks passed, and both speedups exceeded the harness's noise margin.

## Measurement

| Batch | Base completions/s/GPU | Retention completions/s/GPU | Speedup | Base peak allocated GiB | Retention peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.4837 | 7.0790 | 1.5788× | 31.4813 | 31.4813 |
| 8 | 11.3230 | 14.1599 | 1.2505× | 31.6493 | 79.7291 |

Rates are medians of three clean launches per side, measured over steps 6–100. Peak allocation is the maximum across those launches, using the reference recorder's CUDA allocated-memory peak. Four separate warm-up launches were discarded. Instrumented diagnostic replays do not supply these headline measurements.

- Row: `qwen3-4b-offline-grpo-1gpu`, both required `6144x1` and `6144x8` points.
- Model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Base: `d18283633f241412d888c2d9a3c3858698be38bd`.
- Candidate: `3637a480c0f3ecd6125904ad37a91cb46bd0e9dc`.
- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; seed 42; 100 optimizer steps per launch.
- Dataset: `openbmb/UltraFeedback`, revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`, `ultrachat.jsonl`; 2,048 selected groups of four rated completions.
- Canonical data SHA-256: `41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5`.

The kit, configuration, canonical data and measured checkout passed the harness's integrity checks. The isolated candidate starts directly from the reference base; earlier weight-sync and optimizer experiments are absent.

## Controller and mathematical scope

For decoder layer index `i` from 0 to 35, attention has retention value `2/(36-i)` and MLP has value `1/(36-i)`. A block retains its activations when its value exceeds the active threshold λ; otherwise PyTorch non-reentrant checkpointing recomputes that block during backward.

After forward, the controller samples `p = torch.cuda.memory_allocated(device) / total_memory`. After a successful backward it updates:

```text
λ_next = clip(λ * exp(p - 0.72), 1e-6, 2.0)
```

The initial threshold is 2.0. Decisions remain fixed through each backward. On an eligible forward/backward OOM, the retry clears partial gradients and deferred metrics, restores CPU/CUDA RNG state, and increases λ until the checkpoint policy changes. Optimizer-step OOM recovery is outside this retry path.

In each measured candidate launch, all 72 subblocks were retained from step 9 at batch 1 and step 11 at batch 8. The maximum logged end-forward pressures were about 19.92% and 55.34%, respectively. These percentages are forward samples, while the table reports allocated-memory peaks over training.

This change alters storage versus recomputation. Loss, denominator, optimizer, padding, attention backend and vocabulary projection remain those of the reference implementation. Mathematical equivalence of checkpointing does not imply bitwise-identical BF16 training trajectories.

## Correctness and CPU validation

| Batch | Step-1 loss, both sides and every repeat | Mean loss, base | Mean loss, retention | Allowed absolute mean difference |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.8721879124641418 | 0.0101962070 | 0.0101411623 | 0.0016047164 |
| 8 | 0.11465130746364594 | -0.1181615033 | -0.1178079779 | 0.0049395067 |

The mean-loss check uses steps 2–100 and aggregates the three launch means per side. Finite losses, batch digests, step-1 loss and mean loss all passed. The separately printed optimizer bookkeeping also matched: 398 parameters stepped with gradients on each side. That bookkeeping is not a direct weight/gradient tensor comparison.

The final focused CPU run passed 29 tests in 22.40 seconds, covering retention adaptation, priority ordering, allocated-memory sampling, FP32/BF16 loss and gradient parity, checkpoint decisions through backward, simulated OOM cleanup, resume state, eligibility guards and class-forward conventions.

The wider CPU suite reached its time limit at 46% and remains incomplete. It emitted three top-level failure markers. The GPT-OSS BF16 gradient-cosine failure was reproduced on the unchanged base in the same image; the other two remain untriaged because the job ended before pytest printed their tracebacks. A separate broader offline-GRPO selection also produced only a partial log before the CPU job ended. These outcomes are preserved alongside the passing focused log.

## Diagnostic timing

The completed batch-1 replays gave these mean CUDA elapsed intervals over steps 6–100:

| Phase | Base ms | Retention ms |
| --- | ---: | ---: |
| Backbone forward | 58.48 | 35.74 |
| Backbone backward, including recomputation and gradient accumulation | 105.23 | 43.75 |
| Head and loss | 5.13 | 3.98 |
| Optimizer | 34.71 | 33.75 |
| Other, including clipping | 15.64 | 16.80 |
| Entire step | 219.20 | 134.01 |

The backbone interval fell from 163.71 to 79.48 ms. Sign-metric work moves from loss forward into the residual bucket on the candidate; head/loss plus residual stays about 20.78 ms on both sides. These events include launch gaps and instrumentation overhead, so the clean comparison supplies the throughput result.

Base batch-8 timing also completed: backbone forward/backward totaled 646.22 ms and the entire step 701.97 ms. The final candidate batch-8 diagnostic was stopped during its first step by the 1,700-second hard limit, so there is no measured candidate batch-8 phase split. All twelve clean measured launches had already completed. The overall job exit was 124, while the archive producer recorded 0; the saved job status takes precedence.

The returned archive passed its SHA-256 and byte-count checks. The controller's GPU results and the passing clean verdict are independent of the unfinished optional diagnostic.

## Reproduction and limits

From the candidate checkout, inside the pinned image on one H200:

```bash
HALO_OFFLINE_RETENTION=on python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/retention-data --out /tmp/retention-results --timeout 300
python scripts/benchmarks/reference/compare.py report /tmp/retention-results
```

The tested path is dense single-device full fine-tuning with accumulation one, dropout/cache disabled, non-reentrant checkpointing and the beta-zero full-logits objective. Forward allocation is not a peak-memory guarantee. No separate longest-sequence or real-OOM stress run was performed. The controller's priority values are a heuristic; this comparison does not establish optimal checkpoint placement.

## Platforms used

[Hugging Face Jobs](https://huggingface.co/jobs/Pawitt/6b1bd39f7e960a4a6338746f) ran the clean comparison and subsequent diagnostic training on one H200. CPU validation used a separate CPU job in the same image. The code was pushed to the private development branch before the comparison. Public submission remains pending.

Team lead: @morphym
