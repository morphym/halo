# Stopped H200 sweep results

The participant stopped the sweep on December 14, 2026 at 06:30 UTC (12:00 IST). The GPU job exited and no GPU job remains active. All raw results, warm-ups, failure logs and partial recordings are retained.

**Twelve completed comparison points passed every required check**, with three original-Halo and three modified launches per point: 72 paired timed runs. Two planned points have no complete comparison. The earlier standalone SDPA compatibility check is stored separately and is excluded from this table.

## Source and protocol

- GPU: NVIDIA H200, UUID `GPU-1168e219-a351-eb67-0ec5-528d65150dc5`, driver `595.112.13`; 143,771 MiB physical memory.
- Base: `d18283633f241412d888c2d9a3c3858698be38bd`; measured candidate: `61ba27c196855c0d3421914be32cb8f5a95f82f8`.
- Training code matches `1ce71bfe`; this sweep adds models and batches, with no further training optimization.
- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each launch uses 100 steps and seed 42; throughput covers steps 6–100. Each side has a discarded warm-up at each point.
- Data, model revisions and configuration are pinned in the raw archive. The unchanged reference functions judge finite loss, batch digests, step-1 loss and mean loss.
- Rates are median trained completions per second per GPU. Peaks are maximum allocated GiB across the three timed repeats. Displayed rates/memory are rounded; gain figures below are truncated to four decimal places. Exact values and all verdicts are in [recovered-summary.json](recovered-summary.json).

## Completed comparisons

| Model | Batch | Original /s/GPU | Modified /s/GPU | Gain | Peak GiB original | Peak GiB modified | Checks |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen/Qwen3-4B-Instruct-2507 | 1 | 4.46 | 8.42 | 1.8883× | 31.48 | 31.48 | Pass |
| Qwen/Qwen3-4B-Instruct-2507 | 8 | 11.33 | 39.13 | 3.4540× | 31.65 | 46.01 | Pass |
| Qwen/Qwen3-4B-Instruct-2507 | 16 | 10.09 | 43.60 | 4.3193× | 36.63 | 63.51 | Pass |
| Qwen/Qwen3-0.6B | 1 | 6.08 | 12.50 | 2.0570× | 5.08 | 5.55 | Pass |
| Qwen/Qwen3-0.6B | 8 | 35.87 | 85.04 | 2.3709× | 8.93 | 12.69 | Pass |
| Qwen/Qwen3-0.6B | 16 | 34.62 | 160.97 | 4.6503× | 14.46 | 19.84 | Pass |
| Qwen/Qwen3-0.6B | 32 | 31.80 | 221.97 | 6.9799× | 26.13 | 34.59 | Pass |
| Qwen/Qwen3-1.7B | 1 | 5.79 | 11.42 | 1.9706× | 14.04 | 14.04 | Pass |
| Qwen/Qwen3-1.7B | 8 | 25.47 | 73.21 | 2.8746× | 15.91 | 22.88 | Pass |
| Qwen/Qwen3-1.7B | 16 | 23.36 | 95.48 | 4.0882× | 22.14 | 33.02 | Pass |
| Qwen/Qwen3-1.7B | 32 | 21.43 | 104.24 | 4.8644× | 35.31 | 54.25 | Pass |
| Qwen/Qwen3-8B | 1 | 4.43 | 7.41 | 1.6727× | 61.10 | 61.10 | Pass |

The completed Qwen3-4B grid covers batches 1/8/16 and has an exploratory geometric-mean gain of 3.0428×. Qwen3-1.7B covers 1/8/16/32 and has 3.2579×. These use different workload grids from the official two-point Qwen3-4B result; the manifest’s previously verified 2.541× result is unchanged. No cross-model or cross-GPU aggregate is claimed.

Qwen3-0.6B has four passing completed points, but its planned batch 64 was rejected. Qwen3-8B has one passing point and an interrupted batch 8. Whole-sweep gains are not claimed for these incomplete models.

## Unmeasured and interrupted points

| Model | Batch | Outcome |
|---|---:|---|
| Qwen3-0.6B | 64 | Candidate warm-up rejected before training by the existing full-logits guard: 64 × 6,145 × 151,936 × 4 bytes = 222.6 GiB. This is a declared-cap configuration refusal, not a measured OOM. No base repeats ran. |
| Qwen3-8B | 8 | Stopped at the participant’s request. One candidate timed recording and warm-ups are retained, with zero completed base timed runs. No paired speedup or loss-parity verdict is assigned. |

The 6,144-token cap, full-logits guard and judging tolerances were preserved. The failed batch-64 point is not evidence that compacted execution would physically exhaust memory at the dataset’s actual lengths. The interrupted point is not treated as a fit failure or a passing comparison.

## Stored evidence

- [Complete raw GPU archive](h200-stopped.tar.gz): 6,075,442 bytes, 107 recording files including warm-ups and the separate historical compatibility run. All configurations, launch records and logs are included.
- [Raw integrity record](h200-stopped-integrity.json): SHA-256 `786827f1cf596d95af9b3fd556e11370f74b3ca25222d125895b4bb81c4859ce`.
- [Stop provenance](h200-stop-provenance.json) records the intentional TERM/INT and provider ERROR/exit-1 status. It is an interrupted run, not a completed whole-sweep success.
- [CPU recovery validation](recovery-validation.json) confirms that rejudging reproduces the original Qwen3-4B and Qwen3-1.7B verdicts exactly, and recovers the earlier completed points from models whose original summary stopped before judging.
- [CPU analysis archive](postprocessing.tar.gz), [integrity](postprocessing-integrity.json) and [analysis inputs](postprocessing-inputs.tar.gz) retain the postprocessing procedure. It used the frozen source and unchanged reference judging functions, checked the raw archive SHA-256, and required 100 steps for each fitting launch.
- A second copy of the raw archive is in the private bucket at `hf://buckets/Pawitt/jobs-artifacts/halo-portable-h200-v2/job-artifacts.tar.gz`.
- [GPU job](https://huggingface.co/jobs/Pawitt/6b1f6a5883f78225c4a41d5f) stopped; [CPU postprocessing job](https://huggingface.co/jobs/Pawitt/6b1f8d94cc12545d65685464) completed. No RTX job was launched.

## Reproduction limits

The committed launcher’s historical defaults include the batch-64 request, so it can reproduce that refusal. For a completed H200 Qwen3-0.6B comparison at the same cap, explicitly select batches `1,8,16,32`. For later RTX testing, use its SDPA-retention profile with small models and batches `1,8,16`; RTX performance remains unmeasured. No additional SDPA-only H200 test was run after the participant restricted it to later RTX work.

Unfinished launcher/reporting changes were saved outside Git when the participant stopped the task. The submission retains its tested launcher and unchanged training implementation.
