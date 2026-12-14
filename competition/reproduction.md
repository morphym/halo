# Reproduction

Use this repository's `work-submission` branch. Its training implementation matches the verified `1ce71bfe`
version; the portable launcher and submission documentation are additional files.

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. Put scratch outside the checkout on a disk
with space for public weights, data and logs. No package installation, access token, external rollout server
or logging service is required. Model and dataset revisions are pinned.

## Official paired comparison

This compares original Halo `d18283633f241412d888c2d9a3c3858698be38bd` with the clean current checkout at
both required batches, 1 and 8. Each launch trains 100 steps; each side has three interleaved repeats and
discarded warm-ups. Commit changes first because the harness rejects a changing source tree.

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto \
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/halo-reference --out /tmp/halo-reference/results/official --timeout 300

python scripts/benchmarks/reference/compare.py report /tmp/halo-reference/results/official
```

The harness builds the baseline from the specified commit, checks the unmodified kit and input hashes, and
applies its existing judging functions. Keep every point, including slowdowns and failures. A result block is
emitted only when the harness requirements pass. Throughput covers steps 6–100; the loss checks also inspect
the earlier updates. The pinned inputs and exact objective are described in [refinement.md](refinement.md).

## Base-compatible single measurement

The manifest uses this existing command so judges can execute it separately on the original base and on
this branch, in the same environment:

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto \
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu \
  --point 6144x8 --root /tmp/halo-reference --timeout 300
```

It builds missing data and prints a `REFERENCE_RESULT` record. One launch alone does not establish a
three-repeat speedup; use the paired command for the full comparison. Original Halo ignores the new switches
because it has no implementation of these refinements. Both sides use the same GPU, data and seed.

## Additional models and larger batches

The new portable driver reuses the unchanged recorder and judges with separate model configurations.
These are exploratory comparisons, not official reference rows. It detects one GPU and records its UUID,
driver and memory. Run on H200 with the full Hopper profile:

```bash
# CPU-only preview.
python scripts/benchmarks/portable/run.py --gpu h200

# Execute the model-specific default sweep on H200.
python scripts/benchmarks/portable/run.py --run --root /tmp/halo-portable

# Target larger batches on a small model.
python scripts/benchmarks/portable/run.py --run --models qwen3-0.6b --batches 16,32 \
  --root /tmp/halo-portable-large
```

The defaults test Qwen3-4B at batches 1/8/16, Qwen3-0.6B at 1/8/16/32/64, Qwen3-1.7B at 1/8/16/32,
and Qwen3-8B at 1/8. There are 112 launches including warm-ups, so this sweep is longer than the official-row
rerun. The historical batch-64 request is refused by the unchanged logits guard at this cap; explicitly
select `1,8,16,32` for a complete Qwen3-0.6B sweep. See the [stopped-run report](artifacts/portable-bench/REPORT.md)
for complete grids and preserved refusals. The H200 profile preserves the verified internal B=1 SDPA and B>1 FA3 varlen dispatch. It does not
request a separate SDPA-only compatibility run.

For later RTX PRO 6000 Blackwell testing, use `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and small models:

```bash
python scripts/benchmarks/portable/run.py --run --path sdpa-retention \
  --models qwen3-0.6b,qwen3-1.7b --batches 1,8,16 --root /tmp/halo-portable-rtx
```

That profile enables SDPA and retention, and disables the Hopper optimizer and varlen unpadding paths.
RTX performance is unmeasured. On multi-GPU hosts add `--device <physical-index-or-GPU-UUID>` to select one
card. See the [launcher guide](../scripts/benchmarks/portable/README.md) for model pins and fit caveats.
