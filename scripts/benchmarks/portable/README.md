# Portable single-GPU comparisons

This branch starts at the verified **1ce71bfe / 2.541194×** version. Training code is unchanged: neither the decoder
compilation experiment nor persistent-gradient experiment is included. The new files plan and measure several
dense Qwen3 models against **original Halo d1828363** on the same GPU, data, seed and settings.

The driver detects the actual GPU with `nvidia-smi`, selects exactly one device by UUID and records its name,
compute capability, memory and driver. Plan-only mode can run on a CPU machine with an explicit `--gpu` profile.
Training runs inside the pinned Halo image, with a clean committed checkout. No package installation or image
modification is performed. The reference kit/config/data files remain unchanged.

| GPU / path | Image | Attention | Enabled optimizations |
|---|---|---|---|
| H200, auto | hopper-1.3.0 | Original automatic selection | retention, unpadding, Hopper step |
| RTX PRO 6000 Blackwell, auto | blackwell-1.3.0 | SDPA | retention; unpadding and Hopper step off |
| Either, `--path sdpa-retention` | Image matched to hardware | SDPA | retention; unpadding and Hopper step off |

RTX PRO 6000 uses the compatible SDPA/retention path to preserve that optimization. Its gain is **not measured**
yet, and the H200 2.541× result must not be extrapolated to it. RTX 6000 Ada is a different GPU and is refused by
this launcher. On a multi-GPU host select a physical card explicitly with `--device <index or GPU UUID>`.

## Models and sweep

Pinned public configurations and revision SHAs are in [models.json](models.json) and [model_configs](model_configs).
Parameter counts deduplicate tied embeddings and are checked against Transformers models instantiated on meta.
The state floor is BF16 weights, BF16 moments and gradients (8 bytes/unique parameter), **excluding activations,
logits, workspaces and allocator overhead**. It is not a promise that a batch fits.

| Model | Unique parameters | State floor GiB | Default H200 batches | Default later RTX batches |
|---|---:|---:|---|---|
| Qwen3-0.6B | 596,049,920 | 4.44 | 1, 8, 16, 32, 64 | 1, 8, 16, 32 |
| Qwen3-1.7B | 1,720,574,976 | 12.82 | 1, 8, 16, 32 | 1, 8, 16 |
| Qwen3-4B-Instruct-2507 | 4,022,468,096 | 29.97 | 1, 8, 16 | optional: 1, 8 |
| Qwen3-8B | 8,190,735,360 | 61.03 | 1, 8 | optional: 1 |

RTX defaults select only 0.6B and 1.7B. H200 defaults select all four models. Override either list explicitly.
Larger batches up to 64 are accepted. Each point runs 100 steps, three interleaved repeats per side, and a
discarded warm-up per side. The default H200 sweep has **112 launches** including warm-ups; it is a substantial
benchmark, not a smoke test. Out-of-memory outcomes, failed launches and failed correctness checks are retained.

## Run

From this checkout inside its matching Halo 1.3.0 image (`whitehalo==1.3.0` selects the host's image):

```bash
# Preview without a GPU or training.
python scripts/benchmarks/portable/run.py --gpu h200
python scripts/benchmarks/portable/run.py --gpu rtx-pro-6000

# Detect hardware and execute the H200 sweep. Scratch/results must be outside the checkout.
python scripts/benchmarks/portable/run.py --run --root /scratch/halo-portable

# Later, on RTX PRO 6000: small models, explicit compatible path.
python scripts/benchmarks/portable/run.py --run --path sdpa-retention \
  --models qwen3-0.6b,qwen3-1.7b --batches 1,8,16 --root /scratch/halo-portable

# A targeted larger-batch comparison.
python scripts/benchmarks/portable/run.py --run --models qwen3-0.6b --batches 16,32,64
```

The driver copies the base-built pinned UltraFeedback rollout text byte for byte into each experiment's data
directory. Each model tokenizes the same text itself. Both sides share the identical generated configuration;
only model/revision and the hardware-compatible attention setting differ from the source recipe. No optimizer,
loss, seed, step count or data-generation rule is changed. The 100-step set supports batches through 64.

`summary.json` contains per-model/per-batch rates, peak allocated VRAM, repeat values, loss and digest checks,
fit failures and judged noise margins. Raw recordings/configurations/logs are retained beside it. Completed
launches resume only under the same source/model/hardware identity. The unchanged reference recorder, launch
guards and judging functions perform measurement and checks. **These custom multi-model/batch experiments are
exploratory, not official reference rows or competition result blocks.** Models and GPU types are reported
separately; no cross-model or cross-GPU speedup is implied.

## Other single-GPU reference models

The official table also contains Qwen3-4B SFT and SFT-LoRA, Inkling-2-Mini SFT-LoRA and Muse Glimmer 30B SFT-LoRA.
Those are outside this offline-GRPO optimization's active path, so they are controls rather than promised gains.
Inkling has H200 fit measurements in its row notes; Muse's one-GPU measurement is on B300. Neither row has a
validated RTX PRO 6000 result here. The portable sweep therefore focuses on supported dense Qwen3 offline GRPO.
