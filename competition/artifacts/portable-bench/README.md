# Portable Qwen3 comparisons

The [launcher](../../../scripts/benchmarks/portable/README.md) starts from the verified 1ce71bfe version. Training
code and the reference kit are unchanged. These additional model/batch sweeps are exploratory; the existing
2.541194× official Qwen3-4B H200 result is not a claim about another model or GPU.

CPU release validation ran in the unmodified Hopper 1.3.0 image on
[HF CPU job 6b1f6647cc12545d6568001d](https://huggingface.co/jobs/Pawitt/6b1f6647cc12545d6568001d):

- Nine focused checks passed, including device binding before Torch imports and unique model parameter counts.
- Full conventions: 766 passed, four skipped, two inherited failures reproduced on 1ce71bfe; zero new failures.
- Ruff passed. The compressed archive contains JUnit, logs and the baseline comparison; its checksum is recorded.
- The exact ten source-file hashes tested are in tested-source-sha256.json. The CPU checkout overlays these files
  on 1ce71bfe; its Git HEAD alone therefore does not identify the overlay.

The two inherited failures concern GPT-OSS routing gradient cosine tolerance and the old retention test's
standalone entry point. Neither was changed in this branch.

Fresh H200 measurements are pending. RTX PRO 6000 measurements are deferred. Its profile selects SDPA with
retention enabled and the Hopper-specific unpadding/step paths disabled. No RTX speedup has been measured.
