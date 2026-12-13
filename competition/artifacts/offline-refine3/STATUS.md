# Refinement 3 validation status

The runtime stacks on measured c2ab2533. All 172 focused CPU tests passed, including the byte-identical upstream fused-launch and optimizer-SR files. The original update kernel and legacy dispatch remain unchanged. The full convention suite completed: 766 passed, 4 skipped and two inherited failures reproduced on c2ab2533, with no new failures. GPU verification and all throughput claims are pending.

The new device norm preserves torch's BF16 per-tensor and final rounding, followed by a device coefficient deferred into the optimizer. Model.zero_grad still releases gradients. Single-row SDPA and multi-row FA3 share one loaded model; backend selection remains fixed through backward. Native GPU tests must pass before the launcher starts reference measurements.

The launcher runs original Halo and previous-refinement comparisons, three repeats per side at both required points, followed by previous/candidate phase replays. It exits automatically and emits a SHA-256-verified archive.
