# Submission

## Track

- Track: opt-hf; category: other
- Model: Qwen/Qwen3-4B-Instruct-2507
- Reference row: qwen3-4b-offline-grpo-1gpu
- Team lead: @morphym
- Private development branch: work-offline-refine3
- Public submission branch: not published

## Method

This refinement stacks on the measured c2ab2533 runtime. Supported single-Hopper offline training enables the cached multi-tensor AdamWBF16 implementation from work-hopper-adamw through an instance flag. Direct optimizer constructors retain legacy SM90 single-tensor dispatch; the existing SM100/103 kernel and upstream tests remain unchanged.

Torch's batched per-parameter norms, dtype and final reduction are preserved. The device clip coefficient is deferred into the optimizer with the original gradient-dtype rounding. Model.zero_grad still discards gradients, preserving retention retry and unused-parameter behavior. HF's scalar NaN/Inf loss filtering is disabled only on eligible runs; logging and the existing non-finite update guard remain active.

On the same loaded Qwen3 model, single-row batches use SDPA with completion-only head selection, and multi-row batches use unpadded FA3 varlen. The selected backend remains fixed through checkpoint backward. The objective, DAPO denominator, sampler and pressure-retention policy are unchanged. No last-layer prompt bypass or negative-floor pruning is included.

## Results

Native GPU and official reference measurements are pending. 172 focused CPU tests passed, including unchanged fused-launch and stochastic-rounding tests, deferred-clip update parity, alternating attention, retention and non-finite step handling. The full convention suite completed with 766 passed, 4 skipped and two inherited failures reproduced on c2ab2533; no new failures. Historical results under offline-unpadding do not measure this candidate.

## Reproduce

Use public.ecr.aws/whitecircle/halo:hopper-1.3.0 on one H200:

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto \
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 \
  --root /tmp/refine3-data --out /tmp/refine3-results --timeout 300
python scripts/benchmarks/reference/compare.py report /tmp/refine3-results
```

The comparison against c2ab25331849fb431984fabc00854efaed64675c isolates this refinement. HALO_OFFLINE_STEP=off restores the previous runtime path. The reference kit, config and generated data remain unchanged.

## Materials and platforms

Builds on Halo's BF16 stochastic optimizer, step guard, packed-row helpers and retention code; PyTorch norm reduction/checkpointing; Transformers Qwen3 attention and Tensor logits selection; TRL selective log-softmax; FlashAttention 3/2. Model and data revisions are pinned by the unchanged reference row. The integrated cache comes from this project's earlier work-hopper-adamw branch.

Hugging Face CPU Jobs provides validation; one H200 job will provide native tests, comparisons and diagnostics after code publication. No partner track is entered. The mutable Qwen3 attention selection supports sequential training forwards, not concurrent calls on the same model. Pre-optimizer callbacks see unscaled gradients with deferred clipping.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
