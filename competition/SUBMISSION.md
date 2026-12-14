# Submission

Track: **opt-hf**. Category: **other**. Model: **Qwen/Qwen3-4B-Instruct-2507**.
Reference row: `qwen3-4b-offline-grpo-1gpu`.

Team lead: @morphym

Private submission branch: `work-submission`. Intended public submission branch: `work-submission`, not published.

## Method

We introduce a minimal set of refinements inspired by *nature dynamics*, built around model-agnostic principles.
Rather than relying on a conventional static execution pipeline, we replaced it with three minimal refinements:

1. **Homeostatic Activation Retention (`f5b2d67a`).** A bidirectional memory-pressure price
   $\lambda_{t+1}=\operatorname{clip}(\lambda_t\exp(\eta(p_t-p^*)))$ lets attention and MLP sub-blocks compete
   locally through $V_{i,b}>\lambda_t$. Activations are retained when memory permits; rising pressure checkpoints
   lower-value blocks first. Decisions stay fixed through the corresponding forward and backward.
2. **Demand-Driven Unpadding & Compacted Head (`c2ab2533`).** Real prompt/completion tokens form a packed stream
   with explicit cumulative sequence lengths for FA3 varlen. Tensor-valued `logits_to_keep` selects valid
   completion prediction rows before `lm_head`. The DAPO numerator, denominator and sample order are preserved.
3. **In-Register Optimizer Channeling & Contiguous B=1 Dispatch (`1ce71bfe`).** Device norm reduction supplies
   `defer_grad_scale()` to Hopper multi-tensor AdamWBF16. Clipping is applied in registers with the original BF16
   rounding, removing the separate gradient-scaling pass. Single-row batches use contiguous SDPA; larger batches
   use packed FA3. Gradient buffers are still released with `set_to_none=True`.

The full implementation currently targets eligible dense Qwen3 offline GRPO on one Hopper GPU. The principles
are general; support and speedups across other architectures are not established. See
[refinement.md](refinement.md) for the mathematics, exact scope, dependencies and remaining costs.

## Results and validation

The previously completed official Qwen3-4B comparison measured **2.541×** over original Halo, with three
interleaved repeats per side and all required checks passing at both points. Measured runtime:
`c7ca21d4a10f97dabb1acfaf2cbda663c02c98a3`; evidence commit: `1ce71bfe`.
[Measured evidence](artifacts/offline-refine3/REPORT.md) accompanies the unchanged manifest result.

The fresh H200 sweep was stopped at the participant’s request. Twelve completed comparison points passed
all required checks, with 72 paired timed runs across four Qwen3 sizes. Batch 64 on Qwen3-0.6B was refused
before training; Qwen3-8B batch 8 was interrupted. [All results and incomplete points](artifacts/portable-bench/REPORT.md)
are retained separately from the official row. RTX performance is unmeasured. The launcher has ten passing
focused CPU checks; conventions have 766 passes, four skips and two reproduced inherited failures.

## Reproduction

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200, the manifest's base-compatible command is:

```bash
HALO_OFFLINE_RETENTION=on HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto \
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu \
  --point 6144x8 --root /tmp/halo-reference --timeout 300
```

[reproduce.md](reproduce.md) gives the full paired comparison, both required points, public inputs and the
separate portable sweep. Reference code, configurations, data and judging tolerances are unchanged.

## Platforms used

Hugging Face CPU Jobs ran validation; single-H200 Jobs ran comparisons and native checks in the pinned Halo
image. Materials include Halo, PyTorch, Transformers Qwen3, TRL, FlashAttention 3/2, and the pinned public model
and UltraFeedback dataset listed in [refinement.md](refinement.md#materials). No partner track is entered.

## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
