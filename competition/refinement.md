# Nature dynamics refinements for offline GRPO

Team lead: @morphym

We introduce a minimal set of refinements inspired by *nature dynamics*, built around model-agnostic principles.
Rather than relying on a conventional static execution pipeline, we replaced it with three minimal refinements:
homeostatic activation retention, demand-driven token/head compaction, and in-register optimizer channeling
with contiguous single-row dispatch.

The inspiration describes resource allocation. Correctness follows from checkpoint recomputation, isolated
causal attention, linear-map selection and the original optimizer arithmetic. The full implementation currently
targets eligible dense Qwen3 offline GRPO on one Hopper GPU. General principles do not establish support or
speedup across other architectures. The [submission](SUBMISSION.md) and [reproduction commands](reproduction.md)
give the entry points.

## The objective being preserved

The reference recipe uses probability-weighted offline DAPO with zero KL coefficient. For completion row
$i$, let $A_i$ be its precomputed advantage, $G_i$ its group size, $m_{it}$ its supervision mask, and
$q_{it}=\log\pi_\theta(c_{it}\mid P_i,c_{i,<t})$. The existing scheduled floor is $c_s$:

```math
\bar q_{it}=\begin{cases}\max(q_{it},c_s),&A_i<0,\\q_{it},&A_i\ge0,\end{cases}
\qquad \ell_{it}=-A_i\exp(\bar q_{it}),
```

```math
T_i=\sum_t m_{it},\qquad Z=\sum_i G_i^{-1}T_i,\qquad
L=\frac{\sum_i G_i^{-1}\sum_t m_{it}\ell_{it}}{\mathrm{where}(Z=0,1,Z)}.
```

The numerator, weighted token denominator, rewards, advantages, floor schedule, sampler order and samples in
each optimizer step stay unchanged. The source is `halo/trainers/grpo/objective/offline_loss.py`. These
refinements use the existing floored probability objective and introduce no importance-ratio clipping.

## 1. Homeostatic Activation Retention

The first measured refinement is recorded in `f5b2d67a`. A shared price determines which attention/MLP
activations remain available for backward. Retained sub-blocks run normally; checkpointed sub-blocks recompute
their forward through PyTorch's non-reentrant checkpointing.

After loss forward and before backward, the controller samples current allocated CUDA memory:

```math
p_t=\frac{\mathrm{memory\_allocated}(\mathrm{device})}{M_{\mathrm{device}}},\qquad
\lambda_{t+1}=\mathrm{clip}_{[10^{-6},2]}
\left(\lambda_t\exp\!\left(\mathrm{clip}_{[-1,1]}(\eta(p_t-p^*))\right)\right).
```

Current settings are $p^*=0.72$, $\eta=1$ and initial $\lambda_0=2$. This samples allocated pressure at that
boundary, not reserved memory or a prediction of the entire step's peak. CUDA peak counters are not reset.
The price stays fixed through forward and backward; successful backward commits the next price.

For decoder index $i\in\{0,\ldots,N-1\}$:

```math
V_{i,\mathrm{mlp}}=\frac{1}{N-i},\qquad
V_{i,\mathrm{attn}}=\frac{2}{N-i},\qquad
\mathrm{retain}(i,b)\iff V_{i,b}>\lambda_t.
```

These values are a fixed lifetime/compute heuristic. Increasing the price checkpoints lower-layer MLP blocks
first; decreasing it restores retention. The feedback is bidirectional; its fixed values do not optimize
FLOPs per byte.
Deterministic recomputation evaluates the same sub-block function and vector-Jacobian product, preserving
the real-arithmetic gradient.

On a forward/backward OOM, partial gradients and the failed graph are discarded, CPU/CUDA RNG state is
restored, and the same microbatch retries before an optimizer update. The price rises by factors of four
until the checkpoint policy changes. An OOM with every sub-block checkpointed propagates. Optimizer OOMs
are outside this retry boundary; the controller cannot guarantee that a future batch fits.

The gate requires one CUDA device, full trainability, no cache or dropout, non-reentrant checkpoints,
accumulation one, per-step logging and a supported stock AdamW selection. MoE, images, looped models,
distributed layouts, activation offload, another checkpoint policy and compilation are excluded. The code is
`halo/trainers/grpo/offline/retention.py`; ordinary trainer log history saves and restores its next price.

## 2. Demand-Driven Unpadding & Compacted Head

The second measured refinement is recorded in `c2ab2533`. A rectangular batch has prompt/completion widths
$P_{\max},C_{\max}$; row $i$ has real lengths $P_i,C_i$. Its live span and packed boundaries are:

```math
[P_{\max}-P_i,\;P_{\max}+C_i),\qquad S_0=0,\quad S_{i+1}=S_i+P_i+C_i.
```

Concatenating these spans removes padding from every decoder layer. Int32 cumulative lengths $S_i$ isolate
the rows in FA3 varlen causal attention. Every real prompt and completion token remains. Position IDs retain
each row's original padded-column offset $P_{\max}-P_i$, preserving the inputs to RoPE.

The head receives only hidden states predicting valid completion targets. Let $H$ be hidden states, $W$ the
vocabulary weights and $R$ a row-selection matrix. Selection commutes with the vocabulary projection:

```math
R(HW^\mathsf{T})=(RH)W^\mathsf{T},\qquad
\nabla_H L=R^\mathsf{T}(\nabla_{Z_{\mathrm{sel}}}L\,W),\qquad
\nabla_W L=(\nabla_{Z_{\mathrm{sel}}}L)^\mathsf{T}(RH).
```

The first completion target uses the last real prompt hidden state; subsequent targets use their preceding
completion states. Tensor-valued `logits_to_keep` selects these rows inside the root forward, preserving
autocast and output casting. The selected token log-probabilities are scattered into the original small
completion grid. Padded slots have zero supervision weight, so neither part of the DAPO reduction changes.

Logits for valid targets are still materialized. This stack does not implement a chunked fused linear loss,
floor-clamped-token backward pruning, prompt-prefix sharing, sibling regrouping or final-layer prompt bypass.
Different float attention kernels can differ numerically, so trajectory checks remain necessary. The code is
`halo/trainers/grpo/offline/unpadding.py`.

## 3. In-Register Optimizer Channeling & Contiguous B=1 Dispatch

The third measured stack is recorded in `1ce71bfe`; its measured training implementation is `c7ca21d4`.
The original torch per-tensor norm dtype, ordering and final norm reduction produce:

```math
n=\left\|\big(\|g_1\|_2,\ldots,\|g_K\|_2\big)\right\|_2,\qquad
\alpha=\min\left(1,\frac{g_{\max}}{n+10^{-6}}\right).
```

The code uses `torch.nn.utils.get_total_norm(..., foreach=True)`, preserving the original reduction semantics.
The coefficient remains on the GPU; `defer_grad_scale()` supplies it to the optimizer. BF16 clipping preserves
the original in-place operation's casts:

```math
g'_j=\mathrm{RN}_{\mathrm{BF16}}
\left(g_j\,\mathrm{RN}_{\mathrm{BF16}}(\alpha)\right).
```

The Hopper multi-tensor update loads a gradient, scales and rounds it in registers, and applies AdamW.
Its temporary FP32 moments and update are:

```math
m_t=\beta_1m_{t-1}+(1-\beta_1)g',\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)(g')^2,
```

```math
\theta_t=(1-\eta_t w)\theta_{t-1}
-\frac{\eta_t}{1-\beta_1^t}
\frac{m_t}{\sqrt{v_t}/\sqrt{1-\beta_2^t}+\epsilon}.
```

The weight update uses the unrounded temporary moments. The first moment is stored with nearest BF16
rounding; the second moment and weight use Halo's stochastic rounding. Parameter names, optimizer steps
and element offsets retain the original random-noise mapping and arithmetic association.

Removing the separate scaling pass avoids reading and writing the gradient buffer once. For
4,022,468,096 BF16 gradient elements, this is $2\times2\times4{,}022{,}468{,}096$ bytes, approximately
16.09 GB of computed traffic. A time saving must be measured separately. The norm read and optimizer's
own reads remain. Compatible tensors use multi-tensor launches and validated cached descriptor tables.
Released or changed gradient addresses can rebuild the cache: `model.zero_grad(set_to_none=True)` remains
unchanged, and a cache hit on every step is not promised. Legacy SM100/103 dispatch remains unchanged;
the eligible Hopper optimizer instance enables its separate path.

For $B=1$, the ordinary collator has no inter-row padding. The scorer selects contiguous completion prediction
rows and uses SDPA, avoiding varlen packing and its host mask read. For $B>1$ on H200 it uses packed FA3.
The backend remains fixed through checkpoint recomputation and backward; switching assumes sequential calls
on the same loaded model. The implementation is in `halo/trainers/grpo/offline/step_optimizer.py`,
`halo/optimizers/adamw_bf16.py` and the scorer above.

Multi-row mask metadata still reaches the host, and the existing non-finite step guard remains active.
Pre-optimizer callbacks see unscaled gradients. The stack uses BF16 without FP8, whole-step compilation or
CUDA graphs. Later persistent-gradient and compilation experiments are excluded from this branch.

## Reproduction and validation

Use [reproduction.md](reproduction.md) for the official two-point comparison and separate portable experiments.
The official row keeps its original configuration, 100 steps, seed 42, sample order and reference data.
Three interleaved repeats run per side with discarded warm-ups. Throughput measures steps 6–100; peak
allocated memory covers the run. Finite losses and matching batch digests are required.

The unchanged judging code checks each step-1 loss against a baseline-repeat band with a 1% relative floor.
Mean loss over steps 2–100 uses the larger of 0.5% of the baseline mean's magnitude and a calibrated
standard-error allowance. These are numerical trajectory checks; they do not establish bitwise identity
across attention kernels. Within-noise throughput differences count as 1.0. Exact rules are in
`scripts/benchmarks/reference/judging.py`.

The previous official Qwen3-4B H200 result remains in the manifest and
[measured report](artifacts/offline-refine3/REPORT.md). The participant stopped the fresh sweep after 12
completed paired comparison points, all passing the unchanged checks. [The full report](artifacts/portable-bench/REPORT.md)
retains every completed point, the batch-64 preflight refusal and the interrupted Qwen3-8B batch-8 point.
No cross-model or cross-GPU average replaces the official row. The launcher has ten passing focused CPU
checks; conventions have 766 passes, four skips and two inherited failures reproduced on its starting version.

RTX PRO 6000 testing is deferred. Its profile uses SDPA with retention and disables the Hopper step and
varlen unpadding. Separate SDPA-only runs are reserved for later RTX work; the full H200 profile preserves
the verified internal B=1 dispatch described above.

## Materials

- Original Halo baseline: `d18283633f241412d888c2d9a3c3858698be38bd`. Existing packed-row/segment helpers,
  BF16 optimizer, stochastic rounding and step guard are reused; the reference kit is unchanged.
- PyTorch supplies non-reentrant checkpointing, SDPA and foreach norm reduction. Transformers supplies
  Qwen3 and tensor-valued logits selection; TRL supplies selective log-softmax. FlashAttention supplies FA3/FA2
  varlen kernels. Halo 1.3.0 images pin the dependencies, including Transformers 5.24.1; reproduce commands
  install nothing.
- The official model is `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
  Additional public Qwen3 models, exact revisions and checked parameter counts are in the
  [portable registry](../scripts/benchmarks/portable/models.json).
- Data is `openbmb/UltraFeedback`, file `ultrachat.jsonl`, revision
  `40b436560ca83a8dba36114c22ab3c66e43f6d5e`. The reference generator selects 2,048 groups of four distinct
  scored completions. Canonical SHA-256 is `41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5`.
  Each model tokenizes the same pinned text with its own pinned tokenizer on both sides.

## Platforms used

Hugging Face CPU Jobs ran focused tests and convention checks in the pinned Halo image. Single-H200 Jobs
ran native CUDA checks, paired original-Halo comparisons and the stopped exploratory sweep after private
code publication. Failed setup attempts are retained in the artifacts. RTX PRO 6000 has not been benchmarked
in this sweep. No competition partner track is claimed. The [public writeup](https://huggingface.co/spaces/Pawitt/halo) is available. The final public submission branch is `work-submission` in `morphym/halo`; the participant authorized final review and confirmed the GitHub App installation.
