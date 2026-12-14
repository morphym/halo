## morphym/halo

We introduce three minimal refinements inspired by *nature dynamics*: memory-pressure-driven activation retention, valid-token backbone/head compaction, and clipping inside Hopper multi-tensor AdamWBF16. The offline DAPO objective is preserved. The implementation targets the tested dense Qwen3 models on one Hopper GPU: **Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B-Instruct-2507 and Qwen3-8B**.

## Performance

The table and chart below show the performance, peak is 6.96x

<tr>
<td width="56%" valign="top">
<a href="artifacts/portable-bench/speedup-vs-baseline-faceted.svg"><img src="artifacts/portable-bench/speedup-vs-baseline-faceted.png" alt="Measured speedup versus original Halo across Qwen3 models and batch sizes" width="100%"></a>
</td>

## Details

For the mathematics, implementation and support limits, visit **[refinement.md](refinement.md)**. To reproduce the original-Halo comparison, visit **[reproduction.md](reproduction.md)**.

Team lead: @morphym · Track: opt-hf · Category: other · Branch: `work-submission` 

Platforms used: Hugging Face CPU/H200 Jobs; charts generated locally on Mac. Dependencies, model/data revisions and attribution are in [Materials](refinement.md#materials).


## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
