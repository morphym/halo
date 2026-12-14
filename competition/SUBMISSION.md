## Offline GRPO · morphym/halo

We introduce three minimal refinements inspired by *nature dynamics*: memory-pressure-driven activation retention, valid-token backbone/head compaction, and clipping inside Hopper multi-tensor AdamWBF16. The offline GRPO/DAPO objective is preserved. The implementation targets the tested dense Qwen3 models on one Hopper GPU: **Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B-Instruct-2507 and Qwen3-8B**.

## Performance

<table>
<tr>
<td width="48%" valign="top">
<a href="artifacts/portable-bench/speedup-vs-baseline-faceted.svg"><img src="artifacts/portable-bench/speedup-vs-baseline-faceted.png" alt="Measured speedup versus original Halo across Qwen3 models and batch sizes" height="420"></a>
</td>
<td width="52%" valign="top">
<table>
<thead><tr><th>Qwen3 model</th><th>Batch</th><th>Base /s</th><th>Ours /s</th><th>Gain</th></tr></thead>
<tbody>
<tr><td rowspan="4">0.6B</td><td>1</td><td>6.08</td><td>12.50</td><td><strong>2.057×</strong></td></tr>
<tr><td>8</td><td>35.87</td><td>85.04</td><td><strong>2.370×</strong></td></tr>
<tr><td>16</td><td>34.62</td><td>160.97</td><td><strong>4.650×</strong></td></tr>
<tr><td>32</td><td>31.80</td><td>221.97</td><td><strong>6.979×</strong></td></tr>
<tr><td rowspan="4">1.7B</td><td>1</td><td>5.79</td><td>11.42</td><td><strong>1.970×</strong></td></tr>
<tr><td>8</td><td>25.47</td><td>73.21</td><td><strong>2.874×</strong></td></tr>
<tr><td>16</td><td>23.36</td><td>95.48</td><td><strong>4.088×</strong></td></tr>
<tr><td>32</td><td>21.43</td><td>104.24</td><td><strong>4.864×</strong></td></tr>
<tr><td rowspan="3">4B-Instruct-2507</td><td>1</td><td>4.46</td><td>8.42</td><td><strong>1.888×</strong></td></tr>
<tr><td>8</td><td>11.33</td><td>39.13</td><td><strong>3.454×</strong></td></tr>
<tr><td>16</td><td>10.09</td><td>43.60</td><td><strong>4.319×</strong></td></tr>
<tr><td rowspan="1">8B</td><td>1</td><td>4.43</td><td>7.41</td><td><strong>1.672×</strong></td></tr>
</tbody></table>
</td>
</tr>
</table>

One H200; median completions/s/GPU, three repeats per side, 100 steps. All 12 completed points passed the unchanged loss/data checks. Peak measured speedup: **6.979×**. Gain labels are truncated; [view the full-size chart](artifacts/portable-bench/speedup-vs-baseline-faceted.svg) or [exact results](artifacts/portable-bench/recovered-summary.json).

Qwen3-0.6B batch 64 was refused before training; Qwen3-8B batch 8 was stopped. RTX is unmeasured. The exploratory results above accompany the manifest’s official two-point result of **2.541×**.

The reference mapping places this Qwen3 offline-GRPO step-time row in `other`; `grpo` is not a manifest category.

## Throughput and peak memory

Largest completed paired batch per model. Click a preview for the full-size SVG hosted on Hugging Face. Red: ours; blue: original Halo. Dashed memory lines show recorded run-level peaks, not sampled memory trajectories.

<table>
<tr>
<td width="50%" valign="top"><strong>Qwen3-0.6B · batch 32</strong><br><a href="https://pawitt-halo.static.hf.space/qwen3-0.6b-peak-batch.svg"><img src="https://huggingface.co/spaces/Pawitt/halo/resolve/main/qwen3-0.6b-peak-batch.png" alt="Qwen3-0.6B · batch 32: throughput over time and recorded peak allocated memory" width="440"></a></td>
<td width="50%" valign="top"><strong>Qwen3-1.7B · batch 32</strong><br><a href="https://pawitt-halo.static.hf.space/qwen3-1.7b-peak-batch.svg"><img src="https://huggingface.co/spaces/Pawitt/halo/resolve/main/qwen3-1.7b-peak-batch.png" alt="Qwen3-1.7B · batch 32: throughput over time and recorded peak allocated memory" width="440"></a></td>
</tr>
<tr>
<td width="50%" valign="top"><strong>Qwen3-4B-Instruct-2507 · batch 16</strong><br><a href="https://pawitt-halo.static.hf.space/qwen3-4b-peak-batch.svg"><img src="https://huggingface.co/spaces/Pawitt/halo/resolve/main/qwen3-4b-peak-batch.png" alt="Qwen3-4B-Instruct-2507 · batch 16: throughput over time and recorded peak allocated memory" width="440"></a></td>
<td width="50%" valign="top"><strong>Qwen3-8B · batch 1</strong><br><a href="https://pawitt-halo.static.hf.space/qwen3-8b-peak-batch.svg"><img src="https://huggingface.co/spaces/Pawitt/halo/resolve/main/qwen3-8b-peak-batch.png" alt="Qwen3-8B · batch 1: throughput over time and recorded peak allocated memory" width="440"></a></td>
</tr>
</table>

All 12 completed points: [throughput over time](https://pawitt-halo.static.hf.space/throughput-over-training-time.svg) · [throughput by step](https://pawitt-halo.static.hf.space/throughput-by-step.svg).

## Details

For the mathematics, implementation and support limits, visit **[refinement.md](refinement.md)**. To reproduce the original-Halo comparison, visit **[reproduction.md](reproduction.md)**.

Team lead: @morphym · Track: opt-hf · Workload: Offline GRPO · Manifest category: other · Branch: `work-submission`

Platforms used: Hugging Face CPU/H200 Jobs; charts generated locally on Mac. Dependencies, model/data revisions and attribution are in [Materials](refinement.md#materials).


## Acknowledgment

- Rules read and accepted by: @morphym, 2026-12-09
