#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export HF_HOME=/tmp/refine3-cache/hf HF_DATASETS_CACHE=/tmp/refine3-cache/datasets TMPDIR=/tmp/refine3-cache/tmp
export HALO_OFFLINE_UNPADDING=auto HALO_OFFLINE_STEP=auto
export HALO_DATA_ROOT=/tmp/refine3-data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HALO_OFFLINE_RETENTION=on
unset TRITON_INTERPRET MKL_NUM_THREADS
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" /tmp/refine3-output /tmp/refine3-results /tmp/refine3-diagnostics
finish() {
  status=$?
  trap - EXIT
  python /tmp/refine3_training_pack.py "$status"
  artifact_status=$?
  if [[ "$status" == 0 && "$artifact_status" != 0 ]]; then status=$artifact_status; fi
  exit "$status"
}
trap 'exit 124' TERM
trap finish EXIT
git -c advice.detachedHead=false clone -q --branch work-offline-refine3 /tmp/refine3-candidate.bundle /tmp/refine3-candidate
cd /tmp/refine3-candidate
export PYTHONPATH="$PWD"
[[ $(git rev-parse HEAD) == "$(cat /tmp/refine3-expected-commit.txt)" ]]
git rev-parse HEAD > /tmp/refine3-output/measured-commit.txt
nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv | tee /tmp/refine3-output/hardware.txt
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1 and 'H200' in torch.cuda.get_device_name()
free, total = torch.cuda.mem_get_info()
assert free > 100 * 2**30
print('H200 free/total GiB', free / 2**30, total / 2**30, flush=True)
PY
OMP_NUM_THREADS=1 timeout --kill-after=15s 300s torchrun --standalone --nproc_per_node=1 tests/gpu/trainers/grpo/test_offline_grpo_unpadding.py 2>&1 | tee /tmp/refine3-output/native-parity.log
OMP_NUM_THREADS=1 timeout --kill-after=15s 300s torchrun --standalone --nproc_per_node=1 tests/gpu/optimizers/test_adamw_bf16_hopper.py 2>&1 | tee /tmp/refine3-output/optimizer-parity.log
row=qwen3-4b-offline-grpo-1gpu
for comparison in cumulative incremental; do
  if [[ "$comparison" == incremental ]]; then
    base=c2ab25331849fb431984fabc00854efaed64675c
  else
    base=d18283633f241412d888c2d9a3c3858698be38bd
  fi
  python scripts/benchmarks/reference/compare.py run "$row" --base "$base" --repeats 3 \
    --root /tmp/refine3-data --out "/tmp/refine3-results/$comparison" --timeout 300 \
    2>&1 | tee "/tmp/refine3-output/$comparison-comparison.log"
  python scripts/benchmarks/reference/compare.py report "/tmp/refine3-results/$comparison" \
    2>&1 | tee "/tmp/refine3-output/$comparison-report.txt"
done
for side in previous head; do
  if [[ "$side" == previous ]]; then
    cd /tmp/refine3-data/trees/c2ab25331849fb431984fabc00854efaed64675c
  else
    cd /tmp/refine3-candidate
  fi
  export PYTHONPATH="$PWD"
  for batch in 1 8; do
    timeout --kill-after=15s 300s python /tmp/refine3_diagnostics.py \
      --root /tmp/refine3-data --out "/tmp/refine3-diagnostics/$side-b$batch" --batch "$batch" \
      > "/tmp/refine3-output/$side-b$batch-diagnostic.log" 2>&1
  done
done
