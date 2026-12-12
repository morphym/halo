#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export HF_HOME=/tmp/unpadding-cache/hf HF_DATASETS_CACHE=/tmp/unpadding-cache/datasets TMPDIR=/tmp/unpadding-cache/tmp
export HALO_OFFLINE_UNPADDING=auto
export HALO_DATA_ROOT=/tmp/unpadding-data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HALO_OFFLINE_RETENTION=on
unset TRITON_INTERPRET MKL_NUM_THREADS
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" /tmp/unpadding-output /tmp/unpadding-results /tmp/unpadding-diagnostics
finish() {
  status=$?
  trap - EXIT
  python /tmp/unpadding_training_pack.py "$status"
  artifact_status=$?
  if [[ "$status" == 0 && "$artifact_status" != 0 ]]; then status=$artifact_status; fi
  exit "$status"
}
trap 'exit 124' TERM
trap finish EXIT
git -c advice.detachedHead=false clone -q --branch work-offline-unpadding /tmp/unpadding-candidate.bundle /tmp/unpadding-candidate
cd /tmp/unpadding-candidate
export PYTHONPATH="$PWD"
[[ $(git rev-parse HEAD) == "$(cat /tmp/unpadding-expected-commit.txt)" ]]
git rev-parse HEAD > /tmp/unpadding-output/measured-commit.txt
nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv | tee /tmp/unpadding-output/hardware.txt
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1 and 'H200' in torch.cuda.get_device_name()
free, total = torch.cuda.mem_get_info()
assert free > 100 * 2**30
print('H200 free/total GiB', free / 2**30, total / 2**30, flush=True)
PY
OMP_NUM_THREADS=1 timeout --kill-after=15s 300s torchrun --standalone --nproc_per_node=1 tests/gpu/trainers/grpo/test_offline_grpo_unpadding.py 2>&1 | tee /tmp/unpadding-output/native-parity.log
row=qwen3-4b-offline-grpo-1gpu
for comparison in cumulative incremental; do
  if [[ "$comparison" == incremental ]]; then
    base=f5b2d67a1eef80f51ec66516a33a22f5a3d7ee8b
  else
    base=d18283633f241412d888c2d9a3c3858698be38bd
  fi
  python scripts/benchmarks/reference/compare.py run "$row" --base "$base" --repeats 3 \
    --root /tmp/unpadding-data --out "/tmp/unpadding-results/$comparison" --timeout 300 \
    2>&1 | tee "/tmp/unpadding-output/$comparison-comparison.log"
  python scripts/benchmarks/reference/compare.py report "/tmp/unpadding-results/$comparison" \
    2>&1 | tee "/tmp/unpadding-output/$comparison-report.txt"
done
for side in original retention head; do
  if [[ "$side" == original ]]; then
    cd /tmp/unpadding-data/trees/d18283633f241412d888c2d9a3c3858698be38bd
  elif [[ "$side" == retention ]]; then
    cd /tmp/unpadding-data/trees/f5b2d67a1eef80f51ec66516a33a22f5a3d7ee8b
  else
    cd /tmp/unpadding-candidate
  fi
  export PYTHONPATH="$PWD"
  for batch in 1 8; do
    timeout --kill-after=15s 300s python /tmp/unpadding_diagnostics.py \
      --root /tmp/unpadding-data --out "/tmp/unpadding-diagnostics/$side-b$batch" --batch "$batch" \
      > "/tmp/unpadding-output/$side-b$batch-diagnostic.log" 2>&1
  done
done
