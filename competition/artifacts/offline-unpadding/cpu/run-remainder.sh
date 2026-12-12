#!/usr/bin/env bash
set -u -o pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
unset MKL_NUM_THREADS TRITON_INTERPRET HALO_OFFLINE_UNPADDING
mkdir -p /tmp/unpadding-output
finish() { status=$?; trap - EXIT; python /tmp/unpadding_pack.py "$status"; exit "$status"; }
trap finish EXIT
git clone -q --branch work-offline-unpadding /tmp/unpadding-candidate.bundle /tmp/unpadding-source || exit 1
mkdir /tmp/unpadding-baseline
git -C /tmp/unpadding-source archive f5b2d67a1eef80f51ec66516a33a22f5a3d7ee8b | tar -xf - -C /tmp/unpadding-baseline || exit 1
cd /tmp/unpadding-source || exit 1
export PYTHONPATH="$PWD"
python - <<'PY'
import torch
assert not torch.cuda.is_available()
PY
mapfile -t remaining < <(python - <<'PY'
from pathlib import Path
for p in sorted(Path('tests/cpu/conventions').glob('test_*.py')):
 if p.name > 'test_resume_replay_checks.py' and p.name != 'test_routed_first_step.py': print(p)
PY
)
timeout --kill-after=5s 360s pytest -v --tb=short tests/cpu/trainers/test_offline_unpadding.py \
 tests/cpu/trainers/test_offline_retention.py tests/cpu/grpo/test_offline_grpo_script_preload_gate.py \
 tests/cpu/grpo/test_scoring_given_row_spans.py "${remaining[@]}" \
 'tests/cpu/conventions/test_ep_grad_scoring.py::test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]' \
 --junitxml=/tmp/unpadding-output/candidate.xml 2>&1 | tee /tmp/unpadding-output/candidate.log
candidate_status=${PIPESTATUS[0]}
cd /tmp/unpadding-baseline || exit 1
export PYTHONPATH="$PWD"
timeout --kill-after=5s 180s pytest -v --tb=short \
 'tests/cpu/conventions/test_ep_grad_scoring.py::test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]' \
 tests/cpu/conventions/test_test_conventions.py::test_every_cpu_test_file_ends_in_its_pytest_main_entry \
 --junitxml=/tmp/unpadding-output/base.xml 2>&1 | tee /tmp/unpadding-output/base.log
base_status=${PIPESTATUS[0]}
python - "$candidate_status" "$base_status" <<'PY'
import json,re,sys
from pathlib import Path
import xml.etree.ElementTree as ET
root=Path('/tmp/unpadding-output')
def read(name):
 p=root/name
 if not p.exists():return {'complete':False}
 tree=ET.parse(p);cases=list(tree.iter('testcase'))
 failures={}
 for t in cases:
  failure=t.find('failure')
  if failure is None:failure=t.find('error')
  if failure is not None:
   failures[t.attrib.get('classname','')+'::'+t.attrib.get('name','')]=re.sub(r'/tmp/(unpadding-source|unpadding-baseline)','<tree>',failure.attrib.get('message',''))
 return {'complete':True,'tests':len(cases),'failed':failures,'passed':len(cases)-len(failures)-sum(t.find('skipped') is not None for t in cases)}
x={'candidate':read('candidate.xml'),'base':read('base.xml'),'exit_codes':list(map(int,sys.argv[1:])),'broad_suite':'Earlier unfiltered suite reached 79% and timed out in test_routed_first_step.py; not a full-suite pass.'}
x['new_failures']={k:v for k,v in x['candidate'].get('failed',{}).items() if x['base'].get('failed',{}).get(k)!=v}
(root/'validation-summary.json').write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(x,indent=2),flush=True)
raise SystemExit(bool(x['new_failures'] or not all(x[s]['complete'] for s in ('candidate','base'))))
PY
