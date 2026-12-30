#!/usr/bin/env bash
# From evidence/ run with bash revise/rerun_streams.sh <new-directory>
set -euo pipefail
D=$1
mkdir "$D"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m revise.tagstudy --pilot > "$D/pilot.jsonl"
python -m revise.tagstudy > "$D/development.jsonl"
python -m revise.weave "$D/development.jsonl" > "$D/cross.jsonl"
python -m revise.weave > "$D/v2.jsonl"
python -m revise.ablate > "$D/ablate.jsonl"
python -m revise.tagtransfer "$D/development.jsonl" learned live > "$D/reuse1.jsonl"
python -m revise.tagtransfer "$D/v2.jsonl" contrast weave > "$D/reuse2.jsonl"
python - "$D" <<'PY'
import sys,json
from pathlib import Path
from revise import tagreport,read_tags
D=Path(sys.argv[1])
def clean(row):
    return {k:v for k,v in row.items() if k not in ('cpu','composition_cpu')}
for path in sorted(D.glob("*.jsonl")):
    with path.open() as f:
        for j,(a,b) in enumerate(zip(map(json.loads,f),tagreport.read(path.stem),strict=True)):
            if clean(a)!=clean(b):
                raise ValueError((path,j,[k for k in clean(a) if a[k]!=b[k]]))
    print(path.name,"equal except CPU times")
PY
python -m revise.witness > "$D/witness.jsonl"
python -m revise.trace > "$D/trace.jsonl"
cmp "$D/trace.jsonl" revise/streams/trace.jsonl
cmp "$D/witness.jsonl" revise/streams/witness.jsonl
python -m revise.read_tags
python -m revise.tagreport
