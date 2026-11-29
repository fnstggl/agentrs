#!/bin/bash
# LA chain20: chain19 ends with the guard pair (operator directive 2026-11-29d: no workshop seeds 3-5). Waits for the
# orphan Cr2sc arm, runs the pair check, stops.
LA=/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/LA
R=$LA/runs10; LOG=$R/chain15.log
cd /workspace/camlive
export PYTHONPATH=$LA/snap11/cam_live/src PYTHONHASHSEED=0
log() { echo "$(date -u +%H:%M:%S) $*" >> $LOG; }
while pgrep -f "eval.workshop run --arm Cr2sc --seed 0" >/dev/null; do sleep 30; done
log "end (orphan of chain19) --arm Cr2sc --seed 0 (snapshot 11)"
.venv/bin/python -c "import json,sys; from cam_live.eval.competence import pair_check; print(json.dumps(pair_check(sys.argv[1:], inputs_only=True), default=str)[:3000])" $R/Cr2sl_s0.json $R/Cr2sc_s0.json > $R/pair_check_eu_s0.json 2>&1
log "EU slow-guard pair done; chain ends (directive 2026-11-29d: B/Cr2 s3-5 and C0i not run)"
