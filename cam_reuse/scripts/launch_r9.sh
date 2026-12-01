#!/bin/bash
# R9: transfer of RL-acquired strategy to an unfamiliar family (mech) and learning speed there (compounding test).
# Pre-registered in designs/R8_R9_strategic_rl.md. Every GPU step goes through the pool (normal priority).
X=/workspace/cam-reuse/experiments/strategic_rl/r9
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $X
finished() { [ -f "$1/state.json" ] && $PY -c "import json,sys; sys.exit(0 if 'finished' in json.load(open('$1/state.json')) else 1)"; }
train() {  # out families iters seed [init]
  local out=$1 fams=$2 iters=$3 seed=$4 init=$5
  until finished $out; do
    $PY scripts/gpu_pool.py $out.log -- $PY scripts/grpo_families.py --out $out --families $fams --iters $iters \
      --tasks 6 --group 8 --eval-every 5 --seed $seed ${init:+--init-adapter $init} || sleep 60
  done
}
# 1. experience on servicelab + workshop only (same budget and settings as R8)
train $X/sw servicelab,workshop 25 0
# 2. learn mech from (b) a fresh adapter and (a) the experienced adapter: identical tasks (seed 1), budget, settings
train $X/mech_fresh mech 10 1
train $X/mech_exp mech 10 1 $X/sw/adapter_it25
# 3. test instances (seeds 30000-30023): vLLM serves at most 4 adapters side by side, so two runs on the same seeds
ev() {  # out families reps arms...
  local out=$1 fams=$2 reps=$3; shift 3
  grep -qs finished $out/run.json || $PY scripts/gpu_pool.py $out.log -- $PY scripts/eval_families.py --out $out \
    --families $fams --seeds 30000-30023 --reps $reps --arms "$@"
}
ev $X/eval_mech_a mech 4 frozen sw25=$X/sw/adapter_it25 exp10=$X/mech_exp/adapter_it10 fresh10=$X/mech_fresh/adapter_it10
ev $X/eval_mech_b mech 4 exp5=$X/mech_exp/adapter_it5 fresh5=$X/mech_fresh/adapter_it5
ev $X/eval_sw servicelab,workshop 2 frozen sw25=$X/sw/adapter_it25
$PY scripts/families_report.py --episodes $X/eval_mech_a/episodes.jsonl $X/eval_mech_b/episodes.jsonl --ref frozen \
  --md $X/report_mech.md --title "R9 - mech test instances (unfamiliar family)"
$PY scripts/families_report.py --episodes $X/eval_sw/episodes.jsonl --ref frozen --md $X/report_sw.md \
  --title "R9 - servicelab + workshop test instances"
$PY scripts/compounding_report.py --episodes $X/eval_mech_a/episodes.jsonl $X/eval_mech_b/episodes.jsonl \
  --runs exp=$X/mech_exp fresh=$X/mech_fresh --md $X/report_compounding.md
echo "R9 DONE $(date)" >> $X/done.txt
