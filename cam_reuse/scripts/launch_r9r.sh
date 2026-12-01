#!/bin/bash
# R9r: retention of R9's mech-trained adapters on servicelab + workshop, and replication of R9's mech stage with
# training seeds 2 and 3. Pre-registered in designs/R8_R9_strategic_rl.md (R9r). Every GPU step goes through the pool.
X=/workspace/cam-reuse/experiments/strategic_rl/r9
PY=/workspace/cam-reuse/venvs/cam-reuse/bin/python
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src HF_HOME=/workspace/cam-reuse/hf_home HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/workspace/cam-reuse/cam_live_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
finished() { [ -f "$1/state.json" ] && $PY -c "import json,sys; sys.exit(0 if 'finished' in json.load(open('$1/state.json')) else 1)"; }
train() {  # out families iters seed [init]
  local out=$1 fams=$2 iters=$3 seed=$4 init=$5
  until finished $out; do
    $PY scripts/gpu_pool.py $out.log -- $PY scripts/grpo_families.py --out $out --families $fams --iters $iters \
      --tasks 6 --group 8 --eval-every 5 --seed $seed ${init:+--init-adapter $init} || sleep 60
  done
}
ev() {  # out families reps arms...
  local out=$1 fams=$2 reps=$3; shift 3
  until grep -qs finished $out/run.json; do
    $PY scripts/gpu_pool.py $out.log -- $PY scripts/eval_families.py --out $out --families $fams --seeds 30000-30023 \
      --reps $reps --arms "$@" || sleep 60
  done
}
# 1. retention (seed-1 adapters) on servicelab + workshop test instances
ev $X/eval_retention servicelab,workshop 2 exp10=$X/mech_exp/adapter_it10 fresh10=$X/mech_fresh/adapter_it10
$PY scripts/families_report.py --episodes $X/eval_sw/episodes.jsonl $X/eval_retention/episodes.jsonl --ref sw25 \
  --md $X/report_retention.md --title "R9r - retention on servicelab + workshop after mech learning (ref: sw25)"
# 2. replication of the mech stage
for s in 2 3; do
  train $X/mech_fresh_s$s mech 10 $s
  train $X/mech_exp_s$s mech 10 $s $X/sw/adapter_it25
  ev $X/eval_mech_s$s mech 4 exp5_s$s=$X/mech_exp_s$s/adapter_it5 fresh5_s$s=$X/mech_fresh_s$s/adapter_it5 \
    exp10_s$s=$X/mech_exp_s$s/adapter_it10 fresh10_s$s=$X/mech_fresh_s$s/adapter_it10
done
$PY scripts/compounding_report.py --episodes $X/eval_mech_a/episodes.jsonl $X/eval_mech_b/episodes.jsonl \
  $X/eval_mech_s2/episodes.jsonl $X/eval_mech_s3/episodes.jsonl --suffixes ",_s2,_s3" \
  --runs exp=$X/mech_exp fresh=$X/mech_fresh exp_s2=$X/mech_exp_s2 fresh_s2=$X/mech_fresh_s2 \
  exp_s3=$X/mech_exp_s3 fresh_s3=$X/mech_fresh_s3 --md $X/report_compounding_3seeds.md
$PY scripts/behaviour_report.py --stores $X/eval_mech_a/experience.sqlite $X/eval_mech_b/experience.sqlite \
  $X/eval_mech_s2/experience.sqlite $X/eval_mech_s3/experience.sqlite $X/eval_sw/experience.sqlite \
  $X/eval_retention/experience.sqlite --md $X/report_behaviour_all.md --title "R9 + R9r - behaviour on test episodes"
echo "R9r DONE $(date)" >> $X/done_r9r.txt
