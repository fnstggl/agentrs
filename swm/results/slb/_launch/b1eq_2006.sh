#!/bin/bash
# Pre-registered equal-budget banking_l1 rerun (LEDGER 20:06): 2 + 2 runs, 32,000-token learner budget for both.
cd /home/user/agentrs
PY=/home/user/swm_ext/venvs/servelearn/bin/python
for s in 0 1; do
  for m in swm notes_consolidated; do
    tag=$([ $m = swm ] && echo swm || echo notesc)
    cap=$([ $m = swm ] && echo 0.80 || echo 1.05)
    rid=slb_b1eq_${tag}_s${s}
    mkdir -p swm/results/slb/$rid
    PYTHONPATH=swm/src nohup $PY swm/experiments/run_slb.py --scenario banking_l1 --method $m --run-id $rid \
      --seed $s --learn-max-tokens 32000 --learn-retries 0 --cap $cap --provider-margin 0.4 --workers 6 \
      > swm/results/slb/$rid/stdout.log 2>&1 &
  done
done
wait
