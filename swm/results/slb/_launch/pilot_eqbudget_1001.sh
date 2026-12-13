#!/bin/bash
# Equal-budget learner pilot (LEDGER 09:10): banking_l2 W0 only, swm vs notes_consolidated, 32000 tokens each.
cd /home/user/agentrs
until [ "$(date -u +%H%M)" -ge 1001 ]; do sleep 20; done
PY=/home/user/swm_ext/venvs/servelearn/bin/python
for m in swm notes_consolidated; do
  rid=slb_pilot_b2w0_eq32k_${m}
  mkdir -p swm/results/slb/$rid
  PYTHONPATH=swm/src nohup $PY swm/experiments/run_slb.py --scenario banking_l2 --method $m --run-id $rid \
    --windows 0 --test-per-window 20 --learn-max-tokens 32000 --cap 0.45 --workers 6 \
    > swm/results/slb/$rid/stdout.log 2>&1 &
done
wait
