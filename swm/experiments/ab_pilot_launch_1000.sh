#!/bin/bash
cd /home/user/agentrs
until [ "$(date -u +%H%M)" -ge "1000" ]; do sleep 30; done
PYTHONPATH=swm/src exec /home/user/swm_ext/venvs/automationbench/bin/python swm/experiments/run_ab.py --run-id ab_pilot_swm_s0 --condition swm --n-learn 12 --n-test 12 --checkpoints 0,12 --cap 0.9 --workers 4
