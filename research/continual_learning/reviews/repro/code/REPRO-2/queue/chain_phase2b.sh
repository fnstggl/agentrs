#!/bin/bash
while kill -0 1626054 2>/dev/null; do sleep 20; done
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase2.txt 1
