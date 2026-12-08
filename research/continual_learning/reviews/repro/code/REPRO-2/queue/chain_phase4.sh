#!/bin/bash
while kill -0 1632200 2>/dev/null; do sleep 20; done
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase3.txt 1   # retry pass for failed phase-3 jobs (done ones skipped)
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase4.txt 1
