#!/bin/bash
while kill -0 1652719 2>/dev/null; do sleep 10; done
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase3.txt 1
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase3.txt 1   # retry pass (done jobs skipped)
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_phase4.txt 1
