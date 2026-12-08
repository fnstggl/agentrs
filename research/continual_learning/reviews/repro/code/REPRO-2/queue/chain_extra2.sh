#!/bin/bash
while pgrep -f "^bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/restructure.sh" >/dev/null; do sleep 10; done
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_extra2.txt 2
