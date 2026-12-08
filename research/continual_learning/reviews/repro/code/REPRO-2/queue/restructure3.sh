#!/bin/bash
# REPRO-2 rebalance, PID-based (replaces restructure2.sh): B1 starts when B's orphan job (wrapper 1805510) ends,
# B2 starts when runner A (1694327) ends; then retry passes.  At most 2 job processes at any time.
( while kill -0 1805510 2>/dev/null; do sleep 3; done; bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_B1.txt 1 ) &
( while kill -0 1694327 2>/dev/null; do sleep 3; done; bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_B2.txt 1 ) &
wait
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_restA.txt 1
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_B1.txt 1
bash /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/run_queue.sh /workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2/queue/jobs_B2.txt 1
echo ALL_DONE3
