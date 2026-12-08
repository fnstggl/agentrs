#!/bin/bash
# REPRO-2: after phase 2 ends, replace the single phase-3 runner by two runners on disjoint halves of all remaining jobs.
C=/workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2
while pgrep -f "^bash $C/queue/run_queue.sh $C/queue/jobs_phase2.txt" >/dev/null || pgrep -f "^bash $C/queue/chain_phase2b.sh" >/dev/null; do sleep 5; done
pkill -f "^bash $C/queue/chain_phase3b.sh"
for p in $(pgrep -f "^bash $C/queue/run_queue.sh $C/queue/jobs_phase3.txt"); do pkill -P $p -f "^xargs"; kill $p; done
# wait for the orphaned in-flight phase-3 job (its wrapper still records .done/.log)
while pgrep -f "^bash -c start=" >/dev/null; do sleep 3; done
cat $C/queue/jobs_phase3.txt $C/queue/jobs_phase4.txt $C/queue/jobs_extra.txt > $C/queue/jobs_rest.all
cat $C/queue/jobs_phase3.txt.done $C/queue/jobs_phase4.txt.done $C/queue/jobs_extra.txt.done 2>/dev/null > $C/queue/jobs_rest.donecat
grep -vxF -f $C/queue/jobs_rest.donecat $C/queue/jobs_rest.all > $C/queue/jobs_rest.todo
awk 'NR%2==1' $C/queue/jobs_rest.todo > $C/queue/jobs_restA.txt
awk 'NR%2==0' $C/queue/jobs_rest.todo > $C/queue/jobs_restB.txt
echo "remaining: $(wc -l < $C/queue/jobs_rest.todo)"
bash $C/queue/run_queue.sh $C/queue/jobs_restA.txt 1 &
bash $C/queue/run_queue.sh $C/queue/jobs_restB.txt 1 &
wait
bash $C/queue/run_queue.sh $C/queue/jobs_restA.txt 1   # retry pass
bash $C/queue/run_queue.sh $C/queue/jobs_restB.txt 1
echo ALL_DONE
