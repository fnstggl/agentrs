#!/bin/bash
# REPRO-2 rebalance (22:37): runner B had ~19 jobs left while A was nearly done.  Stop B's runner (its in-flight job
# finishes as an orphan and still records itself), then split B's remaining jobs + jobs_extra2 into B1/B2.
# B1 starts when B's orphan job ends; B2 starts when runner A ends.  At most 2 job processes at any time.
C=/workspace/agentrs-wt-clr/research/continual_learning/reviews/repro/code/REPRO-2
PA=$1; PB=$2
for p in $(pgrep -P $PB -f "^xargs"); do kill $p; done; kill $PB
sleep 2
cat $C/queue/jobs_restB.txt $C/queue/jobs_extra2.txt > $C/queue/jobs_B.all
cat $C/queue/jobs_restB.txt.done $C/queue/jobs_extra2.txt.done 2>/dev/null > $C/queue/jobs_B.donecat
# exclude the in-flight orphan job as well (it is still running)
ps -eo args | grep "^bash -c start=" | sed 's/^bash -c start=$(date +%s); taskset -c 100-101 bash -c "//; s/"; rc=\$?.*$//' > $C/queue/jobs_B.inflight
grep -vxF -f $C/queue/jobs_B.donecat $C/queue/jobs_B.all | grep -vxF -f $C/queue/jobs_B.inflight > $C/queue/jobs_B.todo
awk 'NR%2==1' $C/queue/jobs_B.todo > $C/queue/jobs_B1.txt
awk 'NR%2==0' $C/queue/jobs_B.todo > $C/queue/jobs_B2.txt
echo "B remaining $(wc -l < $C/queue/jobs_B.todo); inflight: $(wc -l < $C/queue/jobs_B.inflight)"
( while [ $(ps -eo args | grep -c "^bash -c start=") -ge 2 ]; do sleep 3; done; bash $C/queue/run_queue.sh $C/queue/jobs_B1.txt 1 ) &
( while kill -0 $PA 2>/dev/null; do sleep 3; done; bash $C/queue/run_queue.sh $C/queue/jobs_B2.txt 1 ) &
wait
bash $C/queue/run_queue.sh $C/queue/jobs_B1.txt 1; bash $C/queue/run_queue.sh $C/queue/jobs_B2.txt 1
echo ALL_DONE2
