#!/bin/bash
# Amendment 1 §2: resume the main NEO learning builds at 10:00:40 UTC if they were stopped at 05:55.
cd /home/user/agentrs/swm
target=$(date -u -d "today 10:00:40" +%s); now=$(date -u +%s)
[ $now -lt $target ] && sleep $((target-now))
SN=/home/user/swm_ext/p2_snapshots/neo_a1/r2_806963498841; SHA=c4f916b3e9d063c7bfe3a8aff8dfdc6f2f0249f597a6053f7c1527d34df8cf28
L=experiments/p2/neo_ab/launch_neo_ab.sh; export NEO_OUT=/home/user/agentrs/swm/results/p2_dev/neo_ab NEO_TOTAL_CAP=25.00
P="--date 20261210 --baseline-root /home/user/agentrs/swm/results/p2_dev/neo_ab/baseline_cache"
for b in swm_pro_1x:10.80 swm_flash_1x:2.50; do
  name=${b%%:*}; cap=${b##*:}
  if python3 -c "import json,sys; s=json.load(open('$NEO_OUT/builds/$name/snapshot.json')); sys.exit(0 if s.get('complete') else 1)" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) neo_resume_1000: $name already complete" >> $NEO_OUT/logs/launch.log
  else
    echo "$(date -u +%FT%TZ) neo_resume_1000: resuming $name" >> $NEO_OUT/logs/launch.log
    bash $L $SN $SHA learn $cap --build $name $P &
  fi
done
wait
