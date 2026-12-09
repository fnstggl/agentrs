#!/bin/bash
# wait until every cell of the given R6 manifests is terminal (done / failed); polls every 60 s (light, CPU ${LIGHT_CPU:-103})
cd "$(dirname "$0")/../.."
while true; do
  left=$(PYTHONPATH=src taskset -c ${LIGHT_CPU:-103} /workspace/venvs/clr/bin/python experiments/R6-PLAN/drive6.py status "$@" 2>/dev/null | \
         python3 -c "import sys,json; d=json.load(sys.stdin); print(sum(v for c in d.values() for k,v in c.items() if k not in ('done','failed')))")
  [ "$left" = "0" ] && break
  sleep 60
done
date -u +%H:%M:%S
