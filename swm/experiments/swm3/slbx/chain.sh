#!/bin/bash
# Run a list of `run.py test` invocations one after another: chain.sh <logname> "<scenario> <window> <arm> <rep> <memory>" ...
PY=/home/user/swm_ext/venv/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log=/home/user/swm_ext/slbx_runs/logs/$1.log; shift
for spec in "$@"; do
  set -- $spec
  $PY "$HERE/run.py" test --scenario "$1" --window "$2" --arm "$3" --rep "$4" --memory "$5" --workers 6 >> "$log" 2>&1
done
echo DONE >> "$log"
