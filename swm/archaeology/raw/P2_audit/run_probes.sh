#!/bin/bash
# P2 audit: run every SkillRuntime probe in its own process (local only, no LLM, no external network).
# Usage: bash swm/archaeology/raw/P2_audit/run_probes.sh  > probe_results.jsonl
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SWM_SRC="$(cd "$HERE/../../../src" && pwd)"
PY="${PY:-/home/user/swm_ext/venvs/swm/bin/python}"
export PYTHONPATH="$SWM_SRC"
export P2_SCRATCH="${P2_SCRATCH:-$(mktemp -d)}"; trap 'rmdir "$P2_SCRATCH" 2>/dev/null' EXIT
for p in direct_import file_write subprocess env_secrets format_leak network swallow_check unscoped_action; do
  timeout 30 "$PY" "$HERE/sandbox_probe.py" "$p"
done
# line budget defeated by catching its exception once: still spinning after 10 s => exit 124
timeout 10 "$PY" "$HERE/sandbox_probe.py" loop_untrace >/dev/null 2>&1; rc=$?
echo "{\"probe\": \"loop_untrace\", \"timeout_exit\": $rc, \"unbounded\": $([ $rc -eq 124 ] && echo true || echo false)}"
P2_MAX_LINES=1000 timeout 60 "$PY" "$HERE/sandbox_probe.py" loop_cbuiltin
timeout 60 "$PY" "$HERE/sandbox_probe.py" memory
P2_MEM_N=100000000 timeout 60 prlimit --as=600000000 "$PY" "$HERE/sandbox_probe.py" memory
timeout 30 "$PY" "$HERE/forge_probe.py" | tr -d '\n' | sed 's/  */ /g'; echo
