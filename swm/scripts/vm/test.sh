#!/usr/bin/env bash
# Run the sandbox and skills test suites inside the Colima VM (nsbox backend). From macOS:
#
#   scripts/vm/test.sh                 # self-test, src/swm2/sandbox/tests, tests/swm2/skills
#   scripts/vm/test.sh --sandbox       # self-test and src/swm2/sandbox/tests only (about 30 s)
#   scripts/vm/test.sh --privileged    # src/swm2/sandbox/tests as root in the VM (the engine's privileged mode:
#                                      # idmapped mounts, per-sandbox uid; 9 tests that skip for a normal user)
#   scripts/vm/test.sh --all           # the above (unprivileged) plus src/swm2/wm/tests and tests/swm2/core
#   scripts/vm/test.sh -- <pytest args>   # anything else: passed to pytest inside the VM
#
# Every run prints which skill backend is auto-selected (it must be nsbox) before the tests start.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTEST="python -m pytest -q -p no:cacheprovider -rs"
BACKEND='python -c "
from swm2.skills.sandbox_exec import select_backend, backend_status
from swm2.sandbox import runner
print(\"skill backend:\", select_backend(), \"| nsbox usable:\", backend_status(\"nsbox\"), \"| cgroup:\", runner.probe()[\"cgroup\"])
assert select_backend() == \"nsbox\", \"nsbox was not auto-selected\""'

mode="${1:-}"
case "$mode" in
    --sandbox)
        paths="src/swm2/sandbox/tests" ;;
    --all)
        paths="src/swm2/sandbox/tests tests/swm2/skills src/swm2/wm/tests tests/swm2/core" ;;
    --privileged)
        # root in the VM only; nothing is written into the shared worktree (no bytecode, no pytest cache); the
        # tests write only below pytest's own temporary directory on the VM disk
        exec env SWM_VM_FORWARD="" "$HERE/run.sh" sh -c "sudo env PYTHONPATH=\"\$PYTHONPATH\" PYTHONDONTWRITEBYTECODE=1 \
SWM_AB_ROOT=\"\$SWM_AB_ROOT\" \"\$(command -v python)\" -m pytest -q -p no:cacheprovider -rs src/swm2/sandbox/tests && \
sudo env PYTHONPATH=\"\$PYTHONPATH\" PYTHONDONTWRITEBYTECODE=1 \"\$(command -v python)\" -m swm2.sandbox.selftest" ;;
    --)
        shift
        args=""
        for a in "$@"; do args+=" $(printf '%q' "$a")"; done
        exec env SWM_VM_FORWARD="" "$HERE/run.sh" sh -c "$BACKEND && $PYTEST$args" ;;
    ""|--skills)
        paths="src/swm2/sandbox/tests tests/swm2/skills" ;;
    *)
        echo "usage: scripts/vm/test.sh [--sandbox | --privileged | --all | -- <pytest args>]" >&2; exit 2 ;;
esac
exec env SWM_VM_FORWARD="" "$HERE/run.sh" sh -c "python -m swm2.sandbox.selftest && $BACKEND && $PYTEST $paths"
