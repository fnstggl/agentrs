#!/usr/bin/env bash
# Runs INSIDE the Colima VM (started by run.sh; not meant to be called by hand).
#
#   _inner.sh <env-file | -> <command...>
#
# 1. reads the forwarded environment (NAME=<base64 value> lines) from a 0600 file on the VM's tmpfs and deletes it;
# 2. re-executes itself inside a transient systemd user scope with Delegate=yes (a cgroup v2 subtree this user
#    owns), moves itself into the leaf <scope>/swm2-main and hands "+memory +pids" to the scope's children:
#    the layout swm2.sandbox.nsbox looks for (nsbox._v2_base, case 2), in which every sandbox gets a sibling
#    cgroup <scope>/swm2-sbx-<pid> with memory.max / pids.max, without a systemd round trip per skill run;
# 3. execs the command in the worktree with PYTHONPATH / SWM_AB_ROOT set and the VM venv first on PATH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"                      # .../swm (the worktree; the same path as on macOS)

if [ "${1:-}" = "--in-scope" ]; then
    shift
    cg="/sys/fs/cgroup$(cut -d: -f3- /proc/self/cgroup)"
    if [ -w "$cg/cgroup.procs" ] && [ -w "$cg/cgroup.subtree_control" ]; then
        mkdir -p "$cg/swm2-main"
        echo $$ > "$cg/swm2-main/cgroup.procs"
        echo "+memory +pids" > "$cg/cgroup.subtree_control"
    else
        # not fatal here: the sandbox itself then asks systemd for a scope per run, or reports itself unavailable
        echo "scripts/vm: warning: $cg is not delegated to $(id -un); per-run scopes will be used" >&2
    fi
    cd "${SWM_VM_CWD:-$ROOT}"
    exec "$@"
fi

envfile="${1:?usage: _inner.sh <env-file|-> <command...>}"
shift
[ $# -gt 0 ] || { echo "scripts/vm: no command given" >&2; exit 2; }

if [ "$envfile" != "-" ]; then
    case "$envfile" in
        /run/user/*|/dev/shm/*) ;;
        *) echo "scripts/vm: refusing an env file outside the VM's tmpfs: $envfile" >&2; exit 2 ;;
    esac
    staged="$(cat -- "$envfile")"                      # read once, delete before anything can fail
    rm -f -- "$envfile"
    rmdir -- "$(dirname "$envfile")" 2>/dev/null || true
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        name="${line%%=*}"; b64="${line#*=}"           # (not IFS='=': that would eat the base64 padding)
        case "$name" in *[!A-Za-z0-9_]*) echo "scripts/vm: bad variable name in env file" >&2; exit 2 ;; esac
        value="$(base64 -d <<<"$b64")"                 # here-string: the value is never an argument of a process
        export "$name=$value"
    done <<<"$staged"
    unset value b64 name line staged
fi

VENV="${SWM_VM_VENV:-$HOME/swm/venv}"
[ -x "$VENV/bin/python" ] || { echo "scripts/vm: no venv at $VENV (run scripts/vm/bootstrap.sh)" >&2; exit 2; }
if [ -z "${SWM_AB_ROOT:-}" ]; then
    for cand in "$ROOT/ext/AutomationBench" "$ROOT/../../agentrs/swm/ext/AutomationBench"; do
        if [ -d "$cand" ]; then SWM_AB_ROOT="$(cd "$cand" && pwd)"; break; fi
    done
fi
export SWM_AB_ROOT="${SWM_AB_ROOT:-}"
export PYTHONPATH="$ROOT/src"
export PATH="$VENV/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export PYTHONDONTWRITEBYTECODE=1                        # no __pycache__ churn on the shared (virtiofs) worktree

if command -v systemd-run >/dev/null && systemctl --user is-system-running >/dev/null 2>&1; then
    exec systemd-run --user --scope --quiet --collect -p Delegate=yes -- "$HERE/_inner.sh" --in-scope "$@"
fi
echo "scripts/vm: warning: no systemd user manager; running without a delegated cgroup scope" >&2
cd "${SWM_VM_CWD:-$ROOT}"
exec "$@"
