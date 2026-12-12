#!/usr/bin/env bash
# Run a command inside the Colima VM, in this worktree, inside a delegated cgroup scope (so that learned Python
# skills run under the nsbox sandbox with their memory / pids limits enforced).
#
#   scripts/vm/run.sh [-e NAME]... [--selftest] [--] <command...>
#
#   -e NAME      forward the macOS environment variable NAME into the VM (repeatable). Nothing else of the macOS
#                environment crosses. Default list: $SWM_VM_FORWARD (space separated; default "DEEPSEEK_API_KEY"),
#                each forwarded only if it is set. Values travel on ssh's stdin into a 0600 file on the VM's tmpfs
#                (/run/user/<uid>), which is read and deleted before the command starts: never on a command line
#                (`ps`), never in the mounted Projects directory.
#   --selftest   run `python -m swm2.sandbox.selftest` first and refuse to start the command unless it passes.
#
# Inside the VM the command sees: cwd = the worktree's swm/ directory (override: SWM_VM_CWD), PYTHONPATH=<swm>/src,
# SWM_AB_ROOT, the VM venv's python first on PATH.  Examples:
#
#   scripts/vm/run.sh python -m swm2.sandbox.selftest
#   scripts/vm/run.sh --selftest -e DEEPSEEK_API_KEY python -m <your experiment entry point> ...
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# macOS ships bash 3.2: no empty-array expansion under `set -u`, so the profile is handled in a function
colima_() { if [ -n "${COLIMA_PROFILE:-}" ]; then colima --profile "$COLIMA_PROFILE" "$@"; else colima "$@"; fi; }

# sq <string>: the string as ONE single-quoted shell word. Not `printf %q`: macOS bash 3.2 leaves a leading `~`
# unquoted (the VM's bash then tilde-expands the argument; audit round 2, SBX2-6). Inside single quotes nothing
# is special; a single quote itself is written '\''.
sq() { local s=$1 a="'" b="'\\''"; printf "'%s'" "${s//$a/$b}"; }

forward=()
for name in ${SWM_VM_FORWARD-DEEPSEEK_API_KEY}; do forward+=("$name"); done
selftest=0
while [ $# -gt 0 ]; do
    case "$1" in
        -e) forward+=("${2:?-e needs a variable name}"); shift 2 ;;
        --selftest) selftest=1; shift ;;
        --) shift; break ;;
        -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) break ;;
    esac
done
[ $# -gt 0 ] || { echo "usage: scripts/vm/run.sh [-e NAME]... [--selftest] [--] <command...>" >&2; exit 2; }

command -v colima >/dev/null || { echo "scripts/vm: colima is not installed" >&2; exit 2; }
colima_ status >/dev/null 2>&1 || {
    echo "scripts/vm: the Colima VM is not running (scripts/vm/bootstrap.sh starts and checks it)" >&2; exit 2; }

# vm_sh [-t] <shell string>: run the string with a login bash inside the VM; stdin/stdout/stderr and the exit
# status pass through. Uses the ssh config Colima writes (plain ssh: no agent forwarding, no environment
# forwarding, and the real exit status); `colima ssh` when that file is missing (it maps every failure to 1).
SSH_CONFIG="${COLIMA_HOME:-$HOME/.colima}/ssh_config"
SSH_HOST="colima${COLIMA_PROFILE:+-$COLIMA_PROFILE}"
[ "${COLIMA_PROFILE:-default}" = "default" ] && SSH_HOST="colima"
vm_sh() {
    local tty=()
    if [ "$1" = "-t" ]; then shift; [ -t 0 ] && [ -t 1 ] && tty=(-t); fi
    if [ -r "$SSH_CONFIG" ] && grep -q "^Host $SSH_HOST\$" "$SSH_CONFIG"; then
        ssh -F "$SSH_CONFIG" -o ForwardAgent=no -o ForwardX11=no -o LogLevel=ERROR ${tty[@]+"${tty[@]}"} \
            "$SSH_HOST" "bash -lc $(sq "$1")"
    else
        colima_ ssh -- bash -lc "$1"
    fi
}

# ---- the forwarded environment: NAME=<base64> lines, written by shell builtins only, sent on stdin
envfile="-"
payload=""
for name in "${forward[@]+"${forward[@]}"}"; do
    case "$name" in ""|*[!A-Za-z0-9_]*) echo "scripts/vm: bad variable name: $name" >&2; exit 2 ;; esac
    if [ -n "${!name+x}" ]; then
        b64="$(printf '%s' "${!name}" | base64 | tr -d '\n')"     # printf is a builtin: the value is not in `ps`
        payload+="${name}=${b64}"$'\n'
    fi
done
if [ -n "$payload" ]; then
    envfile="$(printf '%s' "$payload" | vm_sh \
        'set -e; umask 077; d=$(mktemp -d "/run/user/$(id -u)/swm-env.XXXXXXXX"); cat > "$d/env"; printf %s "$d/env"')"
    case "$envfile" in /run/user/*/swm-env.*/env) ;; *) echo "scripts/vm: could not stage the environment" >&2; exit 2 ;; esac
fi
unset payload b64

quoted=""
for arg in "$@"; do quoted+=" $(sq "$arg")"; done
inner="$(sq "$HERE/_inner.sh") $(sq "$envfile")"
cwd=""
[ -n "${SWM_VM_CWD:-}" ] && cwd="SWM_VM_CWD=$(sq "$SWM_VM_CWD") "

if [ "$selftest" = 1 ]; then
    if ! vm_sh "$(sq "$HERE/_inner.sh") - python -m swm2.sandbox.selftest" </dev/null; then
        [ "$envfile" != "-" ] && vm_sh "rm -rf -- $(sq "$(dirname "$envfile")")" </dev/null
        echo "scripts/vm: the sandbox self-test failed; the command was NOT started" >&2
        exit 3
    fi
fi
vm_sh -t "${cwd}exec $inner$quoted"
