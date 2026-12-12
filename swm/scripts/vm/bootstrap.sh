#!/usr/bin/env bash
# Idempotent set-up of the Colima VM that runs swm experiments with the nsbox skill sandbox. Run from macOS:
#
#   scripts/vm/bootstrap.sh
#
# It never installs anything on macOS and never changes Colima's configuration or mounts. It
#   1. starts the VM if it is stopped (`colima start`, with the configuration already saved for the profile);
#   2. CHECKS the mount policy and refuses to continue if it is wider than expected: the only host directory
#      visible in the VM must be the Projects directory that contains this worktree (not the home directory, not
#      ~/.ssh, ~/.aws, ~/.claude, ...), and ssh agent forwarding must be off;
#   3. inside the VM (sudo): unprivileged user namespaces allowed (kernel.apparmor_restrict_unprivileged_userns=0,
#      persisted), cgroup v2 with the memory and pids controllers delegated to the user's systemd manager, linger
#      (the user manager exists without a login session), apt packages (python3, git, curl, ca-certificates);
#   4. the uv-managed Python 3.13 venv at ~/swm/venv (VM-local disk) with AutomationBench (editable) and pytest;
#   5. runs the sandbox self-test (python -m swm2.sandbox.selftest) through run.sh and prints its result.
#
# Exit status: 0 only if the self-test passed (every isolation property verified by an attempted violation).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
colima_() { if [ -n "${COLIMA_PROFILE:-}" ]; then colima --profile "$COLIMA_PROFILE" "$@"; else colima "$@"; fi; }
say() { printf 'bootstrap: %s\n' "$*"; }
die() { printf 'bootstrap: ERROR: %s\n' "$*" >&2; exit 1; }

command -v colima >/dev/null || die "colima is not installed (this script does not install anything on macOS)"

# ---- 1. the VM is running
if ! colima_ status >/dev/null 2>&1; then
    say "the VM is stopped; starting it with its saved configuration"
    colima_ start
fi
colima_ status 2>&1 | sed 's/^/bootstrap:   /'

# ---- 2. the mount policy (checked, never changed)
# the mounted directory: the ancestor of this worktree that sits directly under the macOS home directory
case "$ROOT" in
    "$HOME"/*) rel="${ROOT#"$HOME"/}"; SHARE="$HOME/${rel%%/*}" ;;
    *) die "this worktree ($ROOT) is not under \$HOME; cannot tell which directory should be mounted" ;;
esac
policy="$(colima_ ssh -- bash -lc "
    findmnt -rn -t virtiofs,9p,fuse.sshfs -o TARGET | sort | tr '\n' ' '; echo
    ls -A $(printf '%q' "$HOME") 2>/dev/null | tr '\n' ' '; echo
    test -e $(printf '%q' "$ROOT/scripts/vm/_inner.sh") && echo worktree-visible || echo worktree-missing
    echo \"agent=\${SSH_AUTH_SOCK:-none}\"
")"
mounts="$(sed -n 1p <<<"$policy" | xargs)"
home_entries="$(sed -n 2p <<<"$policy" | xargs)"
say "host directories mounted in the VM: ${mounts:-none}"
say "entries of $HOME visible in the VM: ${home_entries:-none}"
[ "$mounts" = "$SHARE" ] || die "mount policy: expected exactly '$SHARE' to be shared, found '${mounts}'. \
Fix the 'mounts:' section of the Colima profile by hand (only $SHARE, never the home directory); nothing was changed."
[ "$home_entries" = "$(basename "$SHARE")" ] || die "mount policy: more than $(basename "$SHARE") of the home directory is visible in the VM"
grep -q worktree-visible <<<"$policy" || die "the worktree is not visible in the VM at $ROOT"
grep -q '^agent=none$' <<<"$policy" || die "an ssh agent is forwarded into the VM (set forwardAgent: false in the Colima profile)"

# ---- 3. system set-up inside the VM (root)
colima_ ssh -- sudo bash -s -- "$(id -un)" <<'VMROOT'
set -euo pipefail
user="$1"
say() { printf 'bootstrap[vm]: %s\n' "$*"; }
uid="$(id -u "$user")"

# unprivileged user namespaces (Ubuntu 24.04 restricts them through AppArmor by default)
conf=/etc/sysctl.d/60-swm-userns.conf
if [ -e /proc/sys/kernel/apparmor_restrict_unprivileged_userns ]; then
    grep -qsx 'kernel.apparmor_restrict_unprivileged_userns=0' "$conf" || \
        echo 'kernel.apparmor_restrict_unprivileged_userns=0' > "$conf"
    [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns)" = 0 ] || sysctl -q -p "$conf"
    say "kernel.apparmor_restrict_unprivileged_userns=$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns) (persisted in $conf)"
fi
[ "$(cat /proc/sys/user/max_user_namespaces)" -gt 0 ] || { echo "user namespaces are disabled (user.max_user_namespaces=0)" >&2; exit 1; }

# one time source. Lima's guest agent sets the VM clock from the macOS clock every 10 s; systemd-timesyncd sets it
# from NTP. When the Mac's clock is off (it was 45.6 s slow when this was written) the two step the VM's wall clock
# back and forth by that amount every few seconds, which fires or stretches every time.time()-based deadline in
# the VM (seen as: a 1 s skill run "taking 46.6 s", spurious "broker deadline passed"). The VM follows the host.
if systemctl is-active --quiet lima-guestagent 2>/dev/null; then
    if systemctl is-active --quiet systemd-timesyncd 2>/dev/null || systemctl is-enabled --quiet systemd-timesyncd 2>/dev/null; then
        timedatectl set-ntp false
        say "systemd-timesyncd disabled (the VM clock follows the macOS clock through lima-guestagent only)"
    else
        say "clock: lima-guestagent only (systemd-timesyncd is off)"
    fi
fi
python3 - <<'PY'
import time
w0, m0, worst = time.time(), time.monotonic(), 0.0
for _ in range(24):
    time.sleep(0.5)
    worst = max(worst, abs((time.time() - w0) - (time.monotonic() - m0)))
print("bootstrap[vm]: wall clock vs monotonic clock over 12 s: max step %.3f s" % worst)
raise SystemExit("bootstrap[vm]: ERROR: the VM wall clock is being stepped (%.1f s); deadlines are unreliable" % worst
                 if worst > 1.0 else 0)
PY

# apt packages (only when something is missing)
missing=""
for pkg in python3 git curl ca-certificates; do
    dpkg -s "$pkg" >/dev/null 2>&1 || missing="$missing $pkg"
done
if [ -n "$missing" ]; then
    say "installing:$missing"
    DEBIAN_FRONTEND=noninteractive apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends $missing
else
    say "apt packages present (python3 git curl ca-certificates)"
fi

# cgroup v2, and the user's systemd manager gets the memory and pids controllers
[ "$(stat -fc %T /sys/fs/cgroup)" = cgroup2fs ] || { echo "the VM does not use the unified cgroup v2 hierarchy" >&2; exit 1; }
loginctl enable-linger "$user"
systemctl start "user@$uid.service"
ctl="/sys/fs/cgroup/user.slice/user-$uid.slice/user@$uid.service/cgroup.controllers"
if ! { grep -qw memory "$ctl" && grep -qw pids "$ctl"; }; then
    say "delegating the memory and pids controllers to user@.service"
    mkdir -p /etc/systemd/system/user@.service.d
    printf '[Service]\nDelegate=cpu cpuset io memory pids\n' > /etc/systemd/system/user@.service.d/60-swm-delegate.conf
    systemctl daemon-reload
    systemctl restart "user@$uid.service"
fi
grep -qw memory "$ctl" && grep -qw pids "$ctl" || { echo "memory/pids are not delegated to user@$uid.service" >&2; exit 1; }
say "cgroup v2; controllers delegated to user@$uid.service: $(cat "$ctl")"
VMROOT

# ---- 4. the Python environment (VM-local disk, as the VM user)
colima_ ssh -- bash -ls -- "$ROOT" <<'VMUSER'
set -euo pipefail
root="$1"
say() { printf 'bootstrap[vm]: %s\n' "$*"; }
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    say "installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
venv="$HOME/swm/venv"
ab=""
for cand in "$root/ext/AutomationBench" "$root/../../agentrs/swm/ext/AutomationBench"; do
    if [ -d "$cand" ]; then ab="$(cd "$cand" && pwd)"; break; fi
done
if [ ! -x "$venv/bin/python" ]; then
    say "creating $venv (Python 3.13)"
    mkdir -p "$HOME/swm"
    uv venv --python 3.13 "$venv"
fi
# the packages of AutomationBench's lock file (uv.lock: the versions the macOS venv has), then the project itself
# editable; `uv export --frozen` only reads the lock. Skipped when the environment already imports everything.
if ! "$venv/bin/python" -c 'import pytest, datasets, verifiers, automationbench' 2>/dev/null; then
    if [ -n "$ab" ] && [ -f "$ab/uv.lock" ]; then
        say "installing AutomationBench's locked dependencies and the project (editable) from $ab"
        req="$(mktemp /tmp/swm-req.XXXXXX)"
        (cd "$ab" && uv export --frozen --no-emit-project --no-hashes --all-groups -q > "$req")
        uv pip install -q --python "$venv/bin/python" -r "$req"
        uv pip install -q --python "$venv/bin/python" --no-deps -e "$ab"
        rm -f "$req"
    else
        say "AutomationBench checkout not found: installing pytest only"
        uv pip install -q --python "$venv/bin/python" pytest
    fi
fi
say "venv: $("$venv/bin/python" --version) at $venv; AutomationBench: ${ab:-not found}"
VMUSER

# ---- 5. the self-test, inside the delegated scope, exactly as experiments run
say "sandbox self-test (python -m swm2.sandbox.selftest):"
if SWM_VM_FORWARD="" "$HERE/run.sh" python -m swm2.sandbox.selftest; then
    say "OK: the nsbox sandbox is fully functional in this VM"
else
    code=$?
    die "the sandbox self-test failed (exit $code): the nsbox backend must not be relied on in this VM"
fi
