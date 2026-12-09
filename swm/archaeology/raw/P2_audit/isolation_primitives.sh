#!/bin/bash
# P2 audit: which isolation primitives work in this container (no bubblewrap, no docker daemon).
# Writes only inside a mktemp directory. Never writes to system paths.
set -u
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
echo "docker daemon: $(timeout 5 docker ps >/dev/null 2>&1 && echo up || echo 'not reachable')"
echo "bwrap: $(command -v bwrap || echo absent)"
timeout 20 unshare --user --map-root-user --net --pid --mount --fork --mount-proc env -i PATH=/usr/bin T="$T" sh -c '
  echo "in-ns pid of shell: $$  uid: $(id -u)"
  mount --bind "$T" "$T" && mount -o remount,bind,ro "$T" && (echo x > "$T/should_fail" 2>/dev/null && echo "ro bind: WRITE SUCCEEDED" || echo "ro bind: write refused")
  mount -t tmpfs none /home && mount -t tmpfs none /root && mount -t tmpfs none /tmp && echo "tmpfs over /home /root /tmp: ok (home entries: $(ls -A /home | wc -l))"
  /usr/bin/python3 -I -c "
import os, socket
print(\"env vars in child:\", len(os.environ))
try:
    socket.create_connection((\"1.1.1.1\", 80), 2); print(\"network: OPEN\")
except OSError as e:
    print(\"network: blocked (\", e.strerror, \")\")
"'
echo "NOTE: uid 0 inside a --map-root-user namespace is real root here, so files owned by root are WRITABLE unless bind-remounted read-only (verified by accident: see P2_audit.md §4)."
timeout 20 prlimit --as=300000000 --cpu=1 --nofile=32 --nproc=64 /usr/bin/python3 -I -c "
try:
    x = bytearray(400_000_000); print('as limit: NOT enforced')
except MemoryError:
    print('prlimit --as: MemoryError (enforced)')
"
timeout 20 prlimit --cpu=1 /usr/bin/python3 -I -c "while True: pass"; echo "prlimit --cpu=1 busy loop exit code: $? (137/152 = killed by SIGKILL/SIGXCPU)"
