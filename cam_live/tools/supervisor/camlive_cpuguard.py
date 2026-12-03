#!/usr/bin/env python3
"""CAM Live CPU reservation (2026-12-03): research CPU batches saturated the machine (load 160-220 on 112 cores) and
slowed the live run's launch-bound reasoning decode 2-3x. Every minute, every root-owned research process of the
project's venv or CAM Reuse's venvs (ServiceLab arms, research scripts, tests) is confined, thread by thread, to the
research CPUs, keeping a narrower affinity it already has. Reserved for the live run: WHOLE physical cores
0..N-1 (N = CAMLIVE_RESERVED_CORES, default 12) - both hyperthreads of each (here CPU k and k+56 share a core: an
earlier reservation of logical CPUs 0-23 left their siblings 56-79 to research and the live decode thread on CPU 0
ran at about half speed, 150-175 ms per step instead of 65-80). The GPUs sit on socket 0, as do cores 0..N-1. The
live run's own processes (its service users, the runtime and its supervisor, the log export) are never touched.
Nothing is killed or reniced; it only logs what it changed."""
import os, sys, time
ncpu = os.cpu_count() or 1
N = int(os.environ.get("CAMLIVE_RESERVED_CORES", "12"))


def _siblings(c):
    try:
        txt = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
    except OSError:
        return {c}
    out = set()
    for part in txt.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


RESERVED = set().union(*(_siblings(c) for c in range(N)))
RESEARCH = set(range(ncpu)) - RESERVED
VENVS = ("/workspace/agentrs/.venv_ornith/bin/python", "/workspace/cam-reuse/venvs/")   # research interpreters
SKIP = ("cam_live.runtime", "service_boot.py", "export_live_logs", "camlive_", "harness.credentials", "harness.browser")
print(f"{time.strftime('%FT%TZ', time.gmtime())} camlive_cpuguard: reserved for the live run {sorted(RESERVED)}; "
      f"research on {len(RESEARCH)} CPUs", flush=True)
while True:
    changed = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        pid = int(p)
        try:
            if os.stat(f"/proc/{p}").st_uid != 0:
                continue
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if not any(v in cmd for v in VENVS) or any(s in cmd for s in SKIP):
            continue
        n = 0
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                tid = int(t)
                cur = os.sched_getaffinity(tid)
                if cur & RESERVED:
                    os.sched_setaffinity(tid, (cur & RESEARCH) or RESEARCH)
                    n += 1
        except OSError:
            continue
        if n:
            changed.append(f"{pid}({n} threads): {cmd[:110].strip()}")
    for c in changed:
        print(f"{time.strftime('%FT%TZ', time.gmtime())} confined {c}", flush=True)
    time.sleep(60)
