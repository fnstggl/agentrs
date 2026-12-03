#!/usr/bin/env python3
"""CAM Live CPU reservation (2026-12-03): research CPU batches saturated the machine (load 160-220 on 112 cores) and
slowed the live run's launch-bound reasoning decode 2-3x. Every minute, every root-owned research process of the
project's venv or CAM Reuse's venvs (ServiceLab arms, research scripts, tests) is confined, thread by thread, to cores RESEARCH (default
24-111), keeping a narrower affinity it already has; cores 0-23 are left to the live run. The live run's own
processes (its service users, the runtime and its supervisor, the log export) are never touched. Nothing is killed
or reniced; it only logs what it changed."""
import os, sys, time
LIVE_LO, LIVE_HI = 0, int(os.environ.get("CAMLIVE_RESERVED_LAST_CORE", "23"))
ncpu = os.cpu_count() or 1
RESEARCH = set(range(LIVE_HI + 1, ncpu))
VENVS = ("/workspace/agentrs/.venv_ornith/bin/python", "/workspace/cam-reuse/venvs/")   # research interpreters
SKIP = ("cam_live.runtime", "service_boot.py", "export_live_logs", "camlive_", "harness.credentials", "harness.browser")
print(f"{time.strftime('%FT%TZ', time.gmtime())} camlive_cpuguard: research confined to {min(RESEARCH)}-{max(RESEARCH)}",
      flush=True)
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
                if cur & set(range(LIVE_LO, LIVE_HI + 1)):
                    os.sched_setaffinity(tid, (cur & RESEARCH) or RESEARCH)
                    n += 1
        except OSError:
            continue
        if n:
            changed.append(f"{pid}({n} threads): {cmd[:110].strip()}")
    for c in changed:
        print(f"{time.strftime('%FT%TZ', time.gmtime())} confined {c}", flush=True)
    time.sleep(60)
