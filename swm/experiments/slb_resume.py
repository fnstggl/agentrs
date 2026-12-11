"""Resume ServeLearnBench runs or retention chains interrupted by a container restart, with the official Runner's
resume. For each run directory: the pre-restart manifest and memory are kept (manifest_pre_restart_<tag>.json,
memory_pre_restart_<tag>/); the run restarts from its recorded argv plus --resume, with a run cap equal to the
original cap minus what the ledger already booked for that run_id (at least --min-cap). The resumed learner starts
empty and replays update() over the recorded served episodes in block order (that is what the official resume does),
then continues the stream. Test rows already recorded are kept as they are.

  python swm/experiments/slb_resume.py --tag 0424 results/slb/slb_b2_swm_s0 ... [--cap-override 0.45] [--extra ...]
Prints one command per run; --launch starts them (each logs to <run>/stdout.log, appended).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/user/swm_ext/venvs/servelearn/bin/python"


def spent_by_run() -> Counter:
    c: Counter = Counter()
    for line in (ROOT / "results" / "cost_ledger.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        c[r.get("run_id")] += r.get("cost_usd", 0) or 0
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--min-cap", type=float, default=0.2)
    ap.add_argument("--cap-override", type=float, default=None)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--restore", action="store_true",
                    help="restore the learner's logged state (run_*.py --restore-memory) instead of re-learning; the "
                         "memory directory is kept in place and a backup copy is made")
    ap.add_argument("--not-before", default=None, help="UTC HH:MM: the detached process waits until then (off-peak)")
    a = ap.parse_args()
    spent = spent_by_run()
    for p in a.dirs:
        d = (ROOT / p) if not Path(p).is_absolute() else Path(p)
        man = json.loads((d / "manifest.json").read_text())
        argv = list(man["argv"])
        if "--cap" in argv:
            i = argv.index("--cap")
            # the ORIGINAL cap: earlier resumes rewrote manifest.json with an already-reduced cap (caps only shrink)
            cap0 = max(float(m["argv"][m["argv"].index("--cap") + 1])
                       for m in [man] + [json.loads(q.read_text()) for q in d.glob("manifest_pre_restart_*.json")]
                       if "--cap" in m["argv"])
            cap = a.cap_override if a.cap_override is not None else max(a.min_cap, round(cap0 - spent[man["run_id"]], 2))
            argv[i + 1] = f"{cap:.2f}"
        argv = [x for x in argv if x not in ("--resume", "--restore-memory")] + ["--resume"] + a.extra
        if a.restore:
            argv.append("--restore-memory")
        cmd = [PY] + argv
        print(f"{man['run_id']}: booked ${spent[man['run_id']]:.3f}; cmd: {' '.join(cmd[1:])}")
        if a.launch:
            if (d / f"manifest_pre_restart_{a.tag}.json").exists():
                print(f"  backups for tag {a.tag} already exist (relaunch): kept as they are")
            else:
                shutil.copy(d / "manifest.json", d / f"manifest_pre_restart_{a.tag}.json")
            if (d / f"memory_pre_restart_{a.tag}").exists():
                pass
            elif (d / "memory").exists():
                if a.restore:
                    shutil.copytree(d / "memory", d / f"memory_pre_restart_{a.tag}")
                else:
                    (d / "memory").rename(d / f"memory_pre_restart_{a.tag}")
            if a.not_before:
                hh, mm = a.not_before.split(":")
                wait = (f'until [ "$(date -u +%H%M)" -ge "{hh}{mm}" ]; do sleep 30; done; ')
                cmd = ["bash", "-c", wait + "exec " + " ".join(shlex.quote(x) for x in cmd)]
            log = open(d / "stdout.log", "a")
            log.write(f"\n===== resumed after container restart (tag {a.tag}"
                      f"{', learner state restored' if a.restore else ''}"
                      f"{', waiting until ' + a.not_before + ' UTC' if a.not_before else ''}) =====\n")
            log.flush()
            subprocess.Popen(cmd, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT,
                             env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
                             start_new_session=True)


if __name__ == "__main__":
    main()
