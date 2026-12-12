"""Audit helper (experience pipeline): runs a small episode stream in a subprocess and SIGKILLs itself at the N-th
``os.replace`` (before or after the rename) or the N-th ``os.fsync`` once armed -- kill points chosen by the auditor,
independent of the pipeline's own ``SWM_XP_KILL_AT`` hooks.

    audit_xp_worker.py harness <root> [--kill-replace N] [--when before|after] [--kill-fsync N]
    audit_xp_worker.py system  <root> [--kill-replace N] [--when before|after] [--after K] [--n N]
"""
import argparse
import json
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = os.environ.get("AUDIT_XP_SRC") or str(HERE.parents[2] / "src")
XPT = os.environ.get("AUDIT_XP_TESTS") or str(HERE.parent / "experience")
for p in (XPT, SRC):
    sys.path.insert(0, p)

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("root")
ap.add_argument("--kill-replace", type=int, default=0)
ap.add_argument("--kill-fsync", type=int, default=0)
ap.add_argument("--when", default="after")
ap.add_argument("--after", type=int, default=2)
ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()

STATE = {"armed": False, "replace": 0, "fsync": 0}
_replace, _fsync = os.replace, os.fsync


def _die():
    os.kill(os.getpid(), signal.SIGKILL)


def replace(src, dst, *x, **kw):
    if STATE["armed"]:
        STATE["replace"] += 1
        if a.kill_replace and STATE["replace"] == a.kill_replace and a.when == "before":
            _die()
    r = _replace(src, dst, *x, **kw)
    if STATE["armed"] and a.kill_replace and STATE["replace"] == a.kill_replace and a.when == "after":
        _die()
    return r


def fsync(fd):
    if STATE["armed"]:
        STATE["fsync"] += 1
        if a.kill_fsync and STATE["fsync"] == a.kill_fsync:
            _die()
    return _fsync(fd)


os.replace, os.fsync = replace, fsync

if a.mode == "harness":
    from xp_helpers import Harness, ep_fix, ep_note, ep_task  # noqa: E402
    from swm2.experience.audit import audit  # noqa: E402
    root = Path(a.root)
    h = Harness(root)
    rec = h.xp.recover()
    stream = [ep_task(1, "a"), ep_task(2, "b"), ep_note(3, "c"), ep_fix(4, "a", 0.5), ep_fix(5, "b", 1.0)]
    for i, r in enumerate(stream):
        if i == 1:
            STATE["armed"] = True
        h.l0(r)  # idempotent redelivery of the completion event, as a caller that restarts would do
        h.xp.record(r)
        h.xp.drain()
    STATE["armed"] = False
    exps = h.exps()
    print(json.dumps({"counts": dict(STATE), "recover": {k: len(v) for k, v in rec.items()},
                      "exps": sorted((e.payload["polarity"], sorted(s["episode"] for s in e.payload["sources"]))
                                     for e in exps),
                      "signatures_unique": len({e.payload["signature"] for e in exps}) == len(exps),
                      "jobs": sorted((j["episode_id"], j["kind"], j["state"]) for j in h.jobs()),
                      "assoc": sorted((x["episode_id"], x["experience_id"]) for x in h.xp.files.associations()),
                      "held": len(h.xp.files.held()), "audit_ok": audit(root, h.repo)["ok"],
                      "violations": audit(root, h.repo)["violations"],
                      "tmp_left": sorted(p.name for p in (root / "experience").rglob(".*.tmp")),
                      "head": h.repo.head}))
else:
    from swm2.core import SWMConfig, SWMv2  # noqa: E402
    from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor  # noqa: E402
    from swm2.envs.toy import ToyShopDev  # noqa: E402
    from swm2.experience import all_experiences  # noqa: E402
    from swm2.experience.audit import audit  # noqa: E402
    root = Path(a.root)
    dev = ToyShopDev(n_tasks=a.n, seed=0)
    cfg = SWMConfig(engine="E4", l3_every=0)
    kw = dict(executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    swm = SWMv2.load(root, config=cfg, **kw) if (root / "ckpt" / "state.json").exists() else SWMv2(root, cfg, **kw)
    refs = dev.task_refs()[: a.n]
    for pos in range(int(swm.state["stream"].get("toy", 0)), len(refs)):
        if pos == a.after and (a.kill_replace or a.kill_fsync):
            STATE["armed"] = True
        swm.run_stream(dev, refs[: pos + 1], stream="toy")
        if STATE["armed"]:
            STATE["armed"] = False
            a.kill_replace = a.kill_fsync = 0
    exps = all_experiences(swm.repo, None)
    rep = audit(root)
    print(json.dumps({"counts": dict(STATE), "n_episodes": swm.state["n_episodes"],
                      "exps": sorted((e.payload["polarity"], sorted(s["episode"] for s in e.payload["sources"]))
                                     for e in exps),
                      "signatures_unique": len({e.payload["signature"] for e in exps}) == len(exps),
                      "status": swm.experience.status(), "audit_ok": rep["ok"], "violations": rep["violations"],
                      "errors": [j for j in swm.journal() if j["kind"] in ("experience_error", "experience_job_failed")]}))
    swm.close()
