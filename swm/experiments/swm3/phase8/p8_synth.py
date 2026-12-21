"""Synthetic re-tests (cycle 1c, 1d). Families are built with generator programs, which never reach a learner arm
except in arms explicitly labelled privileged.

    python p8_synth.py prepare                 # regenerate the Phase 7 held-out families (seed 22), cache
    python p8_synth.py acquire                 # the learner's own programs for every support task, charged
    python p8_synth.py episodes                # the 300 episodes, all arms
    python p8_synth.py calib                   # calibration cross on the original online protocol (E1071, compose)
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import p8common as C
from p8common import P8, RES, paired, prefix_scale, run_jobs

sys.path.insert(0, str(C.HERE.parent / "nextgen"))

from swm2.ng import fast as FA
from swm2.ng import prior as PR
from swm2.ng.synth import SynthConfig, make_families
from swm2.sl.enum import Language, search
from swm2.ws.data import Task
from swm2.ws.features import task_features
from swm2.ws.program import parse

META = Path("/home/user/carc/ng/meta")
SYN = Path("/home/user/carc/ng/synth")
_G: dict = {}


def dump(p, o):
    with gzip.open(p, "wb") as f:
        pickle.dump(o, f, protocol=4)


def load(p):                                              # written by this script or the Phase 7 generator (trusted)
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def fams22():
    return load(P8 / "fams_s22.pkl.gz")


def cmd_prepare(a):
    fams = [f for f in make_families(kinds=("template", "compose"), n=30, cfg=SynthConfig(seed=22, check="none"),
                                     workers=a.workers) if f is not None]
    ref = json.loads((META / "fams_s22_n30.json").read_text())
    assert [f.fid for f in fams] == [f["fid"] for f in ref], "regenerated families differ from Phase 7"
    dump(P8 / "fams_s22.pkl.gz", fams)
    print("families", len(fams))


def permute(t: Task) -> Task:
    def rot(v):
        v = list(v)
        return v[1:] + v[:1]
    return Task(t.uid, t.demo_in, rot(t.demo_out), t.test_in,
                [list(zip([x for x, _ in s], rot([y for _, y in s]))) for s in t.alt_demos])


def acquire(task, lang, budget):
    """The learner's own attempt on one practice task: stop at the first program passing the alternative supports."""
    def ok(e, _p):
        return all(np.array_equal(lang.run(e, x), y) for s in task.alt_demos for x, y in s)
    r = search(task.demo_in, task.demo_out, task.test_in, lang, budget, colors=task.colors(), accept=ok)
    e = r.found[r.accepted].expr if r.accepted is not None else None
    return e, r


def acquire_one(job):
    t = _G["fams"][job["fam"]].tasks[job["k"]].task
    if job["feedback"] == "permuted":
        t = permute(t)
    e, r = acquire(t, Language(), job["B"])
    from swm2.ws.program import to_str
    return {"program": to_str(e) if e is not None else None, "consistent": bool(r.found), "evals": r.evals,
            "cpu": round(r.cpu, 3)}


def cmd_acquire(a):
    _G["fams"] = fams22()
    jobs = [{"fam": i, "k": k, "feedback": fb, "B": a.B} for fb in ("true", "permuted")
            for i, f in enumerate(_G["fams"]) for k in range(f.info["n_support"])]
    rows = run_jobs(P8 / "syn_acquire.jsonl", jobs, acquire_one, a.workers, 4)
    for fb in ("true", "permuted"):
        rr = [r for r in rows if r["feedback"] == fb]
        print(fb, "supports", len(rr), "acquired", sum(r["program"] is not None for r in rr), "consistent only",
              sum(r["consistent"] and r["program"] is None for r in rr), "mean evals", np.mean([r["evals"] for r in rr]))


def episode_list():
    import ng_meta as NM
    tr = json.loads((META / "fams_s21_n60.json").read_text())
    te = json.loads((META / "fams_s22_n30.json").read_text())
    rng = np.random.default_rng(0)
    NM.episodes(tr, rng)
    eps = NM.episodes(te, rng)
    Ftr = np.array([t["f"] for f in tr for t in f["tasks"]])
    return eps, te, 1.0 / (Ftr.std(0) + 1e-3)


def ep_one(job):
    ep = _G["eps"][job["i"]]
    fams, B = _G["fams"], job["B"]
    qi, qk = ep["q"]
    st = fams[qi].tasks[qk]
    q = st.query_task()
    arm = job["arm"]
    sup = [tuple(s) for s in ep["sup"]]
    fb = "permuted" if arm == "permuted" else "true"
    acq = [_G["acq"][(i, k, fb)] for i, k in sup]
    spent = sum(r["evals"] for r in acq)
    items = []
    for (i, k), r in zip(sup, acq):
        priv = arm.startswith("generator")
        prog = fams[i].tasks[k].program if priv else r["program"]
        if prog is None or (arm == "unrelated" and i == qi) or (arm.endswith("boundary") and i != qi):
            continue
        items.append((np.array(_G["te"][i]["tasks"][k]["f"]), PR.counts(parse(prog))))
    P, a_ = None, 2.0
    if items and arm not in ("query only", "equal-compute search"):
        fq = np.array(_G["te"][qi]["tasks"][qk]["f"])
        if arm in ("fixed kernel",):
            sc, tau = _G["scale0"], 0.25
        elif arm in ("meta rule", "generator support, meta rule", "permuted"):
            sc, tau, a_ = _G["theta"]
        else:
            sc = None
        ev: dict = {}
        for f, c in items:
            w = 1.0 if sc is None else float(np.exp(-(((f - fq) * sc) ** 2).sum() / (tau * len(fq))))
            for n, k in c.items():
                ev[n] = ev.get(n, 0.0) + w * k
        P = PR.posterior(ev, PR.innate(), a_)
    lang = Language(logw=PR.logw(P) if P is not None else None)
    b = B + (spent if arm == "equal-compute search" else 0)
    r = search(q.demo_in, q.demo_out, q.test_in, lang, b, colors=q.colors())
    order = sorted(range(len(r.found)), key=lambda i: (-r.found[i].lp, i))

    def ok(f):
        return all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(f.preds, st.test_out))
    return {"correct": bool(order) and ok(r.found[order[0]]), "oracle": any(ok(f) for f in r.found),
            "solved": bool(r.found), "n_items": len(items), "support_evals": 0 if arm == "query only" else spent,
            "query_evals": r.evals, "cpu": round(r.cpu, 3)}


ARMS = ["query only", "uniform", "fixed kernel", "meta rule", "known boundary", "unrelated", "permuted",
        "equal-compute search", "generator support, uniform", "generator support, meta rule"]


def cmd_episodes(a):
    eps, te, scale0 = episode_list()
    acq = {(r["fam"], r["k"], r["feedback"]): r for r in map(json.loads, (P8 / "syn_acquire.jsonl").open())
           if r["B"] == a.B}
    th = json.loads((META / "theta_synth.json").read_text())
    _G.update(fams=fams22(), eps=eps, te=te, acq=acq, scale0=scale0, theta=(np.array(th["metric"]), th["tau"], th["a"]))
    jobs = [{"i": i, "arm": arm, "B": a.B} for arm in ARMS for i in range(len(eps))]
    rows = run_jobs(P8 / "syn_episodes.jsonl", jobs, ep_one, a.workers, 4)
    by = {arm: {r["i"]: r for r in rows if r["arm"] == arm} for arm in ARMS}
    clus = {i: te[e["q"][0]]["fid"] for i, e in enumerate(eps)}
    out = {}
    for arm in ARMS:
        rr = by[arm].values()
        out[arm] = {"correct": sum(r["correct"] for r in rr), "n": len(rr), "mean_items": float(np.mean([r["n_items"] for r in rr])),
                    "mean_support_evals": float(np.mean([r["support_evals"] for r in rr])),
                    "mean_query_evals": float(np.mean([r["query_evals"] for r in rr])), "cpu": round(sum(r["cpu"] for r in rr), 1)}
        print(f"{arm:32s}", out[arm])
    for x, y in (("meta rule", "uniform"), ("meta rule", "fixed kernel"), ("uniform", "query only"), ("meta rule", "query only"),
                 ("meta rule", "unrelated"), ("meta rule", "permuted"), ("meta rule", "equal-compute search"),
                 ("known boundary", "meta rule"), ("generator support, meta rule", "generator support, uniform")):
        p = paired({i: r["correct"] for i, r in by[x].items()}, {i: r["correct"] for i, r in by[y].items()}, clus)
        out[f"{x} - {y}"] = p
        print(f"{x} - {y}: {C.fmt(p)}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "synth_episodes_acquired.json").write_text(json.dumps(out, indent=1))


# --------------------------------------------------------------------------------------- calibration cross (1c)


def calib_one(job):
    from swm2.ws.learner import WakeSleepLearner
    fam = _G["by"][job["fid"]]
    L = _G.setdefault("L", WakeSleepLearner.load(C.WS / "L1_main/ckpt_E1071.pkl.gz"))
    old = 1.0 / L.recog.sd
    th = json.loads((META / "theta_synth.json").read_text())
    rel = np.array(th["metric"]) / _G["scale0"]              # learned relevance multipliers, scale removed
    cal = _G["cal"]
    kw = {"uniform": dict(kernel="none", a=2.0),
          "old scale, fixed": dict(kernel="feat", tau=0.25, a=2.0, metric=list(old)),
          "prefix scale, fixed": dict(kernel="feat", tau=0.25, a=2.0, metric=list(cal)),
          "old scale, learned relevance": dict(kernel="feat", tau=th["tau"], a=th["a"], metric=list(old * rel)),
          "prefix scale, learned relevance": dict(kernel="feat", tau=th["tau"], a=th["a"], metric=list(cal * rel)),
          "support scale, fixed": dict(kernel="feat", tau=0.25, a=2.0, metric=None)}[job["arm"]]
    cfg, st = FA.FastConfig(**kw), FA.FastState()
    F = [task_features(s.task.demo_in, s.task.demo_out) for s in fam.support]
    acq = 0
    for k, s in enumerate(fam.support):
        if job["arm"] == "support scale, fixed":            # scale from the episode's own observed tasks so far
            cfg.metric = list(prefix_scale(np.array(F[:k + 1])))
        FA.attach(L, st, cfg)
        acq += bool(FA.observe_support(L, s.task, 20000, st, cfg)["corpus"])
        del L.phases_for
    if job["arm"] == "support scale, fixed":
        cfg.metric = list(prefix_scale(np.array(F)))
    FA.attach(L, st, cfg)
    out = []
    for q in fam.queries:
        t = q.query_task()
        f = task_features(t.demo_in, t.demo_out)
        rec = L.wake(t, learn=False, budget=5000)
        ok = bool(rec["_preds"]) and all(p is not None and p.shape == o.shape and bool((p == o).all())
                                         for p, o in zip(rec["_preds"][0], q.test_out))
        out.append({"correct": ok, "mass": FA.evidence_for(L, f, st, cfg)[1]})
    del L.phases_for
    return {"acquired": acq, "q": out}


def cmd_calib(a):
    fams = load(SYN / "families_s0_n12.pkl.gz")
    fams = [f for f in (fams["fams"] if isinstance(fams, dict) else fams) if f is not None]
    _, _, scale0 = episode_list()
    st = C.Stream("L1_main")
    _G.update(by={f.fid: f for f in fams}, scale0=scale0, cal=prefix_scale(st.F))
    arms = ["uniform", "old scale, fixed", "prefix scale, fixed", "support scale, fixed", "old scale, learned relevance",
            "prefix scale, learned relevance"]
    jobs = [{"fid": f.fid, "arm": arm} for arm in arms for f in fams if f.kind in a.kinds.split(",")]
    rows = run_jobs(P8 / "syn_calib.jsonl", jobs, calib_one, a.workers, 1)
    out = {}
    for kind in a.kinds.split(","):
        for arm in arms:
            rr = [r for r in rows if r["arm"] == arm and r["fid"].startswith(kind)]
            out[f"{kind}|{arm}"] = s = {
                "correct": sum(q["correct"] for r in rr for q in r["q"]), "n": sum(len(r["q"]) for r in rr),
                "acquired": sum(r["acquired"] for r in rr), "supports": 8 * len(rr),
                "median evidence mass": float(np.median([q["mass"] for r in rr for q in r["q"]]))}
            print(f"{kind:9s} {arm:34s}", s)
    (RES / "synth_calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--kinds", default="compose")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "acquire": cmd_acquire, "episodes": cmd_episodes, "calib": cmd_calib}[a.cmd](a)
