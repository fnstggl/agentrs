"""Sandboxed learner process of the invention driver. Runs INSIDE swm2.sandbox (started by
experiments/swm3/hybrid/ws_invent.py); never run by the trusted teacher process.

    python -I -c BOOT segment BOX          continue the experience stream from BOX/state/cur.pkl.gz (or start it)
                                            until the next invention point (exit 10, request file written) or the
                                            end (exit 0)
    python -I -c BOOT eval BOX --ckpt E --inputs FILE --budget B --out NAME [--workers W]
    python -I -c BOOT wake BOX --ckpt E --inputs FILE --index I --budget B --out NAME   (one wake; tests)

Files in BOX (the only writable bind of the sandbox):
    run.json            run configuration (written by the trusted driver)
    state/cur.pkl.gz    resumable state (sandbox-written pickle: learner state + invention set + stream position)
    ckpt_E{E}.pkl.gz    checkpoints (same format)
    stream.jsonl        one JSON line per task ("type": "task") and per event (sleep, request, verdict, inv_solved)
    req_{R}.json        invention request R: clusters of failed experience tasks, by opaque uid ONLY
    resp_{R}.json       the trusted teacher's answer: proposals (source TEXT + signature + doc)
    verdicts_{R}.json   gate verdicts of round R
    eval_*.jsonl        frozen evaluation rows: per found program (rank order) digests of its test predictions
The learner sees demo pairs, test INPUTS and (experience) alternative support sets only; test outputs, task ids and
generator metadata never enter the sandbox. Scoring is done by the trusted driver from prediction digests.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from .data import Task
from .features import task_features
from .grid import DT
from .invent import (GateCfg, InventionSet, feedback_item, forkmap, gate_proposal, load_ckpt, pick_clusters,
                     probation_round, save_ckpt, wake_record, zfeats)
from .learner import Config, WakeSleepLearner

EXIT_REQUEST = 10
MEM_DROP = ("found_digests", "sel_digests", "guard")


def _g(a):
    return np.asarray(a, dtype=DT)


def load_tasks(path) -> list:
    d = json.loads(Path(path).read_text())
    out = []
    for t in d["tasks"]:
        out.append(Task(t["uid"], [_g(i) for i, _ in t["train"]], [_g(o) for _, o in t["train"]],
                        [_g(i) for i in t["test_in"]], [[(_g(i), _g(o)) for i, o in sup] for sup in t.get("alt", [])]))
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _phases(r) -> list:
    return [{k: p.get(k) for k in ("phase", "budget", "evals", "first", "cpu")} for p in r.get("phases", [])]


def stub_record(task: Task, budget: int, err: str, lib_size: int) -> dict:
    """Memory record for a wake whose forked child failed (hard timeout / died): an unsolved task."""
    return {"uid": task.uid, "feats": task_features(task.demo_in, task.demo_out), "demo_in": task.demo_in,
            "demo_out": task.demo_out, "test_in": task.test_in, "solved": False, "n_found": 0, "found": [],
            "order": [], "selected": None, "corpus": None, "evals": budget, "first_evals": None, "search_cpu": 0.0,
            "phases": [], "levels": 0, "needed_budget": None, "abstractions_used": [], "cpu": 0.0, "ranker_X": [],
            "ranker_y": [], "lib_size": lib_size, "invented_used": [], "error": err}


def task_line(pos: int, r: dict) -> dict:
    return {"type": "task", "pos": pos, "uid": r["uid"], "solved": bool(r["solved"]), "n_found": int(r["n_found"]),
            "verified": sum(1 for f in r["found"] if f.get("verified")), "corpus": r["corpus"],
            "in_corpus": bool(r["corpus"]), "first_evals": r["first_evals"], "evals": r["evals"],
            "needed_budget": r["needed_budget"], "phases": _phases(r), "abstractions_used": r["abstractions_used"],
            "invented_used": r.get("invented_used", []), "cpu": r["cpu"], "lib_size": r["lib_size"],
            "sel_digests": r.get("sel_digests", []), "guard": r.get("guard", {}), "error": r.get("error")}


class Segment:
    def __init__(self, box: Path):
        self.box = box
        self.cfg = json.loads((box / "run.json").read_text())
        c = self.cfg
        self.tasks_list = load_tasks(c["inputs"])[:c["n"]]
        self.tasks = {t.uid: t for t in self.tasks_list}
        self.gcfg = GateCfg(**{k: v for k, v in c.get("gate", {}).items() if k in {f.name for f in fields(GateCfg)}})
        self.gcfg.workers = c["workers"]
        self.statep = box / "state" / "cur.pkl.gz"
        (box / "state").mkdir(exist_ok=True)
        self.logp = box / "stream.jsonl"

    # ---- persistence
    def save_state(self):
        self.log.flush()
        os.fsync(self.log.fileno())
        save_ckpt(self.statep, self.L, self.inv, {"pos": self.pos, "pending": self.pending, "last_inv": self.last_inv,
                                                 "round": self.R, "log_bytes": self.logp.stat().st_size})

    def load_or_init(self):
        c = self.cfg
        if self.statep.exists():
            self.L, self.inv, ex = load_ckpt(self.statep)
            self.pos, self.pending, self.last_inv, self.R = ex["pos"], ex["pending"], ex["last_inv"], ex["round"]
            with open(self.logp, "r+b") as f:          # drop anything logged after the saved state
                f.truncate(ex["log_bytes"])
            self.log = open(self.logp, "a")
            print(f"resumed at pos {self.pos} round {self.R} pending={bool(self.pending)} "
                  f"inventions={[i.name for i in self.inv.items]}", flush=True)
            return
        cfg = Config(budget=c["budget"], sleep_every=c["sleep_every"], seed=c["seed"], n_dreams=c["n_dreams"])
        for k, v in c.get("overrides", {}).items():
            setattr(cfg, k, v)
        self.L = WakeSleepLearner(cfg)
        self.inv = InventionSet()
        self.pos, self.pending, self.last_inv, self.R = 0, None, 0, 0
        self.log = open(self.logp, "w")
        if 0 in c["ckpts"]:
            save_ckpt(self.box / "ckpt_E0.pkl.gz", self.L, self.inv, {"E": 0})
        self.save_state()

    def write(self, obj):
        self.log.write(json.dumps(_jsonable(obj)) + "\n")

    # ---- steps
    def wake_block(self, E):
        c = self.cfg
        block = self.tasks_list[self.pos:E]
        tw = time.time()
        L = self.L
        res = forkmap(lambda t: wake_record(L, t, c["budget"]), block, workers=c["workers"],
                      timeout=c.get("task_timeout", 900.0))
        recs = []
        for k, (t, (st, r)) in enumerate(zip(block, res)):
            if st != "ok":
                r = stub_record(t, c["budget"], str(r)[:80], len(L.library.items))
            self.write(task_line(self.pos + k + 1, r))
            L.memory.append({kk: v for kk, v in r.items() if kk not in MEM_DROP})
            recs.append(r)
        stats = {"block": len(block), "solved_block": sum(bool(r["solved"]) for r in recs),
                 "wake_cpu_block": sum(float(r["cpu"]) for r in recs), "wake_wall": time.time() - tw}
        self.pos = E
        return stats

    def probation(self, E) -> None:
        """v2: test the probation pool on this round's new failures before any model call."""
        L, mem = self.L, self.L.memory
        lo = 0 if self.cfg.get("probation_scope", "all") == "all" else self.last_inv
        failed = [i for i in range(lo, E) if not mem[i]["solved"]]
        evs = probation_round(L, self.inv, failed, self.tasks, self.gcfg, self.R, E) if self.inv.probation else []
        out = []
        for ev in evs:
            new = ev.pop("new", {}) or {}
            for i, r in sorted(new.items()):            # memory already updated by probation_round
                self.write({"type": "inv_solved", "round": self.R, "E": E, "pid": ev["pid"], "name": ev["name"],
                            "via": "probation", **{k: x for k, x in task_line(i + 1, r).items() if k != "type"}})
            self.write(ev)
            out.append({k: ev[k] for k in ("pid", "verdict", "name", "checked", "hits", "verified", "entered_round",
                                           "entered_E", "cpu")})
            print(f"probation {ev['pid']}: checked {ev['checked']} hits {ev['hits']} -> {ev['verdict']}",
                  flush=True)
        (self.box / f"probation_{self.R}.json").write_text(json.dumps(_jsonable(
            {"kind": "probation_events", "round": self.R, "E": E, "events": out,
             "pool": [p["pid"] for p in self.inv.probation]})))

    def request(self, E, ci, stats) -> bool:
        c = self.cfg
        self.R += 1
        mem = self.L.memory
        if c.get("probation"):
            self.probation(E)
        failed = [i for i in range(self.last_inv, E) if not mem[i]["solved"]]
        self.last_inv = E
        pool = [i for i in range(E) if not mem[i]["solved"]] if c.get("neighbour_pool") == "all" else None
        clusters = pick_clusters(zfeats(mem), failed, R=c["clusters"], k=c["neighbours"], pool=pool) \
            if failed else []
        if not clusters:
            self.write({"type": "request", "round": self.R, "E": E, "clusters": [], "note": "no failures"})
            return False
        req = {"kind": "invent_request", "round": self.R, "E": E,
               "clusters": [{"cid": j, "uids": [mem[i]["uid"] for i in cl]} for j, cl in enumerate(clusters)]}
        (self.box / f"req_{self.R}.json").write_text(json.dumps(req))
        self.write({"type": "request", "round": self.R, "E": E, "clusters": [x["uids"] for x in req["clusters"]]})
        self.pending = {"round": self.R, "E": E, "clusters": clusters, "ci": _jsonable(ci), "stats": stats}
        self.save_state()
        print(f"request {self.R} at E={E}: {len(clusters)} clusters from {len(failed)} failures", flush=True)
        return True

    def run_round(self):
        p = self.pending
        R, E = p["round"], p["E"]
        resp = json.loads((self.box / f"resp_{R}.json").read_text())
        props = resp.get("proposals") if isinstance(resp, dict) and resp.get("round") == R else None
        if not isinstance(props, list):
            raise SystemExit(f"bad response file for round {R}")
        L = self.L
        Z = zfeats(L.memory)
        verdicts = []
        for prop in props:
            if not isinstance(prop, dict) or not isinstance(prop.get("cid"), int) or not \
                    0 <= prop["cid"] < len(p["clusters"]):
                continue
            print(f"gate {prop.get('pid')} ({prop.get('status')})", flush=True)
            v, new = gate_proposal(L, self.inv, prop, p["clusters"][prop["cid"]], self.tasks, Z, self.gcfg, R, E,
                                   probation=bool(self.cfg.get("probation")))
            verdicts.append(v)
            print("  ->", v["verdict"], v["reason"], json.dumps({k: v[k] for k in ("stage1", "stage2")}),
                  f"cpu {v['gate_cpu']:.1f}s", flush=True)
            self.write({"type": "verdict", "round": R, "E": E, **v})
            for i, r in sorted(new.items()):
                self.write({"type": "inv_solved", "round": R, "E": E, "pid": v["pid"], "name": v["name"],
                            **{k: x for k, x in task_line(i + 1, r).items() if k != "type"}})
                L.memory[i] = {**{kk: x for kk, x in r.items() if kk not in MEM_DROP}, "inv_round": R,
                               "inv_name": v["name"]}
            if new:
                L.refit_prior()                    # the corpus gained the newly verified programs
        (self.box / f"verdicts_{R}.json").write_text(json.dumps(_jsonable(
            {"kind": "invent_verdicts", "round": R, "verdicts": verdicts})))
        return verdicts

    def sleep_ckpt(self, E, ci, stats, t0):
        L = self.L
        si = L.sleep()
        h = {"E": E, "wall": time.time() - t0, **stats, "corpus": ci["corpus"], "lib_size": ci["lib_size"],
             "new": ci["new"], "consolidate_cpu": ci["cpu"], "sleep_cpu": si["cpu"], "dreams": si["dreams"]["n"],
             "dream_cpu": si["dreams"]["cpu"],
             "recog": None if si["recog"] is None else {"n": si["recog"]["n"], "cpu": si["recog"]["cpu"],
                                                        "loss": si["recog"]["loss"][-1],
                                                        "nll_real": si["recog"].get("nll_real")},
             "n_inventions": len(self.inv.items), "inventions": [i.name for i in self.inv.items]}
        L.history.append(h)
        self.write({"type": "sleep", **{k: v for k, v in h.items() if k != "new"}, "new": ci["new"]})
        print(json.dumps(_jsonable({k: v for k, v in h.items() if k not in ("new",)})), "new:", ci["new"],
              flush=True)
        if E in self.cfg["ckpts"]:
            save_ckpt(self.box / f"ckpt_E{E}.pkl.gz", L, self.inv, {"E": E})

    def run(self) -> int:
        c = self.cfg
        self.load_or_init()
        t0 = time.time()
        n = len(self.tasks_list)
        if self.pending:
            p = self.pending
            self.run_round()
            self.sleep_ckpt(p["E"], p["ci"], p["stats"], t0)
            self.pending = None
            self.save_state()
        inv_pts = set(range(c["invent_every"], n + 1, c["invent_every"])) if c.get("invent") else set()
        bounds = sorted(set(range(c["sleep_every"], n, c["sleep_every"])) | {e for e in c["ckpts"] if 0 < e <= n}
                        | {n} | inv_pts)
        for E in [e for e in bounds if e > self.pos]:
            stats = self.wake_block(E)
            ci = self.L.consolidate()
            if E in inv_pts and self.request(E, ci, stats):
                return EXIT_REQUEST
            self.sleep_ckpt(E, ci, stats, t0)
            self.save_state()
        self.write({"type": "done", "pos": self.pos, "inventions": [i.to_dict() for i in self.inv.items]})
        self.save_state()
        print("segment done; stream complete", flush=True)
        return 0


# ----------------------------------------------------------------------------------------------- evaluation


def eval_row(r: dict) -> dict:
    order = r["order"]
    found = [{"evals": r["found"][i]["evals"], "d": d} for i, d in zip(order, r.get("found_digests", []))]
    return {"uid": r["uid"], "solved": bool(r["solved"]), "n_found": int(r["n_found"]), "evals": r["evals"],
            "first_evals": r["first_evals"], "cpu": r["cpu"], "levels": r["levels"], "selected": r["selected"],
            "abstractions_used": r["abstractions_used"], "invented_used": r.get("invented_used", []),
            "needed_budget": r["needed_budget"], "phases": _phases(r), "found": found, "guard": r.get("guard", {}),
            "error": r.get("error")}


def masked_names(L) -> set:
    """Invented primitives plus every library abstraction whose body (transitively) calls one."""
    from . import dsl
    from .invent import GROUP
    m = {n for n, p in dsl.PRIMS.items() if p.group == GROUP}
    bodies = dict(getattr(L.reg, "bodies", {}) or {})

    def calls(e) -> set:
        out = {e[0]}
        for c in e[1:]:
            out |= calls(c)
        return out
    grew = True
    while grew:
        grew = False
        for n, b in bodies.items():
            if n not in m and calls(b) & m:
                m.add(n)
                grew = True
    return m


def mask_invented(L) -> list:
    """ANALYSIS ONLY (diagnosis of amendment I1's INV3 failure): every Grammar built in this process gives the masked
    productions log-weight -1e9, i.e. probability 0 after normalisation; all other learner state is unchanged."""
    from . import program
    m = masked_names(L)
    orig = program.Grammar.w

    def w(self, name):
        return -1e9 if name in m else orig(self, name)
    program.Grammar.w = w
    return sorted(m)


def cmd_eval(a):
    box = Path(a.box)
    L, inv, _ = load_ckpt(box / f"ckpt_E{a.ckpt}.pkl.gz")
    if a.mask_invented:
        print(f"masked productions: {len(mask_invented(L))}", flush=True)
    tasks = load_tasks(a.inputs)
    t0 = time.time()
    res = forkmap(lambda t: wake_record(L, t, a.budget), tasks, workers=a.workers, timeout=a.task_timeout)
    with open(box / a.out, "w") as f:
        for t, (st, r) in zip(tasks, res):
            if st != "ok":
                r = stub_record(t, a.budget, str(r)[:80], len(L.library.items))
                r["found_digests"] = []
            f.write(json.dumps(_jsonable(eval_row(r))) + "\n")
    print(f"eval E{a.ckpt} {a.out}: {len(tasks)} tasks, {sum(1 for s, r in res if s == 'ok' and r['solved'])} solved, "
          f"wall {time.time() - t0:.0f}s, inventions {[i.name for i in inv.items]}", flush=True)
    return 0


def cmd_feedback(a):
    """v2 repair loop: run each proposal with its stated parameters on the TRAIN inputs of its shown tasks."""
    box = Path(a.box)
    cfg = json.loads((box / "run.json").read_text())
    tasks = {t.uid: t for t in load_tasks(cfg["inputs"])}
    req = json.loads((box / f"fbreq_{a.round}_{a.turn}.json").read_text())
    items = [it for it in req.get("items", []) if isinstance(it, dict) and all(u in tasks for u in it.get("uids", []))]
    res = forkmap(lambda it: feedback_item(it, tasks), items, workers=a.workers, timeout=a.task_timeout)
    out = []
    for it, (st, r) in zip(items, res):
        out.append(r if st == "ok" else {"key": it.get("key"), "static": None, "error": "timeout"
                                         if r == "timeout" else "crash", "tasks": []})
    (box / f"fb_{a.round}_{a.turn}.json").write_text(json.dumps(_jsonable(
        {"kind": "feedback", "round": a.round, "turn": a.turn, "items": out})))
    return 0


def cmd_wake(a):
    box = Path(a.box)
    L, inv, _ = load_ckpt(box / f"ckpt_E{a.ckpt}.pkl.gz")
    t = load_tasks(a.inputs)[a.index]
    st, r = forkmap(lambda t: wake_record(L, t, a.budget), [t], workers=1, timeout=a.task_timeout)[0]
    if st != "ok":
        r = stub_record(t, a.budget, str(r)[:80], len(L.library.items))
        r["found_digests"] = []
    (box / a.out).write_text(json.dumps(_jsonable(eval_row(r))))
    return 0


def _direct_fit(prop, tasks_by_uid, uids) -> dict:
    """Diagnosis (in a forked child): does the proposed primitive ALONE, with some assignment of its non-grid
    arguments (C: task colours, I: 0..5, D: 8 directions; extra G arguments: the input), map the demo inputs of
    each motivating task to its outputs (all pairs / at least one pair), and do the alternative supports agree?"""
    import itertools

    from . import dsl as _dsl
    from .invent import compile_primitive, make_callable
    args = tuple(prop["args"])
    fn = make_callable(compile_primitive(prop["source"], prop["fn_name"], len(args)), "nx", args, prop["ret"])
    out = {"tasks": 0, "fit_all": 0, "fit_some": 0, "fit_all_alt_ok": 0}
    if prop["ret"] != "G":
        return out
    for u in uids:
        t = tasks_by_uid[u]
        out["tasks"] += 1
        cols = sorted(t.colors())
        doms = []
        for a in args[1:]:
            doms.append({"G": ["x"], "C": cols, "I": list(range(6)), "D": list(_dsl.DIRS.values())}[a])
        if args[0] != "G":
            continue
        best_all, best_some, alt_ok = False, False, False
        for combo in itertools.islice(itertools.product(*doms), 2000):
            ok = []
            for x, y in zip(t.demo_in, t.demo_out):
                try:
                    v = fn(x, *[x if c == "x" else c for c in combo])
                    ok.append(v.shape == y.shape and bool((v == y).all()))
                except Exception:                       # noqa: BLE001
                    ok.append(False)
            best_some |= any(ok)
            if all(ok):
                best_all = True
                good = True
                for sup in t.alt_demos:
                    for x, y in sup:
                        try:
                            v = fn(x, *[x if c == "x" else c for c in combo])
                            good &= v.shape == y.shape and bool((v == y).all())
                        except Exception:               # noqa: BLE001
                            good = False
                alt_ok |= good
        out["fit_all"] += best_all
        out["fit_some"] += best_some
        out["fit_all_alt_ok"] += alt_ok
    return out


def cmd_diag(a):
    """Failure-mode diagnosis of the proposals of round a.round (counts only)."""
    box = Path(a.box)
    cfg = json.loads((box / "run.json").read_text())
    tasks = {t.uid: t for t in load_tasks(cfg["inputs"])}
    req = json.loads((box / f"req_{a.round}.json").read_text())
    resp = json.loads((box / f"resp_{a.round}.json").read_text())
    clusters = {c["cid"]: c["uids"] for c in req["clusters"]}
    props = [p for p in resp["proposals"] if p.get("status") == "ok"]

    def one(p):
        try:
            return _direct_fit(p, tasks, clusters[p["cid"]])
        except Exception as e:                          # noqa: BLE001
            return {"error": type(e).__name__}
    res = forkmap(one, props, workers=a.workers, timeout=300)
    out = {p["pid"]: (r if s == "ok" else {"error": str(r)[:40]}) for p, (s, r) in zip(props, res)}
    (box / f"diag_{a.round}.json").write_text(json.dumps(out))
    print(json.dumps(out), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["segment", "eval", "wake", "diag", "feedback"])
    ap.add_argument("box")
    ap.add_argument("--ckpt", type=int, default=0)
    ap.add_argument("--inputs", default="")
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--out", default="eval.jsonl")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--turn", type=int, default=0)
    ap.add_argument("--task-timeout", type=float, default=900.0)
    ap.add_argument("--mask-invented", action="store_true", help="analysis only: invented productions get weight 0")
    a = ap.parse_args(argv)
    if a.cmd == "segment":
        code = Segment(Path(a.box)).run()
    elif a.cmd == "eval":
        code = cmd_eval(a)
    elif a.cmd == "diag":
        code = cmd_diag(a)
    elif a.cmd == "feedback":
        code = cmd_feedback(a)
    else:
        code = cmd_wake(a)
    sys.stdout.flush()
    sys.exit(code)


if __name__ == "__main__":
    main()
