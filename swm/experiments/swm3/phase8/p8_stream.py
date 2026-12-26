"""End-to-end source stream for the structure learner: one budget per task, own successes and failures only.

    python p8_stream.py run --order L1_main --arms none,exact,template --B 1000 --workers 3
    python p8_stream.py report --B 1000

Practice feedback = demonstrations + alternative supports (as in L1). Test outputs are read only to score.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, paired

from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.sl.templates import abstract
from swm2.sl.enum import Language
from swm2.sl.place import place_language
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.data import TaskStore

from p8_base import load_cache, load_two_queues

ARMS = {
    "none": (dict(tpl_share=0.0, macro_share=0.0), "ignore", False),
    "exact": (dict(macro_share=0.0), "exact", False),
    "template": (dict(macro_share=0.0), "template", False),
    "template+fragments": (dict(), "template+fragments", False),
    "counts": (dict(tpl_share=0.0, macro_share=0.0), "ignore", True),
    "template+counts": (dict(macro_share=0.0), "template", True),
    "generalize": (dict(macro_share=0.0), "generalize", False),
    "generalize+counts": (dict(macro_share=0.0), "generalize", True),
}
EDGES = {"edges": "true", "edges broken": "broken"}                                # cycle 7: relations between operations on top of counts
ARMS.update({k: (dict(tpl_share=0.0, macro_share=0.0), "ignore", True) for k in EDGES})
ARMS["counts tuned"] = (dict(tpl_share=0.0, macro_share=0.0), "ignore", True)            # prior weight chosen offline on positions 1-512 (cycle 8)
ARMS["generalize+counts tuned"] = (dict(ARMS["generalize+counts"][0]), ARMS["generalize+counts"][1], True)
ARMS["hindsight (privileged)"] = (dict(macro_share=0.0), "template", False)
CACHED = {"none", "exact", "template", "generalize", "hindsight (privileged)"}     # their base search does not depend on the learner's state


PRE = {"base": "", "rich": "rich_", "place": "place_"}                             # place: rich + counting and copying (p8_lang.py)


def rich_base():
    return Language()


def score(A, outs) -> bool:
    return A.preds is not None and all(p is not None and p.shape == o.shape and bool((p == o).all())
                                       for p, o in zip(A.preds, outs))


class Hindsight(Policy):
    """PRIVILEGED headroom diagnostic: writes only templates that the plain template arm later reused."""

    def __init__(self, good: set):
        super().__init__("template", "keep")
        self.good = good

    def on_success(self, S, A, ctx):
        return "template" if abstract(A.expr)[0] in self.good else "ignore"


def run_arm(job):
    order, arm, B, ck, lang = job
    out = P8 / "stream" / f"{PRE[lang]}{order}_{arm}_B{B}.jsonl"
    if out.exists() and sum(1 for _ in out.open()) == 1071:
        return str(out)
    S = TaskStore()
    ids = Stream(order, S).tids
    sc, act, cnt = ARMS[arm]
    L = StructureLearner(SolverConfig(**sc), Policy(act, "keep"), count_read=cnt,
                         lang=None if lang == "base" else rich_language, edge_read=EDGES.get(arm))
    if arm.endswith("counts tuned"):
        L.solver.count_a = 0.25
    if arm in CACHED and lang != "place":
        L.solver.cache = load_two_queues() if lang == "rich" else load_cache(lang, 5000 if B <= 5000 else 20000)
    elif lang != "base":
        L.solver.two_queues = (rich_base, substrate_language)
        L.solver.task_queue = place_language if lang == "place" else None
    if arm.startswith("hindsight"):
        with open(P8 / "stream" / f"{order}_template_B{B}.E1071.pkl", "rb") as g:      # written by this script
            L.policy = Hindsight({h.tree for h in pickle.load(g)["store"].items if h.hits > 0})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, tid in enumerate(ids, 1):
            t = S.task(tid, with_alt=True)
            t0 = time.process_time()
            A = L.solve(t, B, verify=True)
            L.observe(t, A)
            f.write(json.dumps({"pos": i, "verified": A.verified, "correct": score(A, S.test_outputs(tid)),
                                "source": A.source, "evals": A.evals, "spent": A.spent, "store": len(L.store),
                                "conflicts": len(A.conflicts), "cpu": round(time.process_time() - t0, 4)}) + "\n")
            f.flush()
            if i in ck:
                with open(out.with_suffix(f".E{i}.pkl"), "wb") as g:
                    pickle.dump({"store": L.store, "F": L.F, "progs": L.progs, "arm": arm}, g, protocol=4)
    return str(out)


def cmd_run(a):
    jobs = [(o, arm, B, (128, 512, 1071), a.lang) for B in map(int, a.B.split(",")) for arm in a.arms.split(",")
            for o in a.order.split(",")]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        for r in p.imap_unordered(run_arm, jobs):
            print("done", r, round(time.time() - t0), flush=True)
    cmd_report(a)


def rows_of(order, arm, B, lang="base"):
    p = P8 / "stream" / f"{PRE[lang]}{order}_{arm}_B{B}.jsonl"
    if not p.exists():
        return None
    r = [json.loads(l) for l in p.open()]
    return {x["pos"]: x for x in r} if len(r) == 1071 else None


def l1_rows(order, B):
    """L1 run end to end at the same per-task budget (its wake always spends the whole budget)."""
    p = C.WS / f"p8_{order}_B{B}" / "stream.jsonl"
    if not p.exists():
        return None
    r = [json.loads(l) for l in p.open()]
    return {x["pos"]: {"pos": x["pos"], "verified": x["in_corpus"], "correct": x["test_correct_selected"],
                       "evals": x["evals"], "cpu": x["cpu"], "source": "L1"} for x in r} if len(r) == 1071 else None


def cmd_report(a):
    out = {}
    for B in map(int, a.B.split(",")):
        for o in ("L1_main", "L1_shuf"):
            st = Stream(o)
            clus = {p: st.fam[p - 1] for p in range(1, 1072)}
            R = {arm: rows_of(o, arm, B, a.lang) for arm in ARMS}
            if a.lang == "base":
                R["L1 end to end"] = l1_rows(o, B)
            else:
                R.update({f"{k} (base language)": rows_of(o, k, B) for k in ("none", "template")})
            R = {k: v for k, v in R.items() if v}
            for arm, r in R.items():
                q = [sum(r[p]["verified"] for p in range(lo + 1, hi + 1)) for lo, hi in ((0, 268), (268, 536), (536, 804), (804, 1071))]
                out[f"{o}|B{B}|{arm}"] = s = {
                    "verified": sum(x["verified"] for x in r.values()), "correct": sum(x["correct"] for x in r.values()),
                    "by_quarter": q, "Mevals": round(sum(x["evals"] for x in r.values()) / 1e6, 3),
                    "cpu_s": round(sum(x["cpu"] for x in r.values())),
                    "via": {k: sum(x["verified"] and x["source"] == k for x in r.values()) for k in ("template", "macro", "base")},
                    "median_evals_verified": float(np.median([x["evals"] for x in r.values() if x["verified"]] or [0]))}
                s["verified_per_Meval"] = round(s["verified"] / max(1e-9, s["Mevals"]), 1)
                print(f"{o} B{B} {arm:20s}", s)
            for x, y in (("template", "none"), ("template", "exact"), ("template", "counts"), ("template+fragments", "template"),
                         ("template+counts", "template"), ("template+counts", "counts"), ("counts", "none"), ("hindsight (privileged)", "template"), ("generalize", "template"), ("generalize", "none"), ("generalize", "exact"), ("generalize", "counts"), ("generalize+counts", "counts"), ("generalize+counts", "generalize"),
                         ("template", "L1 end to end"), ("template+counts", "L1 end to end")):
                if x in R and y in R:
                    for m in ("verified", "correct"):
                        out[f"{o}|B{B}|{x} - {y}|{m}"] = p = paired({q: r[m] for q, r in R[x].items()}, {q: r[m] for q, r in R[y].items()}, clus)
                        print(f"   {m:8s} {x} - {y}: {C.fmt(p)}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"stream_structure{'' if a.lang == 'base' else '_' + a.lang}_B{a.B.replace(',', '_')}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--order", default="L1_main,L1_shuf")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--B", default="1000")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lang", default="base")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)
