"""ConceptARC driver for the continual library learner (swm2.cl) and its controls.

    run_ca.py stream --name N --half GA|GB [--n 32] [--cfg JSON] [--state S]   online: acquire each EXP task, score
                     it (prequential), learn from it (label-free); snapshots after 0,4,8,16,32 tasks
    run_ca.py eval   --name N --state empty|<snapshot.json> --role DEV [--halves GA,GB] [--tests 0,1,2]
                     [--cfg JSON] [--lib L.json] [--rep r] [--workers 6] [--online]
                     frozen (default): every task from the SAME state (learn=False; state digest checked);
                     --online: one agent learns across the tasks in order (local learning)
    run_ca.py fake   plumbing with a scripted model ($0)

The learner gets demonstrations and test INPUTS only, under an opaque key (no concept-group name). Scoring uses the
test outputs after the fact: per test input, top-1 and any-of-3 (the official ARC/ConceptARC allowance).
Model: claude-haiku-5-5 only, through the session's guarded client (group p4ca; hard session cap).
Raw records (task content) stay on the container: /home/user/carc/ca/<name>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402

import data as D  # noqa: E402
from swm2.cl import ContinualAgent  # noqa: E402

OUT = Path("/home/user/carc/ca")
MODEL = "claude-haiku-5-5"
GROUP = "p4ca"


def make_chat(name: str, fake: bool = False):
    if fake:
        sys.path.insert(0, str(common.TRACK / "tests" / "swm2" / "cl"))
        from test_cl import Scripted
        return Scripted()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat(MODEL, run_id=f"{GROUP}_{name}", run_cap_usd=float(os.environ.get("CA_RUN_CAP", "6")),
                          timeout_s=900.0)
    inner._fallbacks = False
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    g = GuardedChat(inner, common.BUDGET, d / "calls.jsonl", group=GROUP,
                    group_cap=float(os.environ.get("CA_CAP", "20")))

    def chat(msgs, max_tokens=12000):
        purpose = "ca_abstract" if "LIBRARY of reusable" in msgs[0]["content"] else "ca_solve"
        res = g.chat(msgs, purpose=purpose, max_tokens=max_tokens)
        if getattr(res, "model", None) not in (None, MODEL) and MODEL not in str(getattr(res, "model", "")):
            raise RuntimeError("model mismatch")
        return res
    return chat


def score(rec: dict, truths: list) -> dict:
    preds = rec.get("preds") or [[] for _ in truths]
    top1 = [bool(p) and p[0] == t for p, t in zip(preds, truths)]
    any3 = [t in p[:3] for p, t in zip(preds, truths)]
    return {"top1": top1, "any3": any3, "solved": all(any3), "first": all(top1)}


def slim(rec: dict, tid: str, sc: dict, lr: dict | None = None) -> dict:
    m = D.SPLIT["tasks"][tid]
    keep = {k: rec.get(k) for k in ("key", "step", "path", "verified", "calls", "usd", "tin", "tout", "wall", "lib_size",
                                    "rounds", "n_tried", "n_verified", "near", "used", "shown", "toks", "search")}
    keep.update(tid=tid, group=m["group"], half=m["half"], role=m["role"], **sc)
    if lr is not None:
        keep["learn"] = {k: lr.get(k) for k in ("calls", "usd", "abstract_ok", "admitted", "credited")}
    return keep


def cmd_stream(a) -> None:
    order = D.stream_order(a.half)[:a.n]
    state = json.loads(Path(a.state).read_text()) if a.state else None
    chat = make_chat(a.name, a.fake)
    ag = ContinualAgent(chat, state=state, learn=True, cfg=json.loads(a.cfg or "{}"))
    d = OUT / a.name
    (d / "snapshots").mkdir(parents=True, exist_ok=True)
    full = (d / "full.jsonl").open("a")
    recs = (d / "records.jsonl").open("a")
    snaps = {0, 4, 8, 16, 24, 32}
    for i, tid in enumerate(order):
        if i in snaps:
            (d / "snapshots" / f"s{i:02d}.json").write_text(json.dumps(ag.state()))
        t = D.load(tid)
        pairs, tests, truths = t["train"], [x for x, _ in t["test"]], [y for _, y in t["test"]]
        rec = ag.acquire(D.key(tid), pairs, tests)
        sc = score(rec, truths)
        lr = ag.learn(rec, pairs, tests)
        full.write(json.dumps({"rec": {k: v for k, v in rec.items() if k not in ("cands", "preds")}, "learn": lr}) + "\n")
        full.flush()
        r = slim(rec, tid, sc, lr)
        r["i"] = i
        recs.write(json.dumps(r) + "\n")
        recs.flush()
        print(json.dumps({k: r[k] for k in ("i", "group", "path", "calls", "solved", "lib_size")} |
                         {"adm": len((lr or {}).get("admitted") or [])}), flush=True)
    (d / "snapshots" / f"s{len(order):02d}.json").write_text(json.dumps(ag.state()))


def cmd_eval(a) -> None:
    halves = a.halves.split(",")
    tids = [t for h in halves for t in D.ids(a.role, h)]
    if a.tids:
        tids = [t for t in tids if t in a.tids.split(",")]
    tests_idx = [int(x) for x in a.tests.split(",")]
    state = None if a.state == "empty" else json.loads(Path(a.state).read_text())
    if a.lib:
        state = dict(state or {})
        state["library"] = json.loads(Path(a.lib).read_text())
    chat = make_chat(a.name, a.fake)
    cfg = json.loads(a.cfg or "{}")
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    recs = (d / "records.jsonl").open("a")
    full = (d / "full.jsonl").open("a")
    lock = threading.Lock()
    want = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()

    def one(tid: str, ag: ContinualAgent | None = None) -> dict:
        t = D.load(tid)
        pairs = t["train"]
        tests, truths = [t["test"][i][0] for i in tests_idx], [t["test"][i][1] for i in tests_idx]
        own = ag is None
        if own:
            assert hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest() == want
            ag = ContinualAgent(chat, state=json.loads(json.dumps(state)) if state else None, learn=False, cfg=cfg)
        rec = ag.acquire(D.key(tid), pairs, tests)
        lr = None if own else ag.learn(rec, pairs, tests)
        r = slim(rec, tid, score(rec, truths), lr)
        r.update(rep=a.rep, state=a.state, lib=a.lib, cfg=cfg, tests=tests_idx, online=not own)
        with lock:
            recs.write(json.dumps(r) + "\n")
            recs.flush()
            full.write(json.dumps({"tid": tid, "rep": a.rep, "rec": {k: v for k, v in rec.items() if k != "cands"},
                                   "learn": lr}) + "\n")
            full.flush()
            print(json.dumps({k: r[k] for k in ("tid", "path", "calls", "solved", "first")}), flush=True)
        return r
    t0 = time.time()
    if a.online:
        ag = ContinualAgent(chat, state=state, learn=True, cfg=cfg)
        for tid in tids:
            one(tid, ag)
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(one, tids))
    (d / "meta.json").write_text(json.dumps({"state": a.state, "state_sha256": want, "lib": a.lib, "role": a.role,
                                             "halves": halves, "tests": tests_idx, "cfg": cfg, "rep": a.rep,
                                             "online": a.online, "wall_s": round(time.time() - t0),
                                             "code": common.code_hashes(["src/swm2/cl/agent.py", "src/swm2/cl/solve.py",
                                                                         "src/swm2/cl/learn.py", "src/swm2/cl/library.py",
                                                                         "src/swm2/cl/features.py",
                                                                         "experiments/swm3/conceptarc/run_ca.py",
                                                                         "experiments/swm3/conceptarc/data.py"])}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stream")
    s.add_argument("--name", required=True)
    s.add_argument("--half", required=True)
    s.add_argument("--n", type=int, default=32)
    s.add_argument("--cfg", default="")
    s.add_argument("--state", default="")
    s.add_argument("--fake", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--name", required=True)
    e.add_argument("--state", required=True)
    e.add_argument("--role", default="DEV")
    e.add_argument("--halves", default="GA,GB")
    e.add_argument("--tests", default="0,1,2")
    e.add_argument("--tids", default="")
    e.add_argument("--cfg", default="")
    e.add_argument("--lib", default="")
    e.add_argument("--rep", type=int, default=0)
    e.add_argument("--workers", type=int, default=6)
    e.add_argument("--online", action="store_true")
    e.add_argument("--fake", action="store_true")
    a = p.parse_args()
    if a.cmd == "eval" and a.role == "FINAL" and os.environ.get("CONCEPTARC_UNSEAL") != "final-run":
        raise SystemExit("FINAL is sealed")
    {"stream": cmd_stream, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
