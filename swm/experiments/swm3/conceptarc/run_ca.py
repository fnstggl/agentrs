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
    if os.environ.get("CA_EFFORT"):
        inner.effort = os.environ["CA_EFFORT"]  # same model, output_config.effort (default medium)
    if os.environ.get("CA_THINKING") == "0":
        inner.thinking = False  # same model, extended thinking disabled (the cheap tier)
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


ASSIST_INTRO = ("Here are puzzles you solved earlier, each with one example pair and your verified program. They are "
                "DIFFERENT puzzles; their rules may or may not be related to the one you must solve now.")


def assist_context(tid: str, mode: str, n: int = 3) -> str:
    """ASSISTED arm (uses the experimenter's concept labels to choose context; not autonomous): verified programs of
    EXP tasks of the SAME concept group ("same") or of one fixed OTHER group ("other"), from the v1 stream of the
    half that experienced them."""
    import random
    m = D.SPLIT["tasks"][tid]
    if mode == "same":
        grp = m["group"]
    else:
        others = sorted(g for g in D.GROUPS if g != m["group"])
        grp = random.Random(f"assist:{tid}").choice(others)
    half = next(x["half"] for x in D.SPLIT["tasks"].values() if x["group"] == grp)
    progs = {}
    for line in (OUT / f"stream_{half}" / "full.jsonl").read_text().splitlines():
        r = json.loads(line)["rec"]
        if r.get("verified") and r.get("program"):
            progs[r["key"]] = r["program"]
    pick = [t for t in D.ids("EXP") if D.SPLIT["tasks"][t]["group"] == grp and D.key(t) in progs][:n]
    from swm2.cl.solve import render, shape
    parts = []
    for i, t in enumerate(pick):
        x, y = D.load(t)["train"][0]
        prog = "\n".join(progs[D.key(t)].splitlines()[:60])
        parts.append(f"Earlier puzzle {i + 1}: example input ({shape(x)}):\n{render(x)}\nexample output ({shape(y)}):\n"
                     f"{render(y)}\nverified program:\n```python\n{prog}\n```")
    return ASSIST_INTRO + "\n\n" + "\n\n".join(parts) if parts else ""


def cmd_eval(a) -> None:
    halves = a.halves.split(",")
    if a.role == "ALL":  # the official protocol: every corpus task, in one fixed seeded order
        import random
        tids = sorted(D.SPLIT["tasks"])
        random.Random(f"{D.SEED}:official-order").shuffle(tids)
    else:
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

    def one(tid: str, ag: ContinualAgent | None = None, pos: int = -1, defer: bool = False):
        t = D.load(tid)
        pairs = t["train"]
        tests, truths = [t["test"][i][0] for i in tests_idx], [t["test"][i][1] for i in tests_idx]
        own = ag is None
        if own:
            assert hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest() == want
            ag = ContinualAgent(chat, state=json.loads(json.dumps(state)) if state else None, learn=False, cfg=cfg)
        if a.assist:
            ag.context = assist_context(tid, a.assist)
        rec = ag.acquire(D.key(tid), pairs, tests)
        lr = None if (own or defer) else ag.learn(rec, pairs, tests)
        r = slim(rec, tid, score(rec, truths), lr)
        r.update(rep=a.rep, state=a.state, lib=a.lib, cfg=cfg, tests=tests_idx, online=not own, assist=a.assist,
                 pos=pos, bank=len(ag.bank))
        with lock:
            recs.write(json.dumps(r) + "\n")
            recs.flush()
            full.write(json.dumps({"tid": tid, "rep": a.rep, "rec": {k: v for k, v in rec.items() if k != "cands"},
                                   "learn": lr}) + "\n")
            full.flush()
            print(json.dumps({k: r[k] for k in ("tid", "path", "calls", "solved", "first")}), flush=True)
        return (rec, pairs, tests) if defer else r
    t0 = time.time()
    if a.online:
        # online, prequential: every task is scored BEFORE the agent learns from it. With --batch B, B tasks are
        # attempted in parallel from the same state, then learned from in order.
        ag = ContinualAgent(chat, state=state, learn=True, cfg=cfg)
        for s in range(0, len(tids), max(1, a.batch)):
            chunk = tids[s:s + max(1, a.batch)]
            with ThreadPoolExecutor(max_workers=len(chunk)) as ex:
                got = list(ex.map(lambda it: one(it[1], ag, s + it[0], defer=True), enumerate(chunk)))
            ag.learn_batch(got)
            (d / "state_latest.json").write_text(json.dumps({"done": s + len(chunk), "state": ag.state()}))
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


def cmd_consolidate(a) -> None:
    """Replay a stream's experienced tasks to calibrate trust in zero-call solutions ($0)."""
    state = json.loads(Path(a.state).read_text())
    ag = ContinualAgent(None, state=state, learn=True, cfg=json.loads(a.cfg or "{}"))
    items = []
    for tid in D.stream_order(a.half)[:a.n]:
        t = D.load(tid)
        items.append((D.key(tid), t["train"], [x for x, _ in t["test"]]))
    rep = ag.calibrate(items)
    Path(a.out).write_text(json.dumps(ag.state()))
    print(json.dumps(rep))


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
    e.add_argument("--batch", type=int, default=1)
    e.add_argument("--assist", default="", help="same|other: ASSISTED context arm (experimenter labels)")
    e.add_argument("--fake", action="store_true")
    c = sub.add_parser("consolidate")
    c.add_argument("--state", required=True)
    c.add_argument("--half", required=True)
    c.add_argument("--n", type=int, default=32)
    c.add_argument("--out", required=True)
    c.add_argument("--cfg", default="")
    a = p.parse_args()
    if a.cmd == "eval" and a.role in ("FINAL", "ALL") and os.environ.get("CONCEPTARC_UNSEAL") != "final-run":
        raise SystemExit("FINAL is sealed")
    {"stream": cmd_stream, "eval": cmd_eval, "consolidate": cmd_consolidate}[a.cmd](a)


if __name__ == "__main__":
    main()
