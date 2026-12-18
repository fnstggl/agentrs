"""ConceptARC control arm 'swm': the UNCHANGED SWM learner (swm2.carc.ensemble.EnsembleCarcLearner), fresh vs
experienced (results/swm3/conceptarc/PREREG.md, arm `swm`). Adapted from experiments/swm3/cgw/run_cgw.py.

    run_swm.py stream --name N --half GA|GB [--resume]     learn=True over data.stream_order(half) (32 EXP tasks);
                                                           snapshots after 0,4,8,16,24 tasks and final-state.json
    run_swm.py test   --name N --state empty|<final-state.json> [--halves GA,GB] [--workers 6] [--resume]
                                                           frozen (learn=False, restore_on_reset=True; state sha256
                                                           checked before every instance) over the DEV tasks
    run_swm.py fake-check                                  plumbing with the scripted FakeLLM ($0)

One instance = one ConceptARC task with its test input 0, under the task's opaque key (never the concept-group name).
Demonstrations: the task's own train pairs, in file order; the learner may buy up to len(train) of them (refused
after). Attempt cap 3 (the official ConceptARC allowance): solved = correct within 3 submissions; first_correct = the
first submission was correct.

FEEDBACK (differs from the label-free arms): this is the learner's native Continual-ARC protocol, so after EVERY
submission it is told correct / incorrect. Within an instance a wrong verdict becomes a negative constraint and
triggers a repair; in the stream (learn=True) a confirmed answer is also stored as an example of its task. The
label-free arms (swm2.cl) never get this signal. Scoring itself uses the test output only as the verdict.

Settings: the F200 dict of run_cgw.py, claude-haiku-5-5 only, no escalation, ``_fallbacks=False``, every call through
``GuardedChat`` with ``common.BUDGET`` (group p4ca, group cap 20 USD; run ids ``p4ca_swm_<name>``). No new instance
starts once this arm's ledger spend reaches SWM_CA_STOP (5 USD). Any BudgetExceeded aborts the run.
Raw logs (task content) stay on the container: /home/user/carc/ca/swm_<name>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402

import data as D  # noqa: E402

OUT = Path("/home/user/carc/ca")
MODEL = "claude-haiku-5-5"
GROUP = "p4ca"
GROUP_CAP = 20.0
PREFIX = f"{GROUP}_swm"
F200 = dict(k=5, min_agree=3, max_calls=20, max_buy=5, first_demos=2, max_tokens=16000, posthoc_calls=10, parallel=5)
ATTEMPT_CAP = 3
TEST_INDEX = 0
SNAPS = {0, 4, 8, 16, 24}
STOP_USD = float(os.environ.get("SWM_CA_STOP", "5"))
COUNTERS = ("llm_calls", "learner_calls", "posthoc_calls", "prompt_tokens", "completion_tokens", "cost_usd",
            "sandbox_runs", "transfer_hits", "programs_verified", "fallback_submits", "helpers_admitted", "forced",
            "truncated", "llm_errors")


class SpendStop(RuntimeError):
    """This arm's ledger spend reached the stop line: no new instance starts."""


def sha(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def run_dir(name: str) -> Path:
    return OUT / f"swm_{name}"


def arm_spend() -> float:
    """USD in the session ledger of every run id starting with ``p4ca_swm`` (only those lines are parsed)."""
    tot, pre = 0.0, PREFIX.encode()
    with common.BUDGET.ledger.open("rb") as f:
        for line in f:
            if pre in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if str(r.get("run_id", "")).startswith(PREFIX):
                    tot += float(r.get("cost_usd") or 0.0)
    return tot


def check_stop(fake: bool) -> None:
    if fake:
        return
    s = arm_spend()
    if s >= STOP_USD:
        raise SpendStop(f"arm spend ${s:.4f} reached the stop line ${STOP_USD:.2f}")


def make_inner(name: str, cap: float):
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat(MODEL, run_id=f"{PREFIX}_{name}", run_cap_usd=cap, timeout_s=900.0)
    inner._fallbacks = False
    return inner


def guard(inner, log_path: Path):
    from swm2.carc.budget import GuardedChat
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return GuardedChat(inner, common.BUDGET, log_path, group=GROUP, group_cap=GROUP_CAP)


def learner(llm, *, state, learn: bool):
    from swm2.carc.ensemble import EnsembleCarcLearner
    return EnsembleCarcLearner(llm, learn=learn, learn_knowledge=learn, state=state, restore_on_reset=not learn, **F200)


_FH: dict = {}
_FH_LOCK = threading.Lock()


def _handle(path: Path):
    """One append handle and lock per file, shared by every learner (thread) that writes to it."""
    with _FH_LOCK:
        if str(path) not in _FH:
            _FH[str(path)] = (path.open("a"), threading.Lock())
        return _FH[str(path)]


def attach_trace(L, path: Path) -> dict:
    """Every end-of-instance event of the learner goes to ``path``; the last one is kept in the returned holder."""
    holder: dict = {}
    fh, lock = _handle(path)

    def log(ev):
        holder["ev"] = ev
        with lock:
            fh.write(json.dumps(ev) + "\n")
            fh.flush()
    L._log = log
    return holder


def play(L, task: dict, key: str, step: int, holder: dict) -> dict:
    """One instance: test input ``TEST_INDEX`` of ``task``; demonstrations = its train pairs in file order."""
    from continual_arc.env import DemosFeedback, GiveUp, RequestDemos, Submit, SubmitFeedback
    from continual_arc.tasks import Pair
    demos = task["train"]
    demo_cap = len(demos)
    tin, tout = task["test"][TEST_INDEX]
    n_d = wrong = 0
    verdicts: list[bool] = []
    c0 = {k: L.c[k] for k in COUNTERS}
    t0 = time.time()
    solved = gave_up = False
    holder.pop("ev", None)
    for _ in range(200):
        obs = NS(step=step, task_id=key, input=tin, demo_requests_used=n_d, demo_cap=demo_cap,
                 attempts_used=wrong, attempt_cap=ATTEMPT_CAP)
        act = L.act(obs)
        if isinstance(act, RequestDemos):
            if n_d >= demo_cap:
                L.observe(obs, act, DemosFeedback(pairs=[], refused=True, demo_requests_used=n_d))
                continue
            x, y = demos[n_d]
            n_d += 1
            L.observe(obs, act, DemosFeedback(pairs=[Pair(x, y)], refused=False, demo_requests_used=n_d))
        elif isinstance(act, Submit):
            ok = act.grid == tout
            verdicts.append(ok)
            wrong += 0 if ok else 1
            L.observe(obs, act, SubmitFeedback(correct=ok, valid=True, attempts_used=wrong, failed=wrong >= ATTEMPT_CAP))
            if ok or wrong >= ATTEMPT_CAP:
                solved = ok
                break
        elif isinstance(act, GiveUp):
            gave_up = True
            break
    c1 = {k: L.c[k] for k in COUNTERS}
    wall_solve = time.time() - t0
    L.end_round()                                  # learn=True: the only place the learner's state changes
    c2 = {k: L.c[k] for k in COUNTERS}
    ev = holder.get("ev") or {}
    tok = int(c1["prompt_tokens"] - c0["prompt_tokens"] + c1["completion_tokens"] - c0["completion_tokens"])
    return {"step": step, "key": key, "solved": solved, "first_correct": bool(verdicts and verdicts[0]),
            "n_submits": len(verdicts), "verdicts": verdicts, "gave_up": gave_up, "demos": n_d, "demo_cap": demo_cap,
            "wrong": wrong,
            # the instance itself (derivation calls; learn=False arms have nothing else)
            "calls": int(c1["llm_calls"] - c0["llm_calls"]), "usd": round(c1["cost_usd"] - c0["cost_usd"], 6),
            "prompt_tokens": int(c1["prompt_tokens"] - c0["prompt_tokens"]),
            "completion_tokens": int(c1["completion_tokens"] - c0["completion_tokens"]), "tokens": tok,
            "wall": round(wall_solve, 1),
            # end-of-round learning (stream only): post-hoc derivation and consolidation calls
            "learn_calls": int(c2["llm_calls"] - c1["llm_calls"] + c2["learner_calls"] - c1["learner_calls"]),
            "learn_usd": round(c2["cost_usd"] - c1["cost_usd"], 6),
            "wall_total": round(time.time() - t0, 1),
            "path": ev.get("path"), "waves": ev.get("waves"), "forced": ev.get("forced"),
            "live_at_open": ev.get("live_at_open"), "transfer": "transfer" in (ev.get("path") or []),
            "submit_kinds": [s.get("kind") for s in (ev.get("submits") or [])],
            "learn": {k: ev.get(k) for k in ("stored", "learned", "posthoc", "reuse", "error") if k in ev},
            "trace_calls": ev.get("calls")}


def meta_of(tid: str) -> dict:
    m = D.SPLIT["tasks"][tid]
    return {"tid": tid, "group": m["group"], "half": m["half"], "role": m["role"]}


def code() -> dict:
    return common.code_hashes(["experiments/swm3/conceptarc/run_swm.py", "experiments/swm3/conceptarc/data.py"])


def done_tids(p: Path) -> set[str]:
    if not p.exists():
        return set()
    return {json.loads(x)["tid"] for x in p.read_text().splitlines() if x.strip()}


# ---------------------------------------------------------------------------------------------------------- stream
def cmd_stream(a) -> None:
    from swm2.carc import budget as B
    order = D.stream_order(a.half)[:a.n]
    assert all(D.SPLIT["tasks"][t]["role"] == "EXP" and D.SPLIT["tasks"][t]["half"] == a.half for t in order)
    d = run_dir(a.name)
    d.mkdir(parents=True, exist_ok=True)
    snaps = d / "snapshots"
    snaps.mkdir(exist_ok=True)
    rp = d / "records.jsonl"
    if rp.exists() and rp.stat().st_size and not a.resume:
        raise SystemExit(f"{rp} exists: use --resume or another --name")
    if a.fake:
        from swm2.carc.learner import FakeLLM
        llm = FakeLLM()
    else:
        llm = guard(make_inner(a.name, a.cap), d / "calls.jsonl")
    L = learner(llm, state=None, learn=True)
    start = 0
    latest = snaps / "latest.json"
    if a.resume and latest.exists():
        st = json.loads(latest.read_text())
        L.restore({"stores": st["stores"], "counters": st["counters"]})
        start = int(st["next"])
        assert [json.loads(x)["tid"] for x in rp.read_text().splitlines() if x.strip()] == order[:start]
    holder = attach_trace(L, d / "trace.jsonl")
    recs = rp.open("a")
    t0 = time.time()
    for i in range(start, len(order)):
        tid = order[i]
        check_stop(a.fake)
        if i in SNAPS:
            (snaps / f"s{i:02d}.json").write_text(json.dumps({"tasks_played": i, "stores": L.stores.export(),
                                                              "counters": dict(L.c)}))
        B.CALL_CONTEXT.clear()
        B.CALL_CONTEXT["step"] = i
        r = {**meta_of(tid), **play(L, D.load(tid), D.key(tid), i, holder), "i": i, "mode": "stream", "half_run": a.half}
        recs.write(json.dumps(r) + "\n")
        recs.flush()
        latest.write_text(json.dumps({"next": i + 1, "stores": L.stores.export(), "counters": dict(L.c)}))
        print(json.dumps({k: r[k] for k in ("i", "tid", "solved", "first_correct", "calls", "learn_calls", "usd",
                                            "learn_usd", "wall")} | {"helpers": len(L.stores.state["knowledge"]["helpers"])}),
              flush=True)
    final = {"half": a.half, "n": len(order), "stores": L.stores.export(), "counters": dict(L.c)}
    (d / "final-state.json").write_text(json.dumps(final))
    (d / "meta.json").write_text(json.dumps({"mode": "stream", "half": a.half, "n": len(order), "order_keys": [D.key(t) for t in order],
                                             "state_sha256": sha(final["stores"]), "f200": F200,
                                             "attempt_cap": ATTEMPT_CAP, "test_index": TEST_INDEX,
                                             "demo_cap": "len(train)", "run_id": None if a.fake else f"{PREFIX}_{a.name}",
                                             "fake": a.fake, "wall_s": round(time.time() - t0),
                                             "counts": L.stores.counts(), "code": code()}, indent=1))
    print(json.dumps({"stores": L.stores.counts(), "usd": round(L.c["cost_usd"], 4)}), flush=True)


# ---------------------------------------------------------------------------------------------------------- test
def cmd_test(a) -> None:
    from swm2.carc import budget as B
    from swm2.carc.stores import CarcStores
    halves = a.halves.split(",")
    tids = [t for h in halves for t in D.ids("DEV", h)]
    if a.tids:
        tids = [t for t in tids if t in a.tids.split(",")]
    assert all(D.SPLIT["tasks"][t]["role"] == "DEV" for t in tids)
    state = None if a.state == "empty" else json.loads(Path(a.state).read_text())["stores"]
    frozen = json.dumps(state) if state is not None else None
    want = sha(CarcStores(state).state)
    d = run_dir(a.name)
    d.mkdir(parents=True, exist_ok=True)
    rp = d / "records.jsonl"
    have = done_tids(rp)
    if have and not a.resume:
        raise SystemExit(f"{rp} exists: use --resume or another --name")
    todo = [(i, t) for i, t in enumerate(tids) if t not in have]
    inner = None if a.fake else make_inner(a.name, a.cap)
    B.CALL_CONTEXT.clear()                         # parallel instances: per-instance call logs instead
    lock = threading.Lock()
    stop = threading.Event()
    recs = rp.open("a")
    trace = d / "trace.jsonl"

    def one(job):
        i, tid = job
        if stop.is_set():
            return None
        try:
            check_stop(a.fake)
            if a.fake:
                from swm2.carc.learner import FakeLLM
                llm = FakeLLM()
            else:
                llm = guard(inner, d / "calls" / f"{tid}.jsonl")
            L = learner(llm, state=json.loads(frozen) if frozen is not None else None, learn=False)
            L.reset()
            assert sha(L.stores.state) == want, "state isolation broken"
            holder = attach_trace(L, trace)
            r = {**meta_of(tid), **play(L, D.load(tid), D.key(tid), i, holder), "mode": "test", "state": a.state,
                 "state_sha256": want}
            assert sha(L.stores.state) == want, "frozen state changed"
        except BaseException:
            stop.set()
            raise
        with lock:
            recs.write(json.dumps(r) + "\n")
            recs.flush()
            print(json.dumps({k: r[k] for k in ("tid", "solved", "first_correct", "calls", "usd", "wall")}), flush=True)
        return r
    t0 = time.time()
    errs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for f in futs:
            try:
                f.result()
            except BaseException as e:  # noqa: BLE001
                errs.append(f"{type(e).__name__}: {str(e)[:200]}")
    meta = {"mode": "test", "state": a.state, "state_sha256": want, "halves": halves, "n_tasks": len(tids),
            "done": len(done_tids(rp)), "workers": a.workers, "f200": F200, "attempt_cap": ATTEMPT_CAP,
            "test_index": TEST_INDEX, "demo_cap": "len(train)", "run_id": None if a.fake else f"{PREFIX}_{a.name}",
            "fake": a.fake, "errors": errs, "wall_s": round(time.time() - t0), "code": code()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    if errs:
        raise SystemExit("aborted: " + " | ".join(errs[:3]))


# ---------------------------------------------------------------------------------------------------------- fake
def cmd_fake_check(a) -> None:
    """$0 plumbing: (1) a synthetic identity task the FakeLLM's program solves (solved path, first_correct, learning
    store); (2) a 3-task stream and frozen tests from empty and from its final state on 4 DEV tasks."""
    from swm2.carc.learner import FakeLLM
    s0 = arm_spend()
    # (1) synthetic task, not ConceptARC
    L = learner(FakeLLM(), state=None, learn=True)
    holder = attach_trace(L, Path(os.devnull))
    g = [[1, 0, 2], [0, 3, 0]]
    task = {"train": [[g, g], [[[5]], [[5]]], [[[1, 2]], [[1, 2]]]], "test": [[[[7, 7], [0, 1]], [[7, 7], [0, 1]]]]}
    r = play(L, task, "tsynthetic", 0, holder)
    assert r["solved"] and r["first_correct"] and r["n_submits"] == 1 and r["demos"] <= 3, r
    assert L.stores.counts()["skills_ok"] == 1, L.stores.counts()
    task_bad = {"train": task["train"], "test": [[g, [[9]]]]}           # unsolvable: 3 attempts at most
    r2 = play(L, task_bad, "tsynthetic2", 1, holder)
    assert not r2["solved"] and r2["n_submits"] <= ATTEMPT_CAP, r2
    print("synthetic ok", {k: r[k] for k in ("solved", "first_correct", "demos", "calls", "path")},
          {k: r2[k] for k in ("solved", "n_submits", "demos", "calls", "gave_up")}, flush=True)
    # (2) the real drivers on ConceptARC, FakeLLM
    for n in ("fake_stream", "fake_test_empty", "fake_test_exp"):
        if run_dir(n).exists():
            shutil.rmtree(run_dir(n))
    cmd_stream(NS(name="fake_stream", half="GA", n=3, fake=True, cap=0.0, resume=False))
    st = run_dir("fake_stream") / "final-state.json"
    tids = ",".join(D.ids("DEV", "GA")[:2] + D.ids("DEV", "GB")[:2])
    for n, s in (("fake_test_empty", "empty"), ("fake_test_exp", str(st))):
        cmd_test(NS(name=n, state=s, halves="GA,GB", tids=tids, workers=2, fake=True, cap=0.0, resume=False))
        rows = [json.loads(x) for x in (run_dir(n) / "records.jsonl").read_text().splitlines()]
        assert len(rows) == 4 and all(r["n_submits"] <= ATTEMPT_CAP and r["demos"] <= r["demo_cap"] for r in rows)
        assert all(r["usd"] == 0 for r in rows)
    rows = [json.loads(x) for x in (run_dir("fake_stream") / "records.jsonl").read_text().splitlines()]
    assert [r["tid"] for r in rows] == D.stream_order("GA")[:3]
    assert arm_spend() == s0, "the fake check booked spend"
    print("fake-check ok: stream 3, tests 2x4, arm spend unchanged", round(s0, 4), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("stream", "test"):
        q = sub.add_parser(n)
        q.add_argument("--name", required=True)
        q.add_argument("--cap", type=float, default=2.5, help="per-run USD cap of the client (run id p4ca_swm_<name>)")
        q.add_argument("--fake", action="store_true")
        q.add_argument("--resume", action="store_true")
        if n == "stream":
            q.add_argument("--half", required=True, choices=["GA", "GB"])
            q.add_argument("--n", type=int, default=32)
        else:
            q.add_argument("--state", required=True)
            q.add_argument("--halves", default="GA,GB")
            q.add_argument("--tids", default="")
            q.add_argument("--workers", type=int, default=6)
    sub.add_parser("fake-check")
    a = p.parse_args()
    {"stream": cmd_stream, "test": cmd_test, "fake-check": cmd_fake_check}[a.cmd](a)


if __name__ == "__main__":
    main()
