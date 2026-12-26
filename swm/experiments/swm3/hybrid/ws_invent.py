"""Wake-sleep learner with LLM-proposed primitives (representation growth), driver = TRUSTED TEACHER process.

Two processes (see swm2/ws/invent.py, swm2/ws/teacher.py, results/swm3/hybrid/INVENTION.md):
  * this driver (trusted, has network/API access): writes the learner's inputs (demo pairs, test INPUTS, alternative
    support sets of EXPERIENCE tasks; opaque uids only), starts the sandboxed learner, answers its invention
    requests (prompt from TRAIN pairs of the requested failed experience tasks, looked up in the trusted task
    store; model reply handled as text), and scores predictions from digests. It never executes, imports, evals,
    compiles or unpickles anything written by the model or by a sandboxed process; it reads only JSON that it
    validates by schema.
  * the sandboxed learner (swm2.ws.invent_box inside swm2.sandbox: no network, no secrets, read-only file system
    except the run's box directory): every program execution (wakes, gate, compression, dreams, evaluation).

    python ws_invent.py stream --run inv_smoke --n 128 --budget 20000 --sleep-every 16 --invent-every 32 \
        --ckpts 0,8,16,32,64,128 --workers 3 --code-rev 35172d19 --max-usd 1.5
    python ws_invent.py stream --run inv_smoke --resume ...       (continue after an interruption)
    python ws_invent.py eval --run inv_smoke --ckpts 128 --splits EVAL_B,EVAL_C --budgets 5000 --workers 3
    python ws_invent.py report --run inv_smoke --n 128

Model: claude-haiku-5-5 only, through the session's guarded client (group p5inv, cap INV_CAP, default $3).
Run directories (task content, raw replies, sources, pickles) stay on the container: /home/user/carc/ws_inv/<run>/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))

from swm2.sandbox.runner import Limits, SandboxSpec, run as sbx_run, unavailable_reason  # noqa: E402
from swm2.ws.data import TaskStore, opaque  # noqa: E402
from swm2.ws.grid import gkey  # noqa: E402
from swm2.ws import teacher as T  # noqa: E402

WSI = Path("/home/user/carc/ws_inv")
MAIN = Path("/home/user/carc/ws/main")
RES = TRACK / "results" / "swm3" / "hybrid"
VENV = "/home/user/carc/venv"
MODEL = "claude-haiku-5-5"
GROUP = "p5inv"
EXIT_REQUEST = 10
FORBIDDEN_SPLITS = {"VAL_B", "VAL_C"}
SANDBOX_CODE = ("__init__.py",)                        # of swm2/
NEVER_IN_SANDBOX = {"teacher.py"}                      # the trusted teacher is not needed (nor visible) in the box
NEW_MODULES = {"invent.py", "invent_box.py"}           # always taken from the working tree


# ----------------------------------------------------------------------------------------------- paths / code


def paths(run: str) -> dict:
    r = WSI / run
    return {"run": r, "box": r / "box", "trusted": r / "trusted", "inputs": r / "inputs", "code": r / "code"}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def snapshot_code(dst: Path, rev: str | None) -> dict:
    """Copy swm2/__init__.py and swm2/ws/*.py (minus the teacher) into dst. With `rev`, existing modules are taken
    from that git revision (so a run can use exactly the code of an earlier run); the invention modules always come
    from the working tree."""
    src = TRACK / "src" / "swm2"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "swm2" / "ws").mkdir(parents=True)

    def from_rev(rel: str) -> bytes | None:
        if not rev:
            return None
        r = subprocess.run(["git", "-C", str(TRACK), "show", f"{rev}:swm/src/swm2/{rel}"], capture_output=True)
        return r.stdout if r.returncode == 0 else None
    out = {}
    for rel in ["__init__.py"] + [f"ws/{p.name}" for p in sorted((src / "ws").glob("*.py"))
                                  if p.name not in NEVER_IN_SANDBOX]:
        data = None if rel.split("/")[-1] in NEW_MODULES else from_rev(rel)
        data = data if data is not None else (src / rel).read_bytes()
        (dst / "swm2" / rel).write_bytes(data)
        out[rel] = hashlib.sha256(data).hexdigest()[:16]
    return out


def box_spec(P: dict, argv: list, ro_files: list, wall_s: float) -> SandboxSpec:
    code = str(P["code"])
    boot = (f"import sys; sys.path.insert(0, {code!r}); "
            "from swm2.ws.invent_box import main; main()")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(P["box"]), "LANG": "C.UTF-8", "TMPDIR": "/tmp",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return SandboxSpec(argv=[f"{VENV}/bin/python", "-I", "-c", boot, *argv], workdir=str(P["box"]),
                       readonly=[VENV, "/usr/local", code, *[str(f) for f in ro_files]], env=env, seccomp="skill",
                       limits=Limits(wall_s=wall_s, cpu_s=6 * 3600, mem_mb=12000, pids=128, nproc=64,
                                     fsize_mb=2048, nofile=512, tmp_mb=256, strict=False))


def run_box(P, argv, ro_files, wall_s) -> int:
    reason = unavailable_reason()
    if reason:
        raise SystemExit(f"sandbox unavailable ({reason}); refusing to run proposed code outside it")
    res = sbx_run(box_spec(P, argv, ro_files, wall_s), capture=False, timeout=wall_s + 120)
    return res.returncode


# ----------------------------------------------------------------------------------------------- inputs


def task_json(S: TaskStore, tid: str, with_alt: bool) -> dict:
    """What the sandboxed learner may see: demo pairs, test INPUTS, alternative supports (experience only)."""
    r = S._raw[tid]
    d = {"uid": opaque(tid), "train": [[i, o] for i, o in r["train"]], "test_in": [i for i, _ in r["test"]]}
    if with_alt:
        d["alt"] = S._alt.get(tid, [])
    return d


def experience_ids(S: TaskStore, n: int, shuffle: bool) -> list:
    """The stream order: ws_split.json EXPERIENCE order, or exactly ws_run.py's fixed shuffle."""
    ids = list(S.split["EXPERIENCE"])
    if shuffle:
        import random
        sys.path.insert(0, str(HERE))
        from ws_run import SHUFFLE_SEED
        random.Random(SHUFFLE_SEED).shuffle(ids)
    return ids[:n]


def run_order(P: dict, S: TaskStore, n: int) -> list:
    man = load_json(P["trusted"] / "manifest.json", {})
    return experience_ids(S, n, bool((man.get("args") or {}).get("shuffle_experience")))


def write_inputs(path: Path, S: TaskStore, tids: list, with_alt: bool) -> None:
    if path.exists():
        return
    path.write_text(json.dumps({"tasks": [task_json(S, t, with_alt) for t in tids]}))


# ----------------------------------------------------------------------------------------------- model client


def make_chat(run: str, P: dict, fake=None):
    """The guarded client (same pattern as conceptarc/run_ca.py make_chat). `fake`: a callable for tests."""
    if fake is not None:
        return fake
    sys.path.insert(0, str(TRACK / "experiments" / "swm3" / "transfer"))
    import common  # noqa: E402  (sets the session ledger; copies the API key env var without printing it)
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    cap = float(os.environ.get("INV_CAP", "3.0"))
    inner = AnthropicChat(MODEL, run_id=f"{GROUP}_{run}", run_cap_usd=cap, timeout_s=600.0)
    inner._fallbacks = False
    inner.effort = os.environ.get("INV_EFFORT", "medium")
    g = GuardedChat(inner, common.BUDGET, P["trusted"] / "calls.jsonl", group=GROUP, group_cap=cap)
    max_tokens = int(os.environ.get("INV_MAX_TOKENS", "8000"))

    def chat(msgs):
        res = g.chat(msgs, purpose="p5inv_propose", max_tokens=max_tokens)
        if MODEL not in str(getattr(res, "raw", {}).get("model", "")):
            raise RuntimeError("model mismatch")       # GuardedChat raises ModelMismatch first; belt and braces
        return res
    chat.budget = common.BUDGET
    return chat


# ----------------------------------------------------------------------------------------------- trusted records


def load_json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def save_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def ingest_verdicts(P: dict) -> None:
    """Merge validated sandbox verdicts into the trusted proposal records."""
    recs = load_json(P["trusted"] / "proposals.json", {})
    st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
    for R in range(st["ingested"] + 1, st["answered"] + 1):
        f = P["box"] / f"verdicts_{R}.json"
        if not f.exists():
            break
        pids = {p for p, r in recs.items() if r["round"] == R}
        try:
            vs = T.validate_verdicts(json.loads(f.read_text()), R, pids)
        except (ValueError, T.SchemaError) as e:
            raise SystemExit(f"verdicts of round {R} failed validation: {e}")
        for v in vs:
            recs[v["pid"]].update({k: v[k] for k in v if k != "pid"})
        st["ingested"] = R
    save_json(P["trusted"] / "proposals.json", recs)
    save_json(P["trusted"] / "state.json", st)


def ingest_probation(P: dict) -> None:
    """Merge validated probation-pool events (written by the sandbox before each round's request)."""
    recs = load_json(P["trusted"] / "proposals.json", {})
    st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
    done = set(st.get("prob_ingested", []))
    for f in sorted(P["box"].glob("probation_*.json")):
        R = int(f.stem.split("_")[1])
        if R in done:
            continue
        try:
            d = T.validate_probation(json.loads(f.read_text()), R, set(recs))
        except (ValueError, T.SchemaError) as e:
            raise SystemExit(f"probation events of round {R} failed validation: {e}")
        for e in d["events"]:
            r = recs[e["pid"]]
            r.setdefault("probation_checks", []).append({"round": R, "E": d["E"], **{k: e.get(k) for k in (
                "checked", "hits", "verified", "verdict", "cpu")}})
            if e["verdict"] == "adopted":
                r.update(verdict="adopted", name=e["name"], via="probation", adopted_round=R, adopted_E=d["E"])
        st.setdefault("probation_pool", {})[str(R)] = d["pool"]
        done.add(R)
    st["prob_ingested"] = sorted(done)
    save_json(P["trusted"] / "proposals.json", recs)
    save_json(P["trusted"] / "state.json", st)


def _parallel(fn, jobs, threads=4):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(threads, len(jobs) or 1))) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        return [f.result() for f in futs]


def answer_request(P: dict, R: int, S: TaskStore, allowed: dict, uid2tid: dict, chat, a) -> None:
    """One invention round on the trusted side (v2): prompt per cluster (stated instantiation per task), then up to
    a.repair_turns repair turns driven by SANDBOX-computed execution feedback on TRAIN inputs (validated grids,
    fixed error tokens and counts only). The best version per conversation is sent to the gate."""
    req = T.validate_request(json.loads((P["box"] / f"req_{R}.json").read_text()), allowed, R)
    ingest_probation(P)
    recs = load_json(P["trusted"] / "proposals.json", {})
    adopted = [{"name": r["name"], "args": r["args"], "ret": r["ret"], "doc": r["doc"]}
               for r in sorted(recs.values(), key=lambda r: r["name"] or "") if r.get("verdict") == "adopted"]
    rejected = [{"args": r["args"], "ret": r["ret"], "doc": r["doc"], "reason": r["reason"]}
                for r in sorted(recs.values(), key=lambda r: (r["round"], r["pid"]))
                if r.get("verdict") == "rejected" and r.get("status") == "ok"
                and not str(r.get("reason", "")).startswith(("duplicate", "teacher"))][-a.show_rejected:]
    convs = {}
    for cid, uids in req["clusters"]:
        tasks = [[[i, o] for i, o in S._raw[uid2tid[u]]["train"]] for u in uids]     # TRAIN pairs only
        for t in tasks:
            for i, o in t:
                T.validate_grid(i)
                T.validate_grid(o)
        tried = {}
        for k, u in enumerate(uids):
            tried[k] = [{"args": r["args"], "ret": r["ret"], "doc": r["doc"],
                         "reason": r.get("reason") if r.get("verdict") != "probation" else "probation"}
                        for r in sorted(recs.values(), key=lambda r: (r["round"], r["pid"]))
                        if u in (r.get("cluster_uids") or []) and r.get("status") == "ok"
                        and r.get("verdict") in ("rejected", "probation") and r.get("args")]
        msgs = T.build_prompt(tasks, adopted, rejected, tried, v2=True, seed_first=a.design == "v3")
        (P["trusted"] / "replies").mkdir(parents=True, exist_ok=True)
        (P["trusted"] / "replies" / f"prompt_r{R}c{cid}.json").write_text(json.dumps(msgs))
        for s in range(a.samples):
            convs[(cid, s)] = {"uids": uids, "tasks": tasks, "conv": list(msgs), "versions": [], "done": False}
    teacher = T.Teacher(chat, P["trusted"] / "replies", samples=1, threads=4)

    def spent():
        return chat.budget.spent(GROUP) if hasattr(chat, "budget") else 0.0
    t0 = time.time()
    jobs = list(convs)
    for turn in range(a.repair_turns + 1):
        if not jobs:
            break
        if spent() >= a.max_usd:
            print(f"round {R}: group spend ${spent():.3f} >= --max-usd {a.max_usd}: no model call", flush=True)
            for key in jobs:
                convs[key]["versions"].append({"turn": turn, "status": "failed", "fail_reason": "budget_stop",
                                               "usd": 0.0, "tokens_in": 0, "tokens_out": 0})
                convs[key]["done"] = True
            break
        outs = _parallel(lambda key, msgs: teacher.call(R, key[0], key[1], msgs, turn),
                         [(k, convs[k]["conv"]) for k in jobs])
        for key, rec in zip(jobs, outs):
            c = convs[key]
            rec["inst"] = None
            if rec["status"] == "ok":
                rec["inst"] = [T.parse_inst(rec["inst_text"].get(chr(65 + k)), rec["args"])
                               for k in range(len(c["uids"]))]
            c["versions"].append(rec)
        # sandboxed execution feedback on the TRAIN inputs
        live = [k for k in jobs if convs[k]["versions"][-1]["status"] == "ok"]
        for k in jobs:
            if k not in live:
                convs[k]["done"] = True
        fb = {}
        if live:
            items, expect = [], {}
            for key in live:
                v, c = convs[key]["versions"][-1], convs[key]
                kk = f"c{key[0]}s{key[1]}"
                items.append({"key": kk, "uids": c["uids"], "fn_name": v["fn_name"], "args": v["args"],
                              "ret": v["ret"], "source": v["source"],
                              "inst": {u: (iv if iv != "invalid" else "invalid") for u, iv in zip(c["uids"], v["inst"])}})
                expect[kk] = [(u, len(t)) for u, t in zip(c["uids"], c["tasks"])]
            (P["box"] / f"fbreq_{R}_{turn}.json").write_text(json.dumps(
                {"kind": "feedback_request", "round": R, "turn": turn, "items": items}))
            rc = run_box(P, ["feedback", str(P["box"]), "--round", str(R), "--turn", str(turn), "--workers",
                             str(a.workers)], [P["inputs"] / "exp.json"], wall_s=1800)
            if rc != 0:
                raise SystemExit(f"sandboxed feedback exited {rc}")
            fb = T.validate_feedback(json.loads((P["box"] / f"fb_{R}_{turn}.json").read_text()), R, turn, expect)
        nxt = []
        for key in live:
            c, v = convs[key], convs[key]["versions"][-1]
            f = fb.get(f"c{key[0]}s{key[1]}")
            if f is None:
                c["done"] = True
                continue
            msg, matched, allok = T.repair_message(f, v["inst"], [[o for _, o in t] for t in c["tasks"]],
                                                   seed_first=a.design == "v3")
            v.update(matched=matched, n=[len(t) for t in c["tasks"]], best=[t["best"] for t in f["tasks"]] or None,
                     static=f["static"], fb_error=f["error"])
            if allok or turn == a.repair_turns:
                c["done"] = True
                continue
            c["conv"] = c["conv"] + [{"role": "assistant", "content": v["text"]}, {"role": "user", "content": msg}]
            nxt.append(key)
        jobs = nxt
    props = []
    for (cid, s), c in sorted(convs.items()):
        vs = c["versions"]
        ok = [v for v in vs if v.get("status") == "ok"]
        if a.design == "v3":                      # seed first, then the optional tasks, then the later turn
            best = max(ok, key=lambda v: ((v.get("matched") or [0])[0], sum(v.get("matched") or [0]), v["turn"])) \
                if ok else (vs[-1] if vs else None)
        else:
            best = max(ok, key=lambda v: (sum(v.get("matched") or [0]), v["turn"])) if ok else \
                (vs[-1] if vs else None)
        traj = [{k: v.get(k) for k in ("turn", "status", "fail_reason", "args", "ret", "doc", "matched", "n", "best",
                                       "static", "fb_error", "usd", "tokens_in", "tokens_out", "finish", "inst")}
                for v in vs]
        p = {"pid": f"r{R}c{cid}s{s}", "round": R, "cid": cid, "sample": s, "E": req["E"], "cluster_uids": c["uids"],
             "turns": traj, "chosen_turn": best["turn"] if best else None,
             "usd": sum((v.get("usd") or 0.0) for v in vs), "tokens_in": sum(v.get("tokens_in") or 0 for v in vs),
             "tokens_out": sum(v.get("tokens_out") or 0 for v in vs)}
        if best is None:
            p.update(status="failed", fail_reason="no_reply", args=None, ret=None, doc="")
        else:
            p.update({k: best.get(k) for k in ("status", "fail_reason", "fn_name", "args", "ret", "doc", "source")})
            p["doc"] = p.get("doc") or ""
        props.append(p)
        recs[p["pid"]] = p
    print(f"round {R}: {len(props)} conversations, {sum(len(p['turns']) for p in props)} calls in "
          f"{time.time() - t0:.0f}s, ${sum(p['usd'] for p in props):.4f}; trajectories "
          + "; ".join(f"{p['pid']}:" + "/".join(str(sum(t['matched'])) if t.get('matched') is not None else "-"
                                              for t in p["turns"]) for p in props), flush=True)
    save_json(P["trusted"] / "proposals.json", recs)
    resp = T.response_file(R, props)
    save_json(P["trusted"] / f"resp_{R}.json", resp)
    (P["box"] / f"resp_{R}.json").write_text(json.dumps(resp))
    st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
    st["answered"] = R
    save_json(P["trusted"] / "state.json", st)


# ----------------------------------------------------------------------------------------------- stream


def cmd_stream(a, fake_chat=None):
    P = paths(a.run)
    S = TaskStore()
    ids = experience_ids(S, a.n, a.shuffle_experience)
    if a.resume:
        man = load_json(P["trusted"] / "manifest.json", {})
        assert bool((man.get("args") or {}).get("shuffle_experience")) == a.shuffle_experience, "order mismatch"
    allowed = {opaque(t): k + 1 for k, t in enumerate(ids)}
    uid2tid = {opaque(t): t for t in ids}
    fresh = not (P["box"] / "state" / "cur.pkl.gz").exists()
    if a.resume and fresh:
        raise SystemExit("nothing to resume")
    if not a.resume:
        if not fresh:
            raise SystemExit(f"run {a.run} exists; use --resume (or delete {P['run']})")
        for k in ("box", "trusted", "inputs"):
            P[k].mkdir(parents=True, exist_ok=True)
        hashes = snapshot_code(P["code"], a.code_rev)
        write_inputs(P["inputs"] / "exp.json", S, ids, with_alt=True)
        ckpts = sorted(int(c) for c in a.ckpts.split(","))
        cfg = {"n": a.n, "budget": a.budget, "sleep_every": a.sleep_every, "invent_every": a.invent_every,
               "invent": not a.no_invent, "ckpts": ckpts, "workers": a.workers, "seed": a.seed,
               "n_dreams": a.n_dreams, "clusters": a.clusters, "neighbours": a.neighbours,
               "inputs": str(P["inputs"] / "exp.json"), "task_timeout": a.task_timeout,
               "gate": {"budget": a.gate_budget, "wide_budget": a.wide_budget, "wide_n": a.wide_n,
                        "min_tasks": a.min_tasks}, "overrides": {"recog_base": True} if a.recog_base else {},
               "probation": not a.no_probation, "neighbour_pool": a.neighbour_pool,
               "repair_turns": a.repair_turns, "design": a.design,
               "probation_scope": "all" if a.design == "v3" else "new", "shuffle_experience": a.shuffle_experience}
        (P["box"] / "run.json").write_text(json.dumps(cfg, indent=1))
        save_json(P["trusted"] / "manifest.json", {
            "args": vars(a), "code": hashes, "code_rev": a.code_rev, "model": MODEL, "group": GROUP,
            "effort": os.environ.get("INV_EFFORT", "medium"), "inv_cap": float(os.environ.get("INV_CAP", "3.0")),
            "git_head": subprocess.run(["git", "-C", str(TRACK), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(), "started": time.time()})
        save_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
    chat = None
    t0 = time.time()
    while True:
        st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
        R = st["answered"] + 1
        if (P["box"] / f"req_{R}.json").exists():
            chat = chat or make_chat(a.run, P, fake_chat)
            ts = time.time()
            answer_request(P, R, S, allowed, uid2tid, chat, a)
            st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
            st.setdefault("teacher_walls", []).append({"round": R, "start": ts, "wall": time.time() - ts})
            save_json(P["trusted"] / "state.json", st)
        ts = time.time()
        rc = run_box(P, ["segment", str(P["box"])], [P["inputs"] / "exp.json"], wall_s=a.wall)
        ingest_verdicts(P)
        ingest_probation(P)
        st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
        st.setdefault("segments", []).append({"start": ts, "wall": time.time() - ts, "rc": rc})
        save_json(P["trusted"] / "state.json", st)
        if rc == EXIT_REQUEST:
            continue
        if rc != 0:
            raise SystemExit(f"sandboxed segment exited {rc}")
        break
    st = load_json(P["trusted"] / "state.json", {"answered": 0, "ingested": 0})
    st.setdefault("invocations", []).append({"start": t0, "end": time.time(), "wall": time.time() - t0,
                                             "resume": bool(a.resume)})
    save_json(P["trusted"] / "state.json", st)
    print(f"stream {a.run} done in {time.time() - t0:.0f}s wall", flush=True)


# ----------------------------------------------------------------------------------------------- scoring


HEX = re.compile(r"^[0-9a-f]{64}$")


def truth_digests(S: TaskStore, tid: str) -> list:
    return [hashlib.sha256(gkey(o)).hexdigest() for o in S.test_outputs(tid)]   # SCORING ONLY


def _digests(x) -> list:
    T._req(isinstance(x, list) and len(x) <= 16, "digests")
    for d in x:
        T._req(d is None or (isinstance(d, str) and HEX.match(d) is not None), "digest")
    return x


def _prog(x):
    T._req(x is None or (isinstance(x, str) and T.PROG_RE.match(x) is not None), "program text")
    return x


def _num(x, nullable=True):
    T._req((x is None and nullable) or (isinstance(x, (int, float)) and not isinstance(x, bool)), "number")
    return x


def _names(x):
    T._req(isinstance(x, list) and all(isinstance(n, str) and re.match(r"^[a-z][a-z0-9_]{0,30}$", n) for n in x),
           "names")
    return x


def validate_task_line(d: dict) -> dict:
    T._req(isinstance(d, dict), "line")
    T._req(isinstance(d.get("uid"), str) and T.UID_RE.match(d["uid"]) is not None, "uid")
    out = {"pos": d.get("pos"), "uid": d["uid"], "solved": d.get("solved") is True, "in_corpus": d.get("in_corpus")
           is True, "corpus": _prog(d.get("corpus")), "n_found": _num(d.get("n_found"), False),
           "verified": _num(d.get("verified"), False), "first_evals": _num(d.get("first_evals")),
           "evals": _num(d.get("evals")), "needed_budget": _num(d.get("needed_budget")), "cpu": _num(d.get("cpu")),
           "lib_size": _num(d.get("lib_size")), "sel_digests": _digests(d.get("sel_digests", [])),
           "abstractions_used": _names(d.get("abstractions_used", [])),
           "invented_used": _names(d.get("invented_used", []))}
    T._req(isinstance(out["pos"], int) and out["pos"] >= 1, "pos")
    return out


def read_stream(P) -> dict:
    """Validated view of the sandbox's stream log: task lines, invention-solved lines, sleeps, verdicts."""
    tasks, inv_solved, sleeps, verdicts, requests = {}, [], [], [], []
    for line in (P["box"] / "stream.jsonl").open():
        d = json.loads(line)
        typ = d.get("type")
        if typ == "task":
            r = validate_task_line(d)
            tasks[r["pos"]] = r
        elif typ == "inv_solved":
            r = validate_task_line(d)
            T._req(isinstance(d.get("name"), str) and T.NAME_RE.match(d["name"]) is not None, "inv name")
            r.update(name=d["name"], round=_num(d.get("round"), False),
                     via="probation" if d.get("via") == "probation" else "gate")
            inv_solved.append(r)
        elif typ == "sleep":
            sleeps.append({k: _num(d.get(k)) for k in ("E", "wake_cpu_block", "wake_wall", "consolidate_cpu",
                                                         "sleep_cpu", "dream_cpu", "lib_size", "corpus",
                                                         "n_inventions", "solved_block")})
        elif typ == "verdict":
            verdicts.append({"pid": d.get("pid") if isinstance(d.get("pid"), str) and
                             T.PID_RE.match(d["pid"]) else None, "gate_cpu": _num(d.get("gate_cpu"))})
        elif typ == "request":
            requests.append({"round": _num(d.get("round")), "E": _num(d.get("E")),
                             "n_clusters": len(d.get("clusters") or [])})
    return {"tasks": tasks, "inv_solved": inv_solved, "sleeps": sleeps, "verdicts": verdicts, "requests": requests}


def sel_correct(digs: list, truth: list) -> bool:
    return bool(digs) and len(digs) == len(truth) and all(d == t for d, t in zip(digs, truth))


def score_eval_row(row: dict, truth: list) -> dict:
    found = row.get("found") or []
    T._req(isinstance(found, list), "found")
    correct = []
    for f in found:
        T._req(isinstance(f, dict), "found entry")
        ds = _digests(f.get("d", []))
        correct.append([d is not None and d == t for d, t in zip(ds, truth)])
    sel = correct[0] if correct else [False] * len(truth)
    first_ok = next((i for i, c in enumerate(correct) if c and all(c)), None)
    return {"correct_all": bool(all(sel)) if correct else False, "query_acc": float(np.mean(sel)) if sel else 0.0,
            "rank_first_correct": None if first_ok is None else first_ok + 1, "oracle": first_ok is not None,
            "evals_first_correct": None if first_ok is None else _num(found[first_ok].get("evals"))}


def summarize(rows) -> dict:
    """Same fields as ws_run.py summarize."""
    n = len(rows)
    sol = [r for r in rows if r["solved"]]
    return {
        "n": n, "coverage": sum(r["solved"] for r in rows) / n, "acc_all10": sum(r["correct_all"] for r in rows) / n,
        "query_acc": float(np.mean([r["query_acc"] for r in rows])), "oracle": sum(r["oracle"] for r in rows) / n,
        "n_solved": len(sol), "n_correct": sum(r["correct_all"] for r in rows),
        "mean_first_evals_solved": float(np.mean([r["first_evals"] for r in sol])) if sol else None,
        "median_first_evals_solved": float(np.median([r["first_evals"] for r in sol])) if sol else None,
        "mean_n_found_solved": float(np.mean([r["n_found"] for r in sol])) if sol else None,
        "precision_selected": (sum(r["correct_all"] for r in rows) / len(sol)) if sol else None,
        "mean_rank_first_correct": float(np.mean([r["rank_first_correct"] for r in rows if r["rank_first_correct"]]))
        if any(r["rank_first_correct"] for r in rows) else None,
        "mean_cpu": float(np.mean([r["cpu"] for r in rows])), "mean_evals": float(np.mean([r["evals"] for r in rows])),
    }


def cmd_eval(a):
    P = paths(a.run)
    S = TaskStore(alt=False)
    splits = a.splits.split(",")
    if FORBIDDEN_SPLITS & set(splits):
        raise SystemExit("VAL splits are reserved")
    out = {}
    for ck in a.ckpts.split(","):
        for split in splits:
            tids = list(S.split[split])
            inp = P["inputs"] / f"eval_{split}.json"
            write_inputs(inp, S, tids, with_alt=False)
            truth = {opaque(t): truth_digests(S, t) for t in tids}
            uid2tid = {opaque(t): t for t in tids}
            for B in (int(b) for b in a.budgets.split(",")):
                name = f"eval_E{ck}_{split}_B{B}{'_mask' if a.mask_invented else ''}.jsonl"
                t0 = time.time()
                rc = run_box(P, ["eval", str(P["box"]), "--ckpt", ck, "--inputs", str(inp), "--budget", str(B),
                                 "--out", name, "--workers", str(a.workers)] + (["--mask-invented"] if a.mask_invented
                                                                                 else []), [inp], wall_s=a.wall)
                if rc != 0:
                    raise SystemExit(f"sandboxed eval exited {rc}")
                rows = []
                for line in (P["box"] / name).open():
                    d = json.loads(line)
                    T._req(d.get("uid") in truth, "eval uid")
                    r = {"tid": uid2tid[d["uid"]], "solved": d.get("solved") is True,
                         "n_found": _num(d.get("n_found"), False), "evals": _num(d.get("evals"), False),
                         "first_evals": _num(d.get("first_evals")), "cpu": _num(d.get("cpu"), False),
                         "selected": _prog(d.get("selected")), "abstractions_used": _names(d.get("abstractions_used",
                                                                                                []) or []),
                         "invented_used": _names(d.get("invented_used", []) or []),
                         "needed_budget": _num(d.get("needed_budget"))}
                    r.update(score_eval_row(d, truth[d["uid"]]))
                    rows.append(r)
                T._req(len(rows) == len(tids), "eval rows")
                s = summarize(rows)
                s["wall"] = time.time() - t0
                s["selected_uses_invented"] = sum(1 for r in rows if r["invented_used"])
                s["selected_uses_invented_correct"] = sum(1 for r in rows if r["invented_used"] and r["correct_all"])
                key = f"E{ck}|{split}|B{B}|{'inv_masked' if a.mask_invented else 'inv'}"
                out[key] = s
                with open(P["trusted"] / f"scored_{name}", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}),
                      flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"ws_invent_eval_{a.run}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------------------------- report


def cmd_report(a):
    P = paths(a.run)
    S = TaskStore()
    st = read_stream(P)
    tasks = st["tasks"]
    n = max(tasks) if tasks else 0
    ids = run_order(P, S, n)
    uid2tid = {opaque(t): t for t in ids}
    truth = {u: truth_digests(S, t) for u, t in uid2tid.items()}
    recs = load_json(P["trusted"] / "proposals.json", {})
    main = [json.loads(l) for l in Path(a.ref).open()][:n]
    mine = [tasks[k] for k in range(1, n + 1)]
    for r in mine:
        r["test_correct"] = sel_correct(r["sel_digests"], truth[r["uid"]])
    adopted = sorted((r for r in recs.values() if r.get("verdict") == "adopted"), key=lambda r: r["name"])
    first_adopt_E = min((r.get("adopted_E", r["E"]) for r in adopted), default=None)
    same_upto = None
    if main:
        k = 0
        for m, r in zip(main, mine):
            if (m["solved"], m["first_evals"], m["corpus"]) != (r["solved"], r["first_evals"], r["corpus"]):
                break
            k += 1
        same_upto = k
    inv_by_uid = {}
    for r in st["inv_solved"]:
        r["test_correct"] = sel_correct(r["sel_digests"], truth[r["uid"]])
        inv_by_uid[r["uid"]] = r
    # analysis only: generator metadata of tasks solved by invention / using invented primitives
    concept = {u: S.meta(t)["concept"] for u, t in uid2tid.items()}
    later_using = [r for r in mine if r["invented_used"]]
    windows = {}
    for lo in range(0, n, 32):
        hi = min(n, lo + 32)
        windows[f"{lo + 1}-{hi}"] = {
            "main_solved": sum(m["solved"] for m in main[lo:hi]), "inv_solved": sum(r["solved"] for r in mine[lo:hi]),
            "main_verified": sum(m["in_corpus"] for m in main[lo:hi]),
            "inv_verified": sum(r["in_corpus"] for r in mine[lo:hi]),
            "main_test_correct": sum(m["test_correct_selected"] for m in main[lo:hi]),
            "inv_test_correct": sum(r["test_correct"] for r in mine[lo:hi])}
    usd = [r.get("usd") or 0.0 for r in recs.values()]
    meta = {u: S.meta(t) for u, t in uid2tid.items()}                     # analysis only
    fam = {u: "/".join(str(m.get(k, "")) for k in ("concept", "layout", "selector", "action")) for u, m in meta.items()}
    newly = list(inv_by_uid.values())
    traj = {r["pid"]: [None if t.get("matched") is None else f"{sum(t['matched'])}/{sum(t['n'])}"
                       for t in r.get("turns", [])] for r in recs.values()}
    prob = [r for r in recs.values() if r.get("verdict") == "probation" or r.get("via") == "probation"]
    rep = {
        "run": a.run, "n": n,
        "stream_at_wake": {"solved": sum(r["solved"] for r in mine), "verified": sum(r["in_corpus"] for r in mine),
                           "test_correct_selected": sum(r["test_correct"] for r in mine),
                           "selected_uses_invented": len(later_using),
                           "selected_uses_invented_verified": sum(r["in_corpus"] for r in later_using),
                           "selected_uses_invented_test_correct": sum(r["test_correct"] for r in later_using)},
        "main_first_n": {"solved": sum(m["solved"] for m in main), "verified": sum(m["in_corpus"] for m in main),
                         "test_correct_selected": sum(m["test_correct_selected"] for m in main)},
        "identical_to_main_for_first_positions": same_upto, "first_adoption_E": first_adopt_E,
        "windows": windows,
        "solved_by_invention_gate": {"tasks": len(inv_by_uid),
                                     "test_correct": sum(r["test_correct"] for r in inv_by_uid.values()),
                                     "by_concept": dict(Counter(concept[u] for u in inv_by_uid))},
        "stream_using_invented_by_concept": dict(Counter(concept[r["uid"]] for r in later_using)),
        "union_verified": sum(1 for r in mine if r["in_corpus"] or r["uid"] in inv_by_uid),
        "newly_solved": {"n": len(newly), "verified": sum(1 for r in newly if r["in_corpus"]),
                         "test_correct": sum(r["test_correct"] for r in newly),
                         "via_probation": sum(1 for r in st["inv_solved"] if r.get("via") == "probation"),
                         "by_concept": dict(Counter(meta[r["uid"]]["concept"] for r in newly)),
                         "by_family": dict(Counter(fam[r["uid"]] for r in newly)),
                         "by_name": dict(Counter(r["name"] for r in newly))},
        "repair_trajectories": traj,
        "repair_summary": {
            "conversations": sum(1 for r in recs.values() if r.get("turns")),
            "calls": sum(len(r.get("turns", [])) for r in recs.values()),
            "first_turn_all_matched": sum(1 for r in recs.values() if r.get("turns") and r["turns"][0].get("matched")
                                          is not None and sum(r["turns"][0]["matched"]) == sum(r["turns"][0]["n"])),
            "any_turn_all_matched": sum(1 for r in recs.values() if any(
                t.get("matched") is not None and sum(t["matched"]) == sum(t["n"]) for t in r.get("turns", []))),
            "tasks_fully_matched_turn0": sum(sum(1 for m, k in zip(r["turns"][0]["matched"], r["turns"][0]["n"])
                                                 if m == k) for r in recs.values() if r.get("turns")
                                             and r["turns"][0].get("matched") is not None),
            "tasks_fully_matched_best": sum(max((sum(1 for m, k in zip(t["matched"], t["n"]) if m == k)
                                                 for t in r.get("turns", []) if t.get("matched") is not None),
                                                default=0) for r in recs.values()),
            "tasks_shown": sum(len(r.get("cluster_uids") or []) for r in recs.values() if r.get("turns"))},
        "probation": {"entered": len(prob), "adopted_from_probation": sum(1 for r in prob if r.get("via") ==
                                                                            "probation"),
                      "waits_E": [r["adopted_E"] - r["E"] for r in prob if r.get("via") == "probation"],
                      "checks": sum(len(r.get("probation_checks", [])) for r in prob),
                      "hits": sum(c.get("hits") or 0 for r in prob for c in r.get("probation_checks", []))},
        "proposals": {"n": len(recs), "parsed_ok": sum(r.get("status") == "ok" for r in recs.values()),
                      "teacher_fail": dict(Counter(r.get("fail_reason") for r in recs.values()
                                                   if r.get("status") != "ok")),
                      "verdicts": dict(Counter(r.get("verdict", "none") for r in recs.values())),
                      "reasons": dict(Counter(re.sub(r":\d+/\d+$", "", str(r.get("reason", "")))
                                              for r in recs.values())),
                      "usd": sum(usd), "tokens_in": sum(r.get("tokens_in") or 0 for r in recs.values()),
                      "tokens_out": sum(r.get("tokens_out") or 0 for r in recs.values())},
        "adopted": [{"name": r["name"], "signature": f"({', '.join(r['args'])}) -> {r['ret']}", "doc": r["doc"],
                     "round": r["round"], "E": r["E"], "reason": r["reason"], "via": r.get("via", "gate"),
                     "adopted_E": r.get("adopted_E", r["E"]), "stage1": r.get("stage1"),
                     "stage2": r.get("stage2"), "dyn": r.get("dyn")} for r in adopted],
        "per_proposal": [{k: r.get(k) for k in ("pid", "round", "status", "fail_reason", "args", "ret", "doc",
                                                 "verdict", "reason", "name", "usd", "tokens_in", "tokens_out",
                                                 "stage1", "stage2", "gate_cpu", "diag", "chosen_turn", "via",
                                                 "adopted_E", "E")} | {"trajectory": traj.get(r["pid"])}
                         for r in sorted(recs.values(), key=lambda r: (r["round"], r["pid"]))],
        "cpu": {"wake": sum(r["cpu"] or 0 for r in mine),
                "consolidate": sum(s["consolidate_cpu"] or 0 for s in st["sleeps"]),
                "sleep": sum(s["sleep_cpu"] or 0 for s in st["sleeps"]),
                "gate": sum(v["gate_cpu"] or 0 for v in st["verdicts"])},
    }
    print(json.dumps(rep, indent=1))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ws_invent_{a.run}.json").write_text(json.dumps(rep, indent=1))


def cmd_diag(a):
    """Failure-mode diagnosis of every answered round (sandboxed; counts only): does each proposal, alone, map the
    demo inputs of its motivating tasks to their outputs for some argument assignment?"""
    P = paths(a.run)
    man = load_json(P["trusted"] / "manifest.json", {})
    Pd = dict(P, code=P["run"] / "code_diag")
    snapshot_code(Pd["code"], man.get("code_rev"))
    st = load_json(P["trusted"] / "state.json", {"answered": 0})
    recs = load_json(P["trusted"] / "proposals.json", {})
    keys = ("tasks", "fit_all", "fit_some", "fit_all_alt_ok")
    for R in range(1, st["answered"] + 1):
        rc = run_box(Pd, ["diag", str(P["box"]), "--round", str(R), "--workers", str(a.workers)],
                     [P["inputs"] / "exp.json"], wall_s=3600)
        if rc != 0:
            raise SystemExit(f"sandboxed diag exited {rc}")
        d = json.loads((P["box"] / f"diag_{R}.json").read_text())
        T._req(isinstance(d, dict), "diag")
        for pid, v in d.items():
            T._req(pid in recs and isinstance(v, dict), "diag pid")
            recs[pid]["diag"] = {k: v[k] for k in keys if T.is_int(v.get(k))} or {"error": "failed"}
    save_json(P["trusted"] / "proposals.json", recs)
    print(json.dumps({p: r.get("diag") for p, r in sorted(recs.items())}, indent=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stream", "eval", "report", "diag"])
    ap.add_argument("--run", default="inv_smoke")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--sleep-every", type=int, default=16)
    ap.add_argument("--invent-every", type=int, default=32)
    ap.add_argument("--ckpts", default="0,32,64,128,256,512,1071")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-dreams", type=int, default=600)
    ap.add_argument("--clusters", type=int, default=4)
    ap.add_argument("--neighbours", type=int, default=2)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--repair-turns", type=int, default=2)
    ap.add_argument("--design", default="v3", choices=["v2", "v3"],
                    help="v3 (amendment I1): seed-first feedback, probation checks against all failures so far")
    ap.add_argument("--shuffle-experience", action="store_true",
                    help="the fixed shuffled order of ws_run.py --shuffle-experience")
    ap.add_argument("--no-probation", action="store_true")
    ap.add_argument("--neighbour-pool", default="all", choices=["all", "window"])
    ap.add_argument("--recog-base", action="store_true", help="amendment L1 learner (Config.recog_base=True)")
    ap.add_argument("--ref", default="/home/user/carc/ws/main/stream.jsonl", help="reference stream for report")
    ap.add_argument("--gate-budget", type=int, default=20000)
    ap.add_argument("--wide-budget", type=int, default=20000)
    ap.add_argument("--wide-n", type=int, default=24)
    ap.add_argument("--min-tasks", type=int, default=2)
    ap.add_argument("--show-rejected", type=int, default=8)
    ap.add_argument("--task-timeout", type=float, default=900.0)
    ap.add_argument("--wall", type=float, default=6 * 3600.0)
    ap.add_argument("--max-usd", type=float, default=1.5, help="stop calling the model once the p5inv group spent this")
    ap.add_argument("--code-rev", default=None, help="git revision for the existing swm2.ws modules")
    ap.add_argument("--no-invent", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--splits", default="EVAL_B,EVAL_C")
    ap.add_argument("--budgets", default="5000")
    ap.add_argument("--mask-invented", action="store_true",
                    help="eval only, analysis: invented primitives (and abstractions calling them) get prior weight 0")
    a = ap.parse_args()
    if FORBIDDEN_SPLITS & set(a.splits.split(",")):
        raise SystemExit("VAL splits are reserved")
    {"stream": cmd_stream, "eval": cmd_eval, "report": cmd_report, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
