"""Level D with representation growth: does PRACTICE on an unfamiliar concept, with the sandboxed primitive-invention
teacher, make that concept's EVAL_C queries solvable? Driver = TRUSTED TEACHER process (reuses ws_invent.py).

Protocol (per target concept X and condition; grouping of EVAL_C by generator concept is protocol-only, never a
learner input):
  * start state: a checkpoint of the invention run inv_main (E1071: 23 adopted primitives, its probation pool and
    its learner; E0: the fresh L1-config learner, no primitives);
  * practice: the first K TARGET_STREAM tasks of the practice concept, woken at 20k (alternative supports verify),
    consolidate + sleep every 8, an invention round every 8 practice tasks (R = 4 clusters of PRACTICE failures,
    S = 1, 2 repair turns, design v3, probation on); checkpoints after K = 8, 16, 32;
  * evaluation: frozen copies on X's 10 EVAL_C queries at 5k and 20k (sandboxed; scored from prediction digests).

Conditions:
  a  start inv_main E1071, practice on X, invention ON
  b  start inv_main E0 (fresh), practice on X, invention ON
  c  start inv_main E1071, practice on X, invention OFF (no model calls, no gate, no probation)
  d  start inv_main E1071, invention ON, practice on ROT[X] (another target concept), evaluated on X
     ("teacher help without relevant practice")

Security model: that of ws_invent.py (INVENTION.md section 3), unchanged. Everything that executes a program or a
proposed primitive runs in swm2.sandbox (practice segments: swm2.ws.practice_box; feedback and evaluation:
swm2.ws.invent_box); this process only reads schema-validated JSON written by the sandbox, copies the start
checkpoint as BYTES (never unpickles it), and shows the model TRAIN pairs of PRACTICE (TARGET_STREAM) tasks only:
every requested uid is validated against the practice stream seen so far. EVAL_C tasks, test outputs, task ids and
generator metadata never reach the model; VAL_B / VAL_C are refused.

Model: claude-haiku-5-5 only, through the session's guarded client; ledger group p6lvd, group cap LVD_CAP (default
$3). Run directories (task content, prompts, replies, sources, pickles) stay on the container under
/home/user/carc/ng/inv_lvd/<run>/; the results file holds counts only.

    python ng_inv_leveld.py job --cond a --concept FilledNotFilled --k 8 --ks 0,8 --budgets 5000 --tag smoke
    python ng_inv_leveld.py all --conds a,d,b,c --parallel 2
    python ng_inv_leveld.py report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(HERE.parent / "hybrid"))

import ws_invent as W  # noqa: E402  (driver functions: snapshot, inputs, teacher round, sandbox runs, scoring)
from swm2.sandbox.runner import Limits, SandboxSpec, run as sbx_run, unavailable_reason  # noqa: E402
from swm2.ws.data import TaskStore, opaque  # noqa: E402
from swm2.ws import teacher as T  # noqa: E402

ROOT = Path("/home/user/carc/ng/inv_lvd")
SRC = W.WSI / "inv_main"
RES = TRACK / "results" / "swm3" / "nextgen"
MODEL = W.MODEL
GROUP = "p6lvd"
W.GROUP = GROUP                 # answer_request's --max-usd check reads the group spend of THIS experiment
FORBIDDEN_SPLITS = {"VAL_B", "VAL_C"}
CONCEPTS = ("FilledNotFilled", "HorizontalVertical", "SameDifferent", "TopBottom3D")
ROT = {"FilledNotFilled": "HorizontalVertical", "HorizontalVertical": "SameDifferent",
       "SameDifferent": "TopBottom3D", "TopBottom3D": "FilledNotFilled"}
CONDS = {"a": {"start": 1071, "invent": True, "rot": False},
         "b": {"start": 0, "invent": True, "rot": False},
         "c": {"start": 1071, "invent": False, "rot": False},
         "d": {"start": 1071, "invent": True, "rot": True}}


def paths(run: str) -> dict:
    r = ROOT / run
    return {"run": r, "box": r / "box", "trusted": r / "trusted", "inputs": r / "inputs", "code": r / "code"}


def run_name(cond: str, concept: str, tag: str = "") -> str:
    return f"{tag + '_' if tag else ''}{cond}_{concept}"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- sandbox


def pbox_spec(P: dict, argv: list, ro_files: list, wall_s: float) -> SandboxSpec:
    """ws_invent.box_spec, booting the practice entry point instead of invent_box."""
    spec = W.box_spec(P, argv, ro_files, wall_s)
    code = str(P["code"])
    boot = (f"import sys; sys.path.insert(0, {code!r}); "
            "from swm2.ws.practice_box import main; main()")
    spec.argv = [f"{W.VENV}/bin/python", "-I", "-c", boot, *argv]
    return spec


def run_pbox(P, argv, ro_files, wall_s) -> int:
    reason = unavailable_reason()
    if reason:
        raise SystemExit(f"sandbox unavailable ({reason}); refusing to run proposed code outside it")
    return sbx_run(pbox_spec(P, argv, ro_files, wall_s), capture=False, timeout=wall_s + 120).returncode


# ----------------------------------------------------------------------------------------------- model client


def make_chat(run: str, P: dict):
    """ws_invent.make_chat with this experiment's ledger group and cap (env LVD_CAP, default $3)."""
    sys.path.insert(0, str(TRACK / "experiments" / "swm3" / "transfer"))
    import common  # noqa: E402  (sets the session ledger; copies the API key env var without printing it)
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    cap = float(os.environ.get("LVD_CAP", "3.0"))
    inner = AnthropicChat(MODEL, run_id=f"{GROUP}_{run}", run_cap_usd=cap, timeout_s=600.0)
    inner._fallbacks = False
    inner.effort = os.environ.get("INV_EFFORT", "medium")
    g = GuardedChat(inner, common.BUDGET, P["trusted"] / "calls.jsonl", group=GROUP, group_cap=cap)
    max_tokens = int(os.environ.get("INV_MAX_TOKENS", "8000"))

    def chat(msgs):
        res = g.chat(msgs, purpose=f"{GROUP}_propose", max_tokens=max_tokens)
        if MODEL not in str(getattr(res, "raw", {}).get("model", "")):
            raise RuntimeError("model mismatch")       # GuardedChat raises ModelMismatch first; belt and braces
        return res
    chat.budget = common.BUDGET
    return chat


# ----------------------------------------------------------------------------------------------- set-up


def practice_ids(S: TaskStore, concept: str, K: int) -> list:
    ids = list(S.split["TARGET_STREAM"][concept])[:K]
    assert len(ids) == K, (concept, K, len(ids))
    return ids


def eval_ids(S: TaskStore, concept: str) -> list:
    return [t for t in S.split["EVAL_C"] if S.meta(t)["concept"] == concept]     # protocol grouping only


def setup(a) -> dict:
    cfgc = CONDS[a.cond]
    run = run_name(a.cond, a.concept, a.tag)
    P = paths(run)
    if (P["trusted"] / "manifest.json").exists():
        return P
    S = TaskStore()
    prac = ROT[a.concept] if cfgc["rot"] else a.concept
    ids = practice_ids(S, prac, a.k)
    for k in ("box", "trusted", "inputs"):
        P[k].mkdir(parents=True, exist_ok=True)
    hashes = W.snapshot_code(P["code"], None)
    W.write_inputs(P["inputs"] / "exp.json", S, ids, with_alt=True)
    src_ck = SRC / "box" / f"ckpt_E{cfgc['start']}.pkl.gz"
    shutil.copyfile(src_ck, P["box"] / "start.pkl.gz")          # bytes only; loaded by sandboxed processes only
    src_recs = W.load_json(SRC / "trusted" / "proposals.json", {})
    recs = {p: r for p, r in src_recs.items() if (r.get("E") or 0) <= cfgc["start"]} if cfgc["start"] > 0 else {}
    round0 = max((r["round"] for r in recs.values()), default=0)
    ckpts = sorted({0, *[k for k in (8, 16, 32) if k <= a.k], a.k})
    cfg = {"n": a.k, "budget": 20000, "sleep_every": 8, "invent_every": 8, "invent": cfgc["invent"], "ckpts": ckpts,
           "workers": a.workers, "seed": 0, "n_dreams": 600, "clusters": 4, "neighbours": 2,
           "inputs": str(P["inputs"] / "exp.json"), "task_timeout": 900.0,
           "gate": {"budget": 20000, "wide_budget": 20000, "wide_n": 24, "min_tasks": 2},
           "probation": cfgc["invent"], "neighbour_pool": "all", "repair_turns": 2, "design": "v3",
           "probation_scope": "practice", "round0": round0,
           "lookup": str(SRC / "inputs" / "exp.json") if cfgc["start"] > 0 and cfgc["invent"] else None}
    (P["box"] / "run.json").write_text(json.dumps(cfg, indent=1))
    W.save_json(P["trusted"] / "proposals.json", recs)
    W.save_json(P["trusted"] / "state.json", {"answered": round0, "ingested": round0, "prob_ingested": [],
                                              "verdicts_ingested": []})
    W.save_json(P["trusted"] / "manifest.json", {
        "cond": a.cond, "concept": a.concept, "practice_concept": prac, "eval_concept": a.concept, "k": a.k,
        "tag": a.tag, "start": cfgc["start"], "invent": cfgc["invent"], "source_ckpt": str(src_ck),
        "source_ckpt_sha256": sha_file(src_ck), "round0": round0, "inherited_records": len(recs),
        "n_inherited_adopted": sum(1 for r in recs.values() if r.get("verdict") == "adopted"),
        "code": hashes, "model": MODEL, "group": GROUP, "lvd_cap": float(os.environ.get("LVD_CAP", "3.0")),
        "effort": os.environ.get("INV_EFFORT", "medium"), "workers": a.workers,
        "git_head": subprocess.run(["git", "-C", str(TRACK), "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip(), "started": time.time()})
    return P


# ----------------------------------------------------------------------------------------------- practice


def ingest_verdicts(P: dict) -> None:
    """ws_invent.ingest_verdicts, tolerant of rounds that had no request (a practice window without failures
    consumes a round number but writes no request / verdicts)."""
    recs = W.load_json(P["trusted"] / "proposals.json", {})
    st = W.load_json(P["trusted"] / "state.json", {})
    done = set(st.get("verdicts_ingested", []))
    for f in sorted(P["box"].glob("verdicts_*.json")):
        R = int(f.stem.split("_")[1])
        if R in done:
            continue
        pids = {p for p, r in recs.items() if r["round"] == R}
        try:
            vs = T.validate_verdicts(json.loads(f.read_text()), R, pids)
        except (ValueError, T.SchemaError) as e:
            raise SystemExit(f"verdicts of round {R} failed validation: {e}")
        for v in vs:
            recs[v["pid"]].update({k: v[k] for k in v if k != "pid"})
        done.add(R)
    st["verdicts_ingested"] = sorted(done)
    st["ingested"] = max([st.get("ingested", 0), *done])
    W.save_json(P["trusted"] / "proposals.json", recs)
    W.save_json(P["trusted"] / "state.json", st)


def next_request(P: dict) -> int | None:
    st = W.load_json(P["trusted"] / "state.json", {})
    for f in sorted(P["box"].glob("req_*.json"), key=lambda f: int(f.stem.split("_")[1])):
        R = int(f.stem.split("_")[1])
        if R > st["answered"] and not (P["box"] / f"resp_{R}.json").exists():
            return R
    return None


def cmd_practice(a) -> None:
    P = setup(a)
    man = W.load_json(P["trusted"] / "manifest.json", {})
    run = P["run"].name
    S = TaskStore()
    ids = practice_ids(S, man["practice_concept"], man["k"])
    allowed = {opaque(t): k + 1 for k, t in enumerate(ids)}        # the teacher may see these, once seen
    uid2tid = {opaque(t): t for t in ids}
    cfg = json.loads((P["box"] / "run.json").read_text())
    ro = [P["inputs"] / "exp.json"] + ([Path(cfg["lookup"])] if cfg.get("lookup") else [])
    ta = SimpleNamespace(show_rejected=8, design="v3", samples=1, repair_turns=2, max_usd=a.max_usd,
                         workers=a.workers)
    chat = None
    t0 = time.time()
    st = W.load_json(P["trusted"] / "state.json", {})
    if st.get("done"):
        print(f"practice {run} already done", flush=True)
        return
    while True:
        R = next_request(P)
        if R is not None:
            if not cfg["invent"]:
                raise SystemExit("request in a no-invention run")
            chat = chat or make_chat(run, P)
            ts = time.time()
            W.answer_request(P, R, S, allowed, uid2tid, chat, ta)
            st = W.load_json(P["trusted"] / "state.json", {})
            st.setdefault("teacher_walls", []).append({"round": R, "start": ts, "wall": time.time() - ts})
            W.save_json(P["trusted"] / "state.json", st)
        ts = time.time()
        rc = run_pbox(P, ["segment", str(P["box"])], ro, wall_s=a.wall)
        ingest_verdicts(P)
        W.ingest_probation(P)
        st = W.load_json(P["trusted"] / "state.json", {})
        st.setdefault("segments", []).append({"start": ts, "wall": time.time() - ts, "rc": rc})
        W.save_json(P["trusted"] / "state.json", st)
        if rc == W.EXIT_REQUEST:
            continue
        if rc != 0:
            raise SystemExit(f"sandboxed practice segment exited {rc}")
        break
    st = W.load_json(P["trusted"] / "state.json", {})
    st["done"] = True
    st["practice_wall"] = st.get("practice_wall", 0.0) + time.time() - t0
    W.save_json(P["trusted"] / "state.json", st)
    print(f"practice {run} done in {time.time() - t0:.0f}s wall", flush=True)


# ----------------------------------------------------------------------------------------------- evaluation


def cmd_eval(a) -> None:
    run = run_name(a.cond, a.concept, a.tag)
    P = paths(run)
    man = W.load_json(P["trusted"] / "manifest.json", {})
    S = TaskStore(alt=False)
    tids = eval_ids(S, man["eval_concept"])
    assert len(tids) == 10
    inp = P["inputs"] / "evalc.json"
    W.write_inputs(inp, S, tids, with_alt=False)                 # demo pairs + test INPUTS only
    truth = {opaque(t): W.truth_digests(S, t) for t in tids}      # SCORING ONLY (trusted side)
    uid2tid = {opaque(t): t for t in tids}
    for K in (int(k) for k in a.ks.split(",")):
        if not (P["box"] / f"ckpt_E{K}.pkl.gz").exists():
            raise SystemExit(f"{run}: no checkpoint after K={K}")
        for B in (int(b) for b in a.budgets.split(",")):
            name = f"eval_K{K}_B{B}.jsonl"
            if (P["trusted"] / f"scored_{name}").exists():
                continue
            t0 = time.time()
            rc = W.run_box(P, ["eval", str(P["box"]), "--ckpt", str(K), "--inputs", str(inp), "--budget", str(B),
                               "--out", name, "--workers", str(a.workers)], [inp], wall_s=a.wall)
            if rc != 0:
                raise SystemExit(f"sandboxed eval exited {rc}")
            rows = []
            for line in (P["box"] / name).open():
                d = json.loads(line)
                T._req(d.get("uid") in truth, "eval uid")
                r = {"tid": uid2tid[d["uid"]], "solved": d.get("solved") is True,
                     "n_found": W._num(d.get("n_found"), False), "evals": W._num(d.get("evals"), False),
                     "first_evals": W._num(d.get("first_evals")), "cpu": W._num(d.get("cpu"), False),
                     "selected": W._prog(d.get("selected")), "invented_used": W._names(d.get("invented_used", [])
                                                                                       or [])}
                r.update(W.score_eval_row(d, truth[d["uid"]]))
                rows.append(r)
            T._req(len(rows) == len(tids) and {r["tid"] for r in rows} == set(tids), "eval rows")
            with open(P["trusted"] / f"scored_{name}", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"{run} K={K} B={B}: solved {sum(r['solved'] for r in rows)} correct "
                  f"{sum(r['correct_all'] for r in rows)} (via invented "
                  f"{sum(1 for r in rows if r['correct_all'] and r['invented_used'])}) wall {time.time() - t0:.0f}s",
                  flush=True)


def cmd_job(a) -> None:
    if not (a.no_practice):
        cmd_practice(a)
    if a.ks:
        cmd_eval(a)


def cmd_all(a) -> None:
    """Run every (condition, concept) job, at most a.parallel at once (each with a.workers sandbox workers)."""
    jobs = []
    for cond in a.conds.split(","):
        for c in CONCEPTS:
            ks = "0,8,16,32" if cond in ("a", "b") else "8,16,32"    # c and d start from a's state: K=0 is a's
            jobs.append((cond, c, ks))
    order = sorted(jobs, key=lambda j: (CONCEPTS.index(j[1]), "adbc".index(j[0])))
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    running, todo = [], list(order)
    while todo or running:
        while todo and len(running) < a.parallel:
            cond, c, ks = todo.pop(0)
            log = open(ROOT / "logs" / f"{run_name(cond, c, a.tag)}.log", "a")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "job", "--cond", cond, "--concept", c,
                   "--k", str(a.k), "--ks", ks, "--budgets", a.budgets, "--workers", str(a.workers),
                   "--max-usd", str(a.max_usd)] + (["--tag", a.tag] if a.tag else [])
            running.append((cond, c, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), time.time()))
            print(f"started {cond} {c}", flush=True)
        time.sleep(10)
        for j in list(running):
            if j[2].poll() is not None:
                running.remove(j)
                print(f"finished {j[0]} {j[1]} rc={j[2].returncode} after {time.time() - j[3]:.0f}s", flush=True)
                if j[2].returncode != 0 and not a.keep_going:
                    for k in running:
                        k[2].wait()
                    raise SystemExit(f"job {j[0]} {j[1]} failed")


# ----------------------------------------------------------------------------------------------- report


def earlier_correct(include_inv: bool) -> set:
    """EVAL_C task ids ever correct in an earlier evaluation file (trusted side, scoring records)."""
    out = set()
    files = glob.glob("/home/user/carc/ws/*/eval_E*_EVAL_C_B*_full.jsonl")
    if include_inv:
        files += glob.glob(str(W.WSI / "*" / "trusted" / "scored_eval_E*_EVAL_C_B*.jsonl"))
    for f in files:
        for line in open(f):
            d = json.loads(line)
            if d.get("correct_all"):
                out.add(d.get("tid") or d.get("uid"))      # early ws smoke files name it "uid"
    return out


def read_practice(P: dict) -> dict:
    """Validated practice-stream view: task lines (practice positions), gate/probation re-solves, events."""
    tasks, solved, mem_solved, verdicts, requests = {}, [], 0, [], []
    for line in (P["box"] / "stream.jsonl").open():
        d = json.loads(line)
        typ = d.get("type")
        if typ == "task":
            r = W.validate_task_line(d)
            tasks[r["pos"]] = r
        elif typ == "inv_solved":
            r = W.validate_task_line(d)
            T._req(isinstance(d.get("name"), str) and T.NAME_RE.match(d["name"]) is not None, "inv name")
            r.update(name=d["name"], via="probation" if d.get("via") == "probation" else "gate")
            solved.append(r)
        elif typ == "inv_solved_memory":
            mem_solved += 1
        elif typ == "verdict":
            verdicts.append(W._num(d.get("gate_cpu")))
        elif typ == "request":
            requests.append(len(d.get("clusters") or []))
    return {"tasks": tasks, "inv_solved": solved, "mem_solved": mem_solved, "gate_cpu": sum(v or 0 for v in verdicts),
            "requests": requests}


def load_rows(P: dict, K: int, B: int) -> list | None:
    f = P["trusted"] / f"scored_eval_K{K}_B{B}.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else None


def inv_index(name: str) -> int:
    return int(name[1:])


def cmd_report(a) -> None:
    S = TaskStore(alt=False)
    unreach = {c: set(eval_ids(S, c)) - earlier_correct(False) for c in CONCEPTS}
    unreach_strict = {c: set(eval_ids(S, c)) - earlier_correct(True) for c in CONCEPTS}
    sys.path.insert(0, str(TRACK / "experiments" / "swm3" / "transfer"))
    import common  # noqa: E402
    ks, budgets = [0, 8, 16, 32], [int(b) for b in a.budgets.split(",")]
    out = {"protocol": {"k": a.k, "ks": ks, "budgets": budgets, "practice": "TARGET_STREAM first K, wake 20k, "
                        "consolidate+sleep and invention round every 8 (R=4, S=1, 2 repairs, v3, probation)",
                        "conditions": {k: v for k, v in CONDS.items()}, "rotation": ROT, "model": MODEL,
                        "group": GROUP},
           "previously_unreachable": {"definition": "EVAL_C queries never correct in /home/user/carc/ws/*/"
                                      "eval_E*_EVAL_C_B*_full.jsonl", "per_concept": {c: len(v) for c, v in
                                                                                      unreach.items()},
                                      "total": sum(len(v) for v in unreach.values()),
                                      "also_never_correct_in_ws_inv_runs": sum(len(v) for v in
                                                                               unreach_strict.values())},
           "runs": {}, "table": {}, "spend": {}}
    for cond in CONDS:
        for c in CONCEPTS:
            run = run_name(cond, c, a.tag)
            P = paths(run)
            if not (P["trusted"] / "manifest.json").exists():
                continue
            man = W.load_json(P["trusted"] / "manifest.json", {})
            st = W.load_json(P["trusted"] / "state.json", {})
            recs = W.load_json(P["trusted"] / "proposals.json", {})
            r0 = man["round0"]
            n0 = man["n_inherited_adopted"]
            new = [r for r in recs.values() if r["round"] > r0]
            inh_prob_adopt = [r for r in recs.values() if r["round"] <= r0 and r.get("via") == "probation"
                              and (r.get("adopted_round") or 0) > r0]
            adopted = [r for r in recs.values() if r.get("verdict") == "adopted" and
                       (r["round"] > r0 or (r.get("adopted_round") or 0) > r0)]
            pr = read_practice(P) if (P["box"] / "stream.jsonl").exists() else None
            spend = common.BUDGET.spent(f"{GROUP}_{run}")
            info = {"cond": cond, "concept": c, "practice_concept": man["practice_concept"], "start": man["start"],
                    "done": bool(st.get("done")), "spend_usd": round(spend, 4),
                    "proposal_usd": round(sum(r.get("usd") or 0 for r in new), 4),
                    "rounds_answered": len({r["round"] for r in new}), "conversations": len(new),
                    "calls": sum(len(r.get("turns", [])) for r in new),
                    "verdicts": dict(Counter(r.get("verdict", "none") for r in new)),
                    "adopted": len(adopted), "adopted_via_gate": sum(1 for r in adopted if r.get("via") != "probation"),
                    "adopted_via_probation_new": sum(1 for r in adopted if r.get("via") == "probation"
                                                     and r["round"] > r0),
                    "adopted_via_probation_inherited": len(inh_prob_adopt),
                    "adopted_list": [{"name": r.get("name"), "signature": f"({', '.join(r['args'])}) -> {r['ret']}",
                                      "doc": str(r.get("doc") or "")[:160], "via": r.get("via", "gate"),
                                      "reason": r.get("reason")} for r in sorted(
                                          adopted, key=lambda r: inv_index(r.get("name") or "n0"))],
                    "practice_wall": st.get("practice_wall")}
            if pr:
                tl = [pr["tasks"][k] for k in sorted(pr["tasks"])]
                info["practice_stream"] = {
                    "n": len(tl), "solved_at_wake": sum(r["solved"] for r in tl),
                    "verified_at_wake": sum(r["in_corpus"] for r in tl),
                    "uses_invented_at_wake": sum(1 for r in tl if r["invented_used"]),
                    "uses_practice_invented_at_wake": sum(1 for r in tl if any(inv_index(n) >= n0
                                                                               for n in r["invented_used"])),
                    "re_solved_by_gate_or_probation": len({r["pos"] for r in pr["inv_solved"]}),
                    "inherited_memory_tasks_re_solved": pr["mem_solved"],
                    "verified_total": len({r["pos"] for r in tl if r["in_corpus"]} |
                                          {r["pos"] for r in pr["inv_solved"] if r["in_corpus"]}),
                    "wake_cpu": round(sum(r["cpu"] or 0 for r in tl), 1), "gate_cpu": round(pr["gate_cpu"], 1)}
            ev = {}
            src_run = P if cond in ("a", "b") else paths(run_name("a", c, a.tag))
            for K in ks:
                for B in budgets:
                    rows = load_rows(src_run if K == 0 else P, K, B)
                    if rows is None:
                        continue
                    ev[f"K{K}|B{B}"] = {
                        "solved": sum(r["solved"] for r in rows), "correct": sum(r["correct_all"] for r in rows),
                        "correct_via_invented": sum(1 for r in rows if r["correct_all"] and r["invented_used"]),
                        "correct_via_practice_invented": sum(1 for r in rows if r["correct_all"] and any(
                            inv_index(n) >= n0 for n in r["invented_used"])),
                        "solved_via_practice_invented": sum(1 for r in rows if r["solved"] and any(
                            inv_index(n) >= n0 for n in r["invented_used"])),
                        "prev_unreachable_correct": sum(1 for r in rows if r["correct_all"] and r["tid"] in
                                                        unreach[c]),
                        "prev_unreachable_correct_strict": sum(1 for r in rows if r["correct_all"] and r["tid"] in
                                                               unreach_strict[c]),
                        "_correct_set": sorted(r["tid"] for r in rows if r["correct_all"])}
            info["eval"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ev.items()}
            info["_ev"] = ev
            out["runs"][f"{cond}|{c}"] = info
    # table: condition x K x budget, per concept and total
    for cond in CONDS:
        for K in ks:
            for B in budgets:
                cell, ok = {}, True
                for c in CONCEPTS:
                    r = out["runs"].get(f"{cond}|{c}")
                    e = (r or {}).get("eval", {}).get(f"K{K}|B{B}")
                    if e is None:
                        ok = False
                        continue
                    cell[c] = e["correct"]
                if cell:
                    cell["total"] = sum(cell[c] for c in CONCEPTS if c in cell) if ok else None
                    out["table"][f"{cond}|K{K}|B{B}"] = cell
    # flips relative to K=0 (query level, counts only)
    for key, info in out["runs"].items():
        ev = info.pop("_ev")
        fl = {}
        for K in ks[1:]:
            for B in budgets:
                if f"K{K}|B{B}" in ev and f"K0|B{B}" in ev:
                    a0, a1 = set(ev[f"K0|B{B}"]["_correct_set"]), set(ev[f"K{K}|B{B}"]["_correct_set"])
                    fl[f"K{K}|B{B}"] = {"gained": len(a1 - a0), "lost": len(a0 - a1)}
        info["flips_vs_K0"] = fl
    # contrasts
    con = {}
    for K in ks:
        for B in budgets:
            def tot(cond):
                return (out["table"].get(f"{cond}|K{K}|B{B}") or {}).get("total")
            ta, tb, tc, td = tot("a"), tot("b"), tot("c"), tot("d")
            con[f"K{K}|B{B}"] = {"a": ta, "b": tb, "c": tc, "d": td,
                                 "a_minus_d": None if ta is None or td is None else ta - td,
                                 "a_minus_c": None if ta is None or tc is None else ta - tc,
                                 "a_minus_b": None if ta is None or tb is None else ta - tb}
    out["contrasts"] = con
    for cond in CONDS:
        out["spend"][cond] = round(sum(v["spend_usd"] for k, v in out["runs"].items() if v["cond"] == cond), 4)
    out["spend"]["group_total_ledger"] = round(common.BUDGET.spent(GROUP), 4)
    RES.mkdir(parents=True, exist_ok=True)
    name = f"ng_inv_leveld{'_' + a.tag if a.tag else ''}.json"
    (RES / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({"table": out["table"], "contrasts": out["contrasts"], "spend": out["spend"],
                      "unreachable": out["previously_unreachable"]}, indent=1))


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["job", "practice", "eval", "all", "report"])
    ap.add_argument("--cond", default="a", choices=sorted(CONDS))
    ap.add_argument("--conds", default="a,d,b,c")
    ap.add_argument("--concept", default="FilledNotFilled", choices=CONCEPTS)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--ks", default="0,8,16,32", help="practice checkpoints to evaluate ('' = none)")
    ap.add_argument("--budgets", default="5000,20000")
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--max-usd", type=float, default=2.9, help="no model call once the p6lvd group spent this")
    ap.add_argument("--wall", type=float, default=4 * 3600.0)
    ap.add_argument("--no-practice", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    a = ap.parse_args()
    for s in ("EVAL_C", "TARGET_STREAM"):
        assert s not in FORBIDDEN_SPLITS
    if a.workers * a.parallel > 2:
        raise SystemExit("at most 2 worker processes")
    {"job": cmd_job, "practice": cmd_practice, "eval": cmd_eval, "all": cmd_all, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
