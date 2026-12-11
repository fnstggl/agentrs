"""Round-2 acceptance runs (results/p2_dev/acceptance/PREREG_round2.md): A, B, E, G-R2, H2, I under the R2.0
protocol, the enforced write policy, run ids ``p2acc_live_<crit>R2_<date>`` and a total cap over round-2 ids.

    python round2.py A   --env ab --llm live --cap 4.65 [--workers 9]      # stream S[0:40]; probes S[52:87] x3:
                                                                            #   learned, fresh, plain
    python round2.py B   --env ab --llm live --cap 0.14                    # from A's bundle: stream + 300 probe steps
    python round2.py E   --env ab --llm live --cap 3.15 [--workers 3]      # S[0:30], 3 ON/OFF stream pairs
    python round2.py G   --env ab --llm live --cap 1.32                    # deployed (A) vs raw replay ($0) + raw probes
    python round2.py G-secondary --env toy --llm fake                      # round-1 rule, L3 over a raw-grown repo
    python round2.py H2-learn | H2-label | H2-measure --env ab --llm live --cap 2.51
    python round2.py I   --env ab --llm live --cap 0.20                    # marketing x10, SIGKILL in L2 of task 5

Sizes default to the pre-registration; ``--size`` overrides them for fake dry runs (e.g. ``--size a_stream=3``).
Every live command refuses unless the ledger is pinned (as acceptance.py) and stops at its cap or the total cap.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import hashlib
import json
import random
import re
import shutil
import signal  # noqa: F401  (documented: the I worker kills itself with SIGKILL)
import subprocess
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import acceptance as acc  # noqa: E402  (pins the ledger and the source path before swm is imported)

from swm2.core import SWMv2  # noqa: E402
from swm2.core.fixtures import fixture_transaction  # noqa: E402
from swm2.knowledge import Repository, compression_report, synth  # noqa: E402
from swm2.knowledge.schema import ValidationError, entries_equal, entry_from_files  # noqa: E402
from swm2.wm.hypothesis import same  # noqa: E402

OUT = acc.OUT / "round2"
SIZES = {  # PREREG_round2.md
    "a_stream": (0, 40), "a_probes": (52, 87),
    "e_stream": (0, 30),
    "h_learn": (0, 40), "h_recall": (40, 50), "h_score": (50, 74), "h_d2": 300,
    "i_tasks": 10, "i_kill": 5,
    "b_probe_steps": 300,
}
ARMS = ("learned", "fresh", "plain")
G_EQUIV_MARGIN = -0.10  # G-R2: cluster CI95 lower bound of deployed - raw must exceed this (set before the run)
G_SIZE_DROP_MIN = 0.30


# ============================================================================================== set-up
def task_list(s: acc.Setup, domain: str) -> list[str]:
    """The domain's dev task names, sorted, shuffled with Random(0) (S for sales, R for hr). Toy: task refs."""
    if s.env == "toy":
        from swm2.envs.toy import ToyShopDev
        return ToyShopDev(n_tasks=120, seed=s.seed).task_refs()
    from swm2.envs.ab import dev_task_names
    names = sorted(x for x in dev_task_names() if x.startswith(domain + "."))
    random.Random(0).shuffle(names)
    return names


def make_dev(s: acc.Setup, names: list[str]) -> Any:
    if s.env == "toy":
        from swm2.envs.toy import ToyShopDev
        return ToyShopDev(n_tasks=120, seed=s.seed)
    from swm2.envs.ab import ABDev
    return ABDev(list(names))


def sl(names: list[str], key: str) -> list[str]:
    a, b = SIZES[key]
    return names[a:b]


def bundle_dir(s: acc.Setup, crit: str) -> Path:
    return s.out / crit / f"{s.env}_{s.llm}"


def plain_config(s: acc.Setup) -> Any:
    """The executor alone under R2.0: no briefing, no wm tool, no world-model notes or predict tool, no procedures,
    no learning. The budget line stays (a harness change every arm gets)."""
    return acc.config(s, use_knowledge_plugin=False, use_wm_plugin=False, wm_predict_tool=False, procedures=False,
                      in_task_learning=False, l2=False, l3_every=0)


def copy_system(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.git.bundle"))


def probe_unit(s: acc.Setup, dev: Any, refs: list[str], root: Path, tag: str, *, make: Any) -> dict[str, Any]:
    """One probe repetition: a system built by ``make(root)`` runs ``refs`` frozen (learn=False), in order."""
    sw = make(root)
    scores: dict[str, float] = {}
    try:
        for ref in refs:
            if acc.stopped(tag):
                break
            r = sw.step(dev, ref, learn=False)
            scores[ref] = float(r["feedback"]["score"])
        return {"scores": scores, "wm": sw.wm if tag == "keep_wm" else None}
    finally:
        sw.close()


def paired(a: dict[str, list[float | None]], b: dict[str, list[float | None]]) -> dict[str, list[float]]:
    """Per task, the differences of repetitions k present in both arms (a_k - b_k)."""
    out: dict[str, list[float]] = {}
    for ref in sorted(set(a) & set(b)):
        d = [x - y for x, y in zip(a[ref], b[ref]) if x is not None and y is not None]
        if d:
            out[ref] = d
    return out


def reading(ci: dict[str, Any]) -> str:
    lo, hi = ci["ci95"][1], ci["ci95"][2]
    if lo != lo:  # nan: no pairs
        return "no pairs"
    return "helps" if lo > 0 else ("hurts" if hi < 0 else "inconclusive")


def arm_mean(x: dict[str, list[float | None]]) -> float | None:
    v = [y for ys in x.values() for y in ys if y is not None]
    return round(sum(v) / len(v), 4) if v else None


def by_rep(units: list[tuple[str, int]], results: list[dict[str, Any]], refs: list[str], R: int
           ) -> dict[str, dict[str, list[float | None]]]:
    out: dict[str, dict[str, list[float | None]]] = {}
    for (arm, k), res in zip(units, results):
        for ref in refs:
            out.setdefault(arm, {}).setdefault(ref, [None] * R)[k] = res["scores"].get(ref)
    return {arm: {r: v for r, v in d.items() if any(x is not None for x in v)} for arm, d in out.items()}


# ============================================================================================== A
def run_A(s: acc.Setup) -> dict[str, Any]:
    b = acc.Bundle(s, "A")
    S = task_list(s, "sales")
    stream_refs, probe_refs = sl(S, "a_stream"), sl(S, "a_probes")
    dev = make_dev(s, stream_refs + probe_refs)
    swm, recs = acc.stream(s, b.root(), stream_refs, dev, "A",
                           bind_skills_component=(s.env == "ab"))
    swm.save(note="A-R2: stream done, before probes")
    n_train = len(swm.wm.store)
    view = swm.repo.view_at(swm.repo.head)
    R = acc.reps()

    def maker(arm: str) -> Any:
        if arm == "learned":
            def mk(root: Path) -> SWMv2:
                copy_system(swm.root, root)
                sw = SWMv2.load(root, **acc.make_llms(s, "A"))
                if s.env == "ab":
                    acc.bind_skills(sw, s, dev, "A")  # admitted skills available to executor in probe
                return sw
        elif arm == "fresh":
            def mk(root: Path) -> SWMv2:
                return SWMv2(root, acc.config(s), **acc.make_llms(s, "A"))
        else:
            def mk(root: Path) -> SWMv2:
                return SWMv2(root, plain_config(s), skills=None, **acc.make_llms(s, "A"))
        return mk

    units = [(arm, k) for k in range(R) for arm in ARMS]  # repetition-major, as in the ablation
    gain: dict[str, Any] = {}

    def run_unit(arm: str, k: int) -> dict[str, Any]:
        root = b.root(f"probe_{arm}_r{k}")
        sw_holder: dict[str, Any] = {}

        def mk(r: Path) -> SWMv2:
            sw_holder["sw"] = maker(arm)(r)
            return sw_holder["sw"]
        res = probe_unit(s, dev, probe_refs, root, "A", make=mk)
        if arm == "learned" and k == 0:  # the predictive ablation reads the first learned repetition's transitions
            gain.update(acc.predictor_gain(sw_holder["sw"].wm, view, n_train))
        return res

    results = acc.parallel([lambda a=a, k=k: run_unit(a, k) for a, k in units], acc.workers())
    scores = by_rep(units, results, probe_refs, R)
    for a in ARMS:
        scores.setdefault(a, {})
    lf = acc.cluster_boot_ci(paired(scores["learned"], scores["fresh"]))
    lp = acc.cluster_boot_ci(paired(scores["learned"], scores["plain"]))
    fp = acc.cluster_boot_ci(paired(scores["fresh"], scores["plain"]))
    # the existing A checks (unchanged)
    kinds = Counter(view.peek(i).kind for i in view.ids())
    by = acc.authors_by_entry(swm)
    ents = [view.peek(i) for i in view.ids()]
    prov_ok = [e.id for e in ents if by.get(e.id, "").startswith("learner/")]
    need_ev = [e for e in ents if e.kind in ("fact", "rule", "mechanism", "example", "episode")]
    ev_ok = [e.id for e in need_ev if e.derived_from and all(swm.resolve(x) for x in e.derived_from)]
    non_learner = sorted({j.get("author") for j in swm.repo.journal()
                          if not str(j.get("author", "")).startswith("learner/")})
    authorship = acc.authorship_report(swm.repo)
    b.export(swm)
    th = acc.THRESHOLDS["A"]
    missing = [k for k in th["kinds_required"] if not kinds.get(k)]
    gain = gain or {"diff_ci95": (float("nan"),) * 3}
    m = {"tasks": len(recs), "stream": [stream_refs[0], stream_refs[-1], len(stream_refs)] if stream_refs else [],
         "kinds": dict(kinds), "missing_kinds": missing, "blocked_kinds": th["kinds_blocked"],
         "learner_provenance_share": round(len(prov_ok) / max(1, len(ents)), 4),
         "evidence_resolves_share": round(len(ev_ok) / max(1, len(need_ev)), 4), "non_learner_authors": non_learner,
         "authorship": {k: authorship[k] for k in ("commits", "by_class", "content_files", "content_by_class",
                                                   "human_content", "no_human_commits", "no_human_content")},
         "ablation_predictive": gain,
         "success_rate": sum(r["feedback"]["success"] for r in recs) / max(1, len(recs)),
         "probe_refs": probe_refs, "probe_scores_by_arm": scores,
         "mean_score_by_arm": {a: arm_mean(scores[a]) for a in ARMS},
         "learned_minus_fresh": {**lf, "reading": reading(lf)},
         "learned_minus_plain": {**lp, "reading": reading(lp)},
         "fresh_minus_plain": {**fp, "reading": reading(fp)},
         "probe_units_complete": {f"{a}_r{k}": len(r["scores"]) for (a, k), r in zip(units, results)}}
    ok = (not missing and m["learner_provenance_share"] >= th["learner_provenance_share"]
          and m["evidence_resolves_share"] >= th["evidence_resolves_share"] and not non_learner
          and authorship["no_human_content"] and gain["diff_ci95"][1] > th["ablation_ci95_lower_gt"])
    return b.write(m, ok, notes=["pass = the round-1 A conditions, unchanged; the task-score result (learned - "
                                 "fresh, cluster CI95, reading rule of PREREG_round2.md) is reported beside it",
                                 "arms: learned (copy of the stream's system), fresh (empty repository, fresh world "
                                 "model, same config), plain (executor alone); every probe is frozen (learn=False) "
                                 "and each repetition runs on its own copy"])


# ============================================================================================== B
B_PROMPT = """You predict the outcome class of one tool call an agent is about to make in a software environment.
You see the task, the calls made so far in this episode with their (truncated) results, and the next call.
Answer with JSON only: {"status": "<one class from the list>", "p": <your probability that this class is right>}.

Outcome classes seen in this environment: {classes}

Task: {task}

Calls so far:
{history}

Next call: {action} {args}"""


def probe_steps(a_dir: Path, n_stream: int) -> list[dict[str, Any]]:
    """Logged steps of A's learned-arm probe episodes (episode number > the stream's), each with its episode's
    agent-visible history (earlier steps: action, args, observation) and the logged world-model prediction."""
    out = []
    for p in sorted(a_dir.glob("probe_learned_r*/episodes/ep*.json")):
        tr = json.loads(p.read_text())
        if int(tr["episode"][2:]) <= n_stream:
            continue
        steps = tr.get("wm", {}).get("steps", [])
        for i, st in enumerate(steps):
            o = (st.get("outcome") or {}).get("status")
            if o is None:
                continue
            out.append({"unit": p.parent.parent.name, "episode": tr["episode"], "ref": tr.get("ref"),
                        "instruction": tr.get("instruction", "")[:1500], "step": i, "key": st.get("key"),
                        "args": st.get("args"), "prediction": st.get("prediction", {}).get("status", {}),
                        "outcome": o, "history": [{"key": h.get("key"), "args": h.get("args"),
                                                   "obs": str(h.get("obs", ""))[:300]} for h in steps[:i]]})
    return out


def _logloss(p_top: float | None, top: Any, o: Any, k: int) -> float:
    """Bits for the observed class when only the top class and its probability are known (the rest spread evenly
    over the other k-1 classes): the approximation used for both predictors."""
    import math
    p = min(max(float(p_top if p_top is not None else 1.0 / k), 1e-3), 1 - 1e-3)
    q = p if (top is not None and same(top, o)) else (1 - p) / max(1, k - 1)
    return -math.log2(max(q, 1e-6))


def run_B(s: acc.Setup) -> dict[str, Any]:
    b = acc.Bundle(s, "B")
    a_dir = bundle_dir(s, "A")
    if not (a_dir / "summary.json").exists():
        raise SystemExit(f"B needs A's finished bundle at {a_dir}")
    copy_system(a_dir / "system", b.root("system_from_A"))
    swm = SWMv2.load(b.root("system_from_A"), **acc.make_llms(s, "B"))
    pre = acc.wm_stream_metrics(swm)
    n_stream = int(swm.state["n_episodes"])
    steps = probe_steps(a_dir, n_stream)
    rng = random.Random(0)
    sample = rng.sample(steps, min(SIZES["b_probe_steps"], len(steps)))
    classes = sorted({str(st.outcome.get("status")) for st in swm.wm.store.transitions
                      if st.outcome.get("status") is not None} | {str(x["outcome"]) for x in steps})
    k = max(2, len(classes))
    llm = swm.executor_llm  # guarded, metered, run id p2acc_live_BR2_<date> (fake: the scripted executor)

    def predict(x: dict[str, Any]) -> dict[str, Any]:
        if acc.stopped("B"):
            return {"status": None, "p": None, "error": "stopped"}
        hist = "\n".join(f"- {h['key']} {json.dumps(h['args'], default=str)[:300]} -> {h['obs']}"
                         for h in x["history"][-12:]) or "(none)"
        prompt = (B_PROMPT.replace("{classes}", ", ".join(classes)).replace("{task}", x["instruction"])
                  .replace("{history}", hist).replace("{action}", str(x["key"]))
                  .replace("{args}", json.dumps(x["args"], default=str)[:600]))
        try:
            r = llm.chat([{"role": "user", "content": prompt}], purpose="b_llm_predictor", max_tokens=120,
                         json_mode=True)
        except Exception as e:  # noqa: BLE001 -- a refused or failed call is recorded, never imputed
            return {"status": None, "p": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        m = re.search(r"\{.*\}", r.text or "", re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
        return {"status": d.get("status"), "p": d.get("p"), "raw": (r.text or "")[:200]}

    preds = acc.parallel([lambda x=x: predict(x) for x in sample], acc.workers())
    rows = []
    for x, pr in zip(sample, preds):
        wm_v, wm_p = x["prediction"].get("value"), x["prediction"].get("p")
        try:
            llm_p = float(pr["p"]) if pr.get("p") is not None else None
        except (TypeError, ValueError):
            llm_p = None
        rows.append({"unit": x["unit"], "episode": x["episode"], "step": x["step"], "key": x["key"],
                     "outcome": x["outcome"], "wm": wm_v, "wm_p": wm_p,
                     "wm_correct": wm_v is not None and same(wm_v, x["outcome"]),
                     "llm": pr.get("status"), "llm_p": llm_p, "llm_error": pr.get("error"),
                     "llm_correct": pr.get("status") is not None and same(pr.get("status"), x["outcome"]),
                     "wm_bits": round(_logloss(wm_p, wm_v, x["outcome"], k), 4),
                     "llm_bits": round(_logloss(llm_p, pr.get("status"), x["outcome"], k), 4)})
    answered = [r for r in rows if r["llm_error"] is None]
    n = len(answered)
    probe = {"steps_available": len(steps), "sampled": len(sample), "llm_answered": n,
             "llm_unparsed": sum(1 for r in answered if r["llm"] is None),  # counted as wrong
             "wm_accuracy": round(sum(r["wm_correct"] for r in answered) / n, 4) if n else None,
             "llm_accuracy": round(sum(r["llm_correct"] for r in answered) / n, 4) if n else None,
             "wm_logloss_bits": round(sum(r["wm_bits"] for r in answered) / n, 4) if n else None,
             "llm_logloss_bits": round(sum(r["llm_bits"] for r in answered) / n, 4) if n else None,
             "diff_wm_minus_llm_ci95": acc.boot_ci([float(r["wm_correct"]) - float(r["llm_correct"])
                                                    for r in answered]),
             "classes": classes}
    (b.dir / "probe_predictions.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    S = task_list(s, "sales")
    dev = make_dev(s, sl(S, "a_probes")[:3])
    cf = acc.counterfactuals(swm, dev, sl(S, "a_probes")[:3])
    swm.close()
    pq = pre["prequential"]
    acc_gt_llm = probe["wm_accuracy"] is not None and probe["llm_accuracy"] is not None \
        and probe["wm_accuracy"] > probe["llm_accuracy"]
    meas = {"tasks": n_stream, **pre, "counterfactual": cf, "probe_transitions": probe,
            "accuracy_gt_llm": acc_gt_llm}
    ok = (pq["wm_accuracy"] > pq["frequency_accuracy"] and pq["wm_logloss_bits"] < pq["frequency_logloss_bits"]
          and cf["checked"] >= 1 and cf["correct"] >= 1 and acc_gt_llm)
    return b.write(meas, ok, notes=["from A-R2's learned system ($0) and the steps of its learned-arm probe copies; "
                                    "LLM predictor: one ds-flash call per sampled step (task, earlier calls of the "
                                    "episode with truncated results, the next call, the observed class list)",
                                    "log-loss for both predictors from the top class and its stated probability "
                                    "(the rest spread evenly): an approximation"])


# ============================================================================================== G-R2
@contextlib.contextmanager
def raw_write_path() -> Any:
    """The round-1 learner write path, for the raw-accumulation counterfactual: inside this block the learner tools'
    Round-2 hygiene (``write_refusal``, ``check_claim``, write-time duplicate detection, promotion gating) is
    switched off in this process. Nothing on disk changes; the tools' code is not edited."""
    from swm2.learner import tools as T
    saved = {k: getattr(T, k) for k in ("write_refusal", "check_claim", "write_duplicates", "_promotion_reasons")}
    T.write_refusal = lambda *a, **k: None
    T.check_claim = lambda *a, **k: None
    T.write_duplicates = lambda *a, **k: []
    T._promotion_reasons = lambda *a, **k: []
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(T, k, v)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def _show(repo: Path, rev: str, path: str) -> str | None:
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _entries_at(repo: Path, sha: str) -> list[Any]:
    out = []
    for line in _git(repo, "diff-tree", "-r", "--no-commit-id", "--name-status", sha).splitlines():
        st, path = line.split("\t", 1)
        if st == "D" or not path.startswith("entries/") or not path.endswith(".md"):
            continue
        out.append(entry_from_files(_show(repo, sha, path), _show(repo, sha, path[:-3] + ".payload.json"), where=path))
    return out


def _entry_before(repo: Path, sha: str, e: Any) -> Any:
    path = f"entries/{e.kind}/{e.id}.md"
    md = _show(repo, sha + "^", path)
    return entry_from_files(md, _show(repo, sha + "^", path[:-3] + ".payload.json"), where=path) if md else None


REPLAY_TOOLS = ("kn_add", "kn_confirm", "kn_contradict", "kn_supersede", "kn_open_question", "kn_close_question",
                "kn_record_contradiction", "kn_write_procedure")


def replay_raw(deployed_root: Path, calls: list[dict[str, Any]], raw_root: Path) -> dict[str, Any]:
    """The raw-accumulation counterfactual of a learned system ($0, no LLM), following
    archaeology/raw/P2_round2_knowledge/replay_A.py: per episode in stream order, L0's files verbatim, then every
    logged L2 write call re-issued with its original arguments through the learner tools on the round-1 write path
    (``raw_write_path``), ids mapped original -> raw; no L3. Caveat: the live learner adapted to refusals (e.g. a
    question after an [outcome] refusal); here both the refused write and the adaptation take effect."""
    from swm2.learner.procedure_tools import procedure_tools
    from swm2.learner.tools import LearnContext, knowledge_tools
    tmp = Path(tempfile.mkdtemp(prefix="g-r2-"))
    orig = tmp / "orig"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(deployed_root / "knowledge"), str(orig)], check=True)
    cfg = {k: v for k, v in json.loads((orig / "repo.json").read_text()).items() if k not in ("format",)}
    cfg["write_policy"] = "off"
    dep = SWMv2.load(deployed_root, executor_llm=None, learner_llm=None, l1_llm=None)
    info = {}
    for p in sorted((deployed_root / "episodes").glob("ep*.json")):
        d = json.loads(p.read_text())
        if not d.get("l2"):
            continue  # probe episodes (learn=False) have no learner session
        info[d["episode"]] = {"t": int(d["t"]), "l0": d["l0"]["commit"], "scope": d["scope"],
                              "evidence_id": d["evidence_id"]}
    knowledge = raw_root / "knowledge"
    repo = Repository.init(knowledge, config=cfg)
    id_map: dict[str, str | None] = {}
    counts: Counter = Counter()
    with raw_write_path():
        for ep in sorted(info):
            t, sha = info[ep]["t"], info[ep]["l0"]
            with repo.transaction(f"L0 episode {ep} (raw replay)", t=t, author="learner/L0") as tx:
                for e in _entries_at(orig, sha):
                    now = tx.peek(e.id)
                    if now is not None:
                        before = _entry_before(orig, sha, e)
                        if before is not None and not entries_equal(now, before):
                            counts["l0_skipped_diverged"] += 1
                            continue
                    tx.put(e)
                errs = tx.validate()
                if any("docket full" in x for x in errs):
                    for i in list(tx.staged_ids()):
                        q = tx.peek(i)
                        if q is not None and q.kind == "question" and q.question.state == "open" \
                                and tx.base.peek(i) is None:
                            q = tx.get(i)
                            q.question.state = "deferred"
                            tx.put(q)
                            counts["l0_deferred_for_cap"] += 1
                    errs = tx.validate()
                if errs:
                    raise ValidationError(errs)
            lc = LearnContext(repo=repo, wm=dep.wm, resolve=dep.resolve, level="L2", t=t,
                              episode=info[ep]["evidence_id"], scope=info[ep]["scope"], session_id=f"{ep}-raw",
                              max_writes=dep.config.l2_max_writes)
            tools = {x.name: x for x in knowledge_tools(lc) + procedure_tools(lc)}
            for c in calls:
                if c.get("level") != "L2" or c.get("episode") != ep or c.get("tool") not in REPLAY_TOOLS:
                    continue
                if str(c.get("result", "")).startswith("tool-call budget"):
                    counts["not_reissued_budget"] += 1
                    continue
                a = json.loads(json.dumps(c.get("args") or {}))
                a.pop("same_as", None)  # R2.2 arguments the round-1 write path did not have
                a.pop("distinct_from", None)
                for key in ("id", "old_id"):
                    if id_map.get(a.get(key)) is not None:
                        a[key] = id_map[a[key]]
                if isinstance(a.get("about"), list):
                    a["about"] = [id_map.get(x) or x for x in a["about"]]
                r = tools[c["tool"]].handler(None, a)
                counts[f"{c['tool']}:{'ok' if r.ok else 'failed'}"] += 1
                counts[f"originally {'ok' if c.get('ok') else 'failed'} -> {'ok' if r.ok else 'failed'}"] += 1
                orig_res = str(c.get("result", ""))
                orig_id = None  # an id the original call created (not a merge target that exists in both)
                if c.get("ok") and (orig_res.startswith("added [") or orig_res.startswith("wrote procedure")
                                    or c["tool"] == "kn_supersede"):
                    orig_id = _written_id(c["tool"], orig_res)
                if orig_id and c["tool"] in ("kn_add", "kn_write_procedure", "kn_supersede"):
                    id_map[orig_id] = _written_id(c["tool"], r.observation) if r.ok else None
    dep.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"episodes": len(info), "calls": dict(counts), "head": repo.head}


def _first_id(text: str) -> str | None:
    m = re.search(r"\[([a-z][\w.:-]*)\]", text)
    if m:
        return m.group(1)
    m = re.search(r"wrote procedure (\S+)", text)
    return m.group(1) if m else None


def _written_id(tool: str, obs: str) -> str | None:
    if tool == "kn_supersede":
        ids = re.findall(r"\[([^\]]+)\]", obs)
        return ids[1] if len(ids) > 1 else (ids[0] if ids else None)
    return _first_id(obs)


def raw_system(deployed_root: Path, raw_root: Path, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """A runnable raw-arm system: the deployed system's files (world model, checkpoint, episodes) with its
    knowledge repository replaced by the raw replay; the checkpoint points at the raw head."""
    copy_system(deployed_root, raw_root)
    shutil.rmtree(raw_root / "knowledge")
    rep = replay_raw(deployed_root, calls, raw_root)
    repo = Repository.open(raw_root / "knowledge")
    for ck in ("ckpt", "ckpt.new", "ckpt.old"):
        p = raw_root / ck / "state.json"
        if p.exists():
            st = json.loads(p.read_text())
            st["repo_head"], st["repo_tree"] = repo.head, repo.tree_id()
            st.setdefault("config", {})["knowledge_write_policy"] = None
            p.write_text(json.dumps(st, default=str, indent=1, sort_keys=True))
    return rep


def removed_recoverable(repo_root: Path) -> dict[str, Any]:
    """What the deployed repository no longer serves, and whether git still holds it.

    * not active at head (retired, superseded, merged, or a restatement kept as a retired copy at write time): the
      entry's file is still in the head tree, so it is readable; ``by_reason`` counts status and consolidation mark;
    * deleted: an entry file present in some commit and absent at head, recoverable from the last commit that had it.
    """
    repo = Repository.open(repo_root)
    head = repo.view_at(repo.head)
    nonactive = [i for i in head.ids() if not head.peek(i).active]
    readable = [i for i in nonactive if head.peek(i) is not None]
    ever = {ln.strip() for ln in _git(repo_root, "log", "--format=", "--name-only", "--", "entries").splitlines()
            if ln.strip().endswith(".md")}
    at_head = {ln.strip() for ln in _git(repo_root, "ls-tree", "-r", "--name-only", "HEAD", "entries").splitlines()}
    deleted = sorted(ever - at_head)
    lost = []
    for path in deleted:
        sha = _git(repo_root, "log", "-1", "--format=%H", "--", path).strip()
        if not sha or _show(repo_root, sha + "^", path) is None:
            lost.append(path)
    why = Counter(f"{head.peek(i).status}: {str((head.peek(i).meta or {}).get('consolidated', '-')).split(':')[0]}"
                  for i in nonactive)
    return {"removed": len(nonactive) + len(deleted), "not_active_at_head": len(nonactive), "by_reason": dict(why),
            "deleted_files": len(deleted), "recoverable": len(readable) + len(deleted) - len(lost),
            "not_recoverable": sorted(set(nonactive) - set(readable)) + lost}


def run_G(s: acc.Setup) -> dict[str, Any]:
    b = acc.Bundle(s, "G")
    a_dir = bundle_dir(s, "A")
    a_sum = json.loads((a_dir / "summary.json").read_text())
    calls = [json.loads(x) for x in (a_dir / "learner_calls.jsonl").read_text().splitlines() if x.strip()]
    calls = [c for c in calls if c.get("run") == "system"]
    copy_system(a_dir / "system", b.root("deployed"))
    rep = raw_system(b.root("deployed"), b.root("raw"), calls)
    dep_repo = Repository.open(b.root("deployed") / "knowledge")
    raw_repo = Repository.open(b.root("raw") / "knowledge")
    comp = compression_report(raw_repo.view_at(raw_repo.head), dep_repo.view_at(dep_repo.head), op="G-R2")
    e_drop = 1 - comp.after["active"] / max(1, comp.before["active"])
    t_drop = 1 - comp.after["tokens"] / max(1, comp.before["tokens"])
    rec = removed_recoverable(b.root("deployed") / "knowledge")
    refused = acc.write_refusals(a_dir)
    # probes: the raw arm x reps on copies; the deployed arm reuses A-R2's learned-arm probe scores
    probe_refs = a_sum["measured"]["probe_refs"]
    dev = make_dev(s, probe_refs)
    R = acc.reps()

    def mk(root: Path) -> SWMv2:
        copy_system(b.root("raw"), root)
        return SWMv2.load(root, **acc.make_llms(s, "G"))
    units = [("raw", k) for k in range(R)]
    results = acc.parallel([lambda k=k: probe_unit(s, dev, probe_refs, b.root(f"probe_raw_r{k}"), "G", make=mk)
                            for _, k in units], acc.workers())
    raw_scores = by_rep(units, results, probe_refs, R).get("raw", {})
    dep_scores = {r: v for r, v in a_sum["measured"]["probe_scores_by_arm"]["learned"].items()}
    eq = acc.cluster_boot_ci(paired(dep_scores, raw_scores))
    meas = {"deployed": {"entries": comp.after["active"], "tokens": comp.after["tokens"]},
            "raw": {"entries": comp.before["active"], "tokens": comp.before["tokens"]},
            "entries_drop": round(e_drop, 4), "tokens_drop": round(t_drop, 4),
            "removed_from_deployed": rec, "refused_at_write_in_A": {k: v for k, v in refused.items()
                                                                     if k != "sample"},
            "replay": rep, "probe_scores": {"deployed": dep_scores, "raw": raw_scores},
            "mean_score": {"deployed": arm_mean(dep_scores), "raw": arm_mean(raw_scores)},
            "deployed_minus_raw": eq, "equivalence_margin": G_EQUIV_MARGIN, "size_drop_min": G_SIZE_DROP_MIN}
    ok = (e_drop >= G_SIZE_DROP_MIN and t_drop >= G_SIZE_DROP_MIN and eq["ci95"][1] == eq["ci95"][1]
          and eq["ci95"][1] > G_EQUIV_MARGIN and not rec["not_recoverable"])
    return b.write(meas, ok, notes=["G-R2 (system level): deployed = A-R2's learned system (enforced write policy "
                                    "+ L3); raw = the same stream's logged learner write calls replayed at $0 on the "
                                    "round-1 write path (no hygiene) with no L3; both keep the deployed world model",
                                    "caveat: the live learner adapted to refusals; the replay applies the refused "
                                    "write and the adaptation alike",
                                    "refused writes never entered the repository: they are logged in A's "
                                    "learner_calls.jsonl, not in git"])


def run_G_secondary(s: acc.Setup) -> dict[str, Any]:
    """Round 1's rule, mechanics only: L3 alone over a toy repository grown on the round-1 write path."""
    with raw_write_path():
        return acc.crit_G(s)


# ============================================================================================== H2
def d2_entries(n: int, seed: int = 11) -> list[Any]:
    """D2: ``n`` generated synth entries (seed 11) re-scoped to ab/hr and its sub-scopes, ids prefixed ``d2-``;
    active claim entries without links (so none points outside the fixture)."""
    pool = [e for e in synth.generate(seed=seed).entries
            if e.kind in ("fact", "rule", "example", "mechanism") and e.active and not any(e.links.values())
            and not e.superseded_by]
    pick = random.Random(seed).sample(pool, min(n, len(pool)))
    out = []
    for e in pick:
        x = e.copy()
        x.id = "d2-" + e.id
        paths = []
        for p in (e.scope.paths or [""]):
            parts = [q for q in p.split("/") if q]
            paths.append("/".join(["ab", "hr"] + parts[1:]))
        x.scope = type(e.scope)(paths=paths, when=e.scope.when, not_when=e.scope.not_when)
        out.append(x)
    return out


def h2_paths(s: acc.Setup) -> tuple[list[str], Any]:
    R = task_list(s, "hr")
    dev = make_dev(s, sl(R, "h_learn") + sl(R, "h_recall") + sl(R, "h_score"))
    return R, dev


def _served(sw_repo: Any, scope_of: Any, tasks: list[Any], budget: int, now_t: int | None,
            bm25: str | None = None) -> list[Any]:
    out = []
    for t in tasks:
        v = sw_repo.view_at(sw_repo.head)
        if bm25:
            v.config["bm25_stats"] = bm25
        out.append(v.package(task=str(t.instruction)[:2000], scope=scope_of(t), budget_tokens=budget, now_t=now_t,
                             include_reach=True))
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_H2(s: acc.Setup, phase: str) -> dict[str, Any]:
    b = acc.Bundle(s, "H2", resume=phase != "learn")
    R, dev = h2_paths(s)
    th = acc.THRESHOLDS["H"]
    small_root = b.root("system_small")
    if phase == "learn":
        swm, recs = acc.stream(s, small_root, sl(R, "h_learn"), dev, "H")
        swm.save(note="H2: small system frozen")
        out = {"tasks": len(recs), "knowledge_head": swm.repo.head, "content_digest": swm.repo.content_digest(),
               "t": int(swm.state["t"])}
        swm.close()
        (b.dir / "learn.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return {"status": "learned", "measured": out}
    st = json.loads((small_root / "ckpt" / "state.json").read_text())
    now_t = int(st["t"])  # as KnowledgePlugin in round-1 H
    recall_tasks = [dev.make(r, int(st["t"]))[1] for r in sl(R, "h_recall")]
    if phase == "label":
        if (b.dir / "gold.json").exists():
            raise SystemExit("gold.json exists: labels are written once")
        repo = Repository.open(small_root / "knowledge")
        pk = _served(repo, dev.scope, recall_tasks, th["briefing_budget_tokens"], now_t)
        gold = [[i for i in p.catalog_ids if repo.view.peek(i) and repo.view.peek(i).kind != "episode"] for p in pk]
        (b.dir / "gold.json").write_text(json.dumps({"recall_refs": sl(R, "h_recall"), "gold": gold}, indent=1))
        out = {"gold_sha256": _sha(b.dir / "gold.json"), "knowledge_head": repo.head,
               "gold_sizes": [len(g) for g in gold]}
        (b.dir / "label.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return {"status": "labelled", "measured": out}
    # ------------------------------------------------------------------------------------------ measure
    lab = json.loads((b.dir / "label.json").read_text())
    if lab["gold_sha256"] != _sha(b.dir / "gold.json"):
        raise SystemExit("gold.json differs from the hash recorded at labelling: refused")
    gold_d = json.loads((b.dir / "gold.json").read_text())
    gold = gold_d["gold"]
    d1 = [e for e in synth.generate(seed=7).entries if e.kind != "question"]
    d2 = d2_entries(SIZES["h_d2"])

    def build(name: str, fixture: list[Any]) -> Path:
        root = b.root(name)
        copy_system(small_root, root)
        sw = SWMv2.load(root, executor_llm=None, learner_llm=None, l1_llm=None, is_read=acc.env_is_read(s))
        fx = [e for e in fixture if sw.repo.view.peek(e.id) is None]
        with fixture_transaction(sw.repo, f"H2: synthetic distractors ({name})", author="fixture:H") as tx:
            for e in fx:
                tx.add(e)
        sw.save(note=f"H2 distractors {name}")
        sw.close()
        return root

    def recall_of(root: Path, bm25: str | None = None) -> dict[str, Any]:
        repo = Repository.open(root / "knowledge")
        pk = _served(repo, dev.scope, recall_tasks, th["briefing_budget_tokens"], now_t, bm25)
        rec = [len(set(g) & set(p.catalog_ids)) / len(g) for g, p in zip(gold, pk) if g]
        return {"entries": len(repo.view.ids()), "max_briefing_tokens": max((p.tokens for p in pk), default=0),
                "recall": [round(x, 4) for x in rec], "mean_recall": round(sum(rec) / len(rec), 4) if rec else None}

    large = build("system_large", d1 + d2)
    prim = recall_of(large)
    secondary = {"global_stats": recall_of(large, "global"),
                 "d1_only": recall_of(build("system_d1", d1)), "d2_only": recall_of(build("system_d2", d2))}
    sm = SWMv2.load(small_root, executor_llm=None, learner_llm=None, l1_llm=None, is_read=acc.env_is_read(s))
    secondary["conform_variant"] = acc.conform_variant(
        sm, d1 + d2, b.root("system_large_conform"),
        lambda sw: _served(sw.repo, dev.scope, recall_tasks, th["briefing_budget_tokens"], now_t), gold)
    sm.close()
    auth = acc.authorship_classes(Repository.open(large / "knowledge"))
    # paired score probes: small and large, reps on copies
    score_refs = sl(R, "h_score")
    Rn = acc.reps()
    units = [(arm, k) for k in range(Rn) for arm in ("small", "large")]

    def mk_for(arm: str) -> Any:
        src = small_root if arm == "small" else large

        def mk(root: Path) -> SWMv2:
            copy_system(src, root)
            return SWMv2.load(root, **acc.make_llms(s, "H"))
        return mk
    results = acc.parallel([lambda a=a, k=k: probe_unit(s, dev, score_refs, b.root(f"probe_{a}_r{k}"), "H",
                                                        make=mk_for(a)) for a, k in units], acc.workers())
    sc = by_rep(units, results, score_refs, Rn)
    sc.setdefault("small", {})
    sc.setdefault("large", {})
    ci = acc.cluster_boot_ci(paired(sc["large"], sc["small"]))
    ms, ml = arm_mean(sc["small"]), arm_mean(sc["large"])
    meas = {"entries_large": prim["entries"], "max_briefing_tokens_large": prim["max_briefing_tokens"],
            "recall": prim["recall"], "mean_recall": prim["mean_recall"], "gold_sha256": _sha(b.dir / "gold.json"),
            "score_small": ms, "score_large": ml, "large_minus_small": ci, "score_scores": sc,
            "fixture": {"d1": len(d1), "d2": len(d2), "author": "fixture:H", "statuses": "as generated"},
            "authorship_large": auth, "secondary": secondary}
    ok = (prim["entries"] >= th["repo_entries_min"] and prim["max_briefing_tokens"] <= th["briefing_budget_tokens"]
          and prim["mean_recall"] is not None and prim["mean_recall"] >= th["recall_min"]
          and ms is not None and ml is not None and ml >= ms - th["score_margin"])
    return b.write(meas, ok, notes=["gold = non-episode entries the frozen small system served per recall probe "
                                    "(label phase, before any distractor existed)",
                                    "distractors: D1 synth seed 7 + D2 300 synth seed 11 re-scoped to ab/hr; test "
                                    "fixtures inserted with git author fixture:H, generated statuses kept",
                                    "secondary ($0): global BM25 statistics, D1 only, D2 only, and the fixture "
                                    "conformed to the write policy"])


# ============================================================================================== I
def run_I(s: acc.Setup) -> dict[str, Any]:
    b = acc.Bundle(s, "I")
    w = HERE.parent / "r2_stream_worker.py"
    M = task_list(s, "marketing")[: SIZES["i_tasks"]]
    root = b.root("system")
    dg = b.dir / "digests.jsonl"
    common = [sys.executable, str(w), str(root), "--env", s.env, "--llm", s.llm, "--refs", json.dumps(M),
              "--digests", str(dg), "--run-id", f"{acc.LIVE_PREFIX}I{acc.RUN_TAG}_{acc.RUN_DATE}",
              "--cap", str(acc.ARGS.live_cap), "--total-cap", str(acc.ARGS.total_cap), "--run-tag", acc.RUN_TAG,
              "--write-policy", acc.ARGS.write_policy or "off"]
    r1 = subprocess.run(common + ["--kill-episode", str(SIZES["i_kill"])], timeout=7200)
    r2 = subprocess.run(common, timeout=7200)
    rows = [json.loads(x) for x in dg.read_text().splitlines()]
    saved = [x for x in rows if x["event"] == "saved"]
    i_res = next((i for i, x in enumerate(rows) if x["event"] == "start" and x["resumed"]), None)
    res: dict[str, Any] = {"killed_rc": r1.returncode, "resumed_rc": r2.returncode, "refs": M}
    if i_res is not None:
        start = rows[i_res]
        killed_last = [x for x in rows[:i_res] if x["event"] == "saved"][-1]
        keys = acc.THRESHOLDS["I"]["digests_equal"]
        eq = {k: start["digests"][k] == killed_last["digests"][k] for k in keys}
        eq["repo_head"] = start["digests"]["repo_head"] == killed_last["digests"]["repo_head"]
        res.update(restart_pos=start["pos"], equal_at_restart=eq, final_pos=saved[-1]["pos"] if saved else None)
        jr = [json.loads(x) for x in (root / "journal.jsonl").read_text().splitlines()]
        res["repo_restored"] = [j.get("repo_restored") for j in jr if j.get("kind") == "resume"]
        res["killed_in_l2_of"] = next((x.get("episode") for x in rows if x["event"] == "kill"), None)
    from swm2.core.system import export_repo_history
    export_repo_history(root / "knowledge", root)
    ok = bool(i_res is not None and r1.returncode == -9 and r2.returncode == 0
              and all(res["equal_at_restart"].values()) and res["final_pos"] == len(M))
    return b.write(res, ok, notes=[f"one stream SIGKILLed inside the L2 session of task {SIZES['i_kill']} (when "
                                   "that session asks for its second learner turn), then resumed from its "
                                   "checkpoint; equality at restart and stream continuity (no uninterrupted "
                                   "reference run: live outputs differ)"])


# ============================================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("crit", choices=["A", "B", "E", "G", "G-secondary", "H2-learn", "H2-label", "H2-measure", "I"])
    ap.add_argument("--env", default="ab", choices=["toy", "ab"])
    ap.add_argument("--llm", default="fake", choices=["fake", "live"])
    ap.add_argument("--date", default="")
    ap.add_argument("--cap", type=float, default=0.05, help="USD cap of this criterion's run id (live)")
    ap.add_argument("--total-cap", type=float, default=12.00, help="USD cap over all round-2 run ids (live)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--size", action="append", default=[], help="dry runs: key=a:b or key=n (see SIZES)")
    ap.add_argument("--run-tag", default="R2", help="round tag appended to run ids (default R2; use R3 for round-3)")
    ap.add_argument("--allow-peak", action="store_true", help="allow DeepSeek peak-hour calls (counted)")
    a = ap.parse_args(argv)
    for kv in a.size:
        k, v = kv.split("=", 1)
        SIZES[k] = tuple(int(x) for x in v.split(":")) if ":" in v else int(v)
    acc.ARGS = argparse.Namespace(live_cap=a.cap, total_cap=a.total_cap, allow_peak=getattr(a, "allow_peak", False),
                                  reps=a.reps, workers=a.workers, max_turns=None, max_actions=None,
                                  write_policy="enforce", from_root="", resume=False, probes=2)
    acc.RUN_DATE = a.date or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    acc.RUN_TAG = a.run_tag
    if a.llm == "live":
        from swm.llm import DEFAULT_LEDGER
        if DEFAULT_LEDGER != acc.LEDGER or not DEFAULT_LEDGER.is_file():
            raise SystemExit(f"refused: swm.llm books to {DEFAULT_LEDGER}, not the track ledger {acc.LEDGER}")
        if dt.datetime.now(dt.timezone.utc).hour in acc.PEAK_HOURS and not getattr(a, "allow_peak", False):
            raise SystemExit("refused: DeepSeek peak hours (01-04, 06-10 UTC); use --allow-peak to override")
    n_default = {"A": SIZES["a_stream"][1], "E": SIZES["e_stream"][1]}.get(a.crit, 3)
    s = acc.Setup(a.env, a.llm, n_default, 0, "sales", Path(a.out), probes=2, offset=0)
    if a.crit == "G-secondary":  # round 1's toy set-up: 30 tasks, repository grown with the policy off
        acc.ARGS.write_policy = "off"
        s.n = 30
    if a.crit == "E":
        acc.ARGS.resume = False
        S = task_list(s, "sales")
        s.n = len(sl(S, "e_stream"))
    try:
        r = {"A": run_A, "B": run_B, "E": acc.crit_E, "G": run_G, "G-secondary": run_G_secondary,
             "I": run_I}.get(a.crit)
        if r is not None:
            out = r(s)
        else:
            out = run_H2(s, a.crit.split("-", 1)[1])
    finally:
        SWMv2.close_all()
    print(f"{a.crit}: {out.get('status')} {json.dumps(out.get('measured', {}), default=str)[:400]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
