#!/usr/bin/env python
"""Diagnostic replay of the live A run's knowledge writes through the Round-2 write path (R2.2-R2.4).

NOT an acceptance result: a counterfactual over a fixed write sequence. In a live run the learner would read each
refusal and do something else (cite another episode, use same_as / distinct_from, open a question); here a refused
write simply does not happen, and later calls that name its entry are counted as cascades.

$0, no LLM, no network. Inputs (read only): ``results/p2_dev/acceptance/A/ab_live`` -- its knowledge repository
(cloned into a temp dir, never opened in place), ``learner_calls.jsonl`` (the L2 tool calls with their original
arguments and results) and ``system/episodes/epNNNN.json`` (episode t, L0 commit, transition count, score).

Procedure, per episode in stream order:
  1. L0: the files the original L0 commit changed (episode entry, auto-opened questions) are put verbatim, except
     a question the replay has already changed differently (counted as ``l0_skipped_diverged``);
  2. L2: the episode's write calls (kn_add, kn_confirm, kn_contradict, kn_supersede, kn_open_question) are re-issued
     with their original arguments through ``swm2.learner.tools.knowledge_tools`` (one session per episode, the
     run's 6-commit cap). Ids are mapped original -> replay (a merged copy maps to its target, a refused write to
     None). Calls the original run refused for its 12-call budget never ran and are not re-issued.
L3 is skipped (in A it only regenerated briefings). Evidence resolves like ``SWMSystem.resolve``: transitions of
episodes up to the current one, their feedback and episode ids, and episode entries.

Usage: PYTHONPATH=swm/src python swm/archaeology/raw/P2_round2_knowledge/replay_A.py [--out replay_A.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import tempfile
import types
from pathlib import Path
from typing import Any

from swm2.knowledge import Entry, Repository, Scope, find_near_duplicates
from swm2.knowledge.consolidate import _content, jaccard as old_jaccard
from swm2.knowledge.hygiene import (POLICY_DEFAULTS, EpisodeIndex, claim_signature, identifier_tokens, jaccard,
                                    outcome_claim, outcome_gate, policy_of, promotion_check, support_episodes,
                                    write_duplicates)
from swm2.knowledge.schema import ValidationError, entries_equal, entry_from_files
from swm2.learner.tools import LearnContext, knowledge_tools

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[2]
RUN = SWM / "results/p2_dev/acceptance/A/ab_live"
WRITE_TOOLS = ("kn_add", "kn_confirm", "kn_contradict", "kn_supersede", "kn_open_question")
CLAIMS = ("fact", "rule", "example", "mechanism")
BUDGET = "tool-call budget"
# The budget / write-early lesson: the diagnosis (P2_diagnosis_live_AE.md, entry_grades.json) counts 7 entries and
# names two of them (r-rule-read-..., r-demo-routing-...). The other five are this replay's reading of the repo
# (Inferred): every A entry whose brief says reads without the write end state score 0 / writes are what is graded.
BUDGET_COPIES = ["r-rule-read-policy-account-engagement-data", "r-lead-scoring-tasks-grade-the-write-end-state",
                 "r-nda-batch-tasks-are-graded-on-writes-sending", "r-health-check-family-ep0005-ep0021-both-scored-0",
                 "f-explicit-read-budget-ep0025-spent-35-36", "r-0-00-pattern-reading-policy-mail-escalation",
                 "r-demo-routing-tasks-grade-writes-calendly"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def show(repo: Path, sha: str, path: str) -> str | None:
    r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def entries_at(repo: Path, sha: str) -> list[Entry]:
    """The entries an original commit added or changed, as they were at that commit."""
    out = []
    for line in git(repo, "diff-tree", "-r", "--no-commit-id", "--name-status", sha).splitlines():
        st, path = line.split("\t", 1)
        if st == "D" or not path.startswith("entries/") or not path.endswith(".md"):
            continue
        md = show(repo, sha, path)
        pj = show(repo, sha, path[:-3] + ".payload.json")
        out.append(entry_from_files(md, pj, where=path))
    return out


def entry_before(repo: Path, sha: str, e: Entry) -> Entry | None:
    path = f"entries/{e.kind}/{e.id}.md"
    md = show(repo, sha + "^", path)
    return entry_from_files(md, show(repo, sha + "^", path[:-3] + ".payload.json"), where=path) if md else None


class _Hyps(dict):
    """World-model stub: any hypothesis id the original learner cited exists (mechanism payloads are opaque here)."""

    def __contains__(self, k: object) -> bool:
        return True

    def __getitem__(self, k: str) -> Any:
        return types.SimpleNamespace(to_dict=lambda: {"id": k, "replay_stub": True}, text=lambda: f"hypothesis {k}")


class _Stats(dict):
    def __getitem__(self, k: str) -> Any:
        return types.SimpleNamespace(to_dict=lambda store=None: {})


def outcome(r: Any) -> str:
    o = r.observation
    if r.ok:
        if o.startswith("merged into"):
            return "merged"
        if "NOT promoted" in o:
            return "ok, promotion pending"
        if "status confirmed" in o:
            return "ok, promoted"
        return "ok"
    m = re.match(r"not written \[(\w+)\]", o)
    if m:
        return f"refused [{m.group(1)}]"
    if o.startswith("kind must be one of"):
        return "invalid kind (as originally)"
    if o.startswith("unknown evidence ids"):
        return "unknown evidence (as originally)"
    if o.startswith("write budget"):
        return "session write cap"
    return "error: " + o[:80]


def first_id(text: str) -> str | None:
    m = re.search(r"\[([a-z][\w.:-]*)\]", text)
    return m.group(1) if m else None


def replay(out_path: Path) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="replayA-"))
    orig = tmp / "orig"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(RUN / "system/knowledge"), str(orig)], check=True)
    head = git(orig, "rev-parse", "HEAD").strip()
    cfg = json.loads((orig / "repo.json").read_text())
    calls = [json.loads(x) for x in (RUN / "learner_calls.jsonl").read_text().splitlines() if x.strip()]
    info = {}
    for p in sorted((RUN / "system/episodes").glob("ep*.json")):
        d = json.loads(p.read_text())
        info[d["episode"]] = {"t": int(d["t"]), "l0": d["l0"]["commit"], "n_tr": len(d["transitions"]),
                              "score": (d.get("feedback") or {}).get("score"), "scope": d["scope"],
                              "ref": d["ref"]}
    eps = sorted(info)

    repo = Repository.init(tmp / "replay", config={k: v for k, v in cfg.items() if k != "format"})
    cur = {"ep": None}

    def resolve(eid: str) -> bool:
        m = re.fullmatch(r"automationbench:(ep\d{4})(?::(\d+|feedback))?", str(eid))
        if m:
            ep, step = m.groups()
            if ep not in info or ep > cur["ep"]:
                return False
            return step is None or step == "feedback" or int(step) < info[ep]["n_tr"]
        e = repo.view.peek(str(eid))
        return e is not None and e.kind == "episode"

    wm = types.SimpleNamespace(hyps=_Hyps(), stats=_Stats(), store=None)
    id_map: dict[str, str | None] = {}
    records: list[dict[str, Any]] = []
    l0 = collections.Counter()
    for ep in eps:
        cur["ep"] = ep
        t, sha = info[ep]["t"], info[ep]["l0"]
        # ---------------------------------------------------------------------------------------- L0, verbatim
        with repo.transaction(f"L0 episode {ep} (replayed)", t=t, author="learner/L0") as tx:
            for e in entries_at(orig, sha):
                now = tx.peek(e.id)
                if now is None:
                    tx.put(e)
                    l0["added"] += 1
                    continue
                before = entry_before(orig, sha, e)
                if before is not None and not entries_equal(now, before):
                    l0["skipped_diverged"] += 1
                    continue
                tx.put(e)
                l0["put"] += 1
            errs = tx.validate()
            if errs:
                if any("docket full" in x for x in errs):
                    for e in list(tx.staged_ids()):
                        q = tx.peek(e)
                        if q is not None and q.kind == "question" and q.question.state == "open" \
                                and tx.base.peek(e) is None:
                            q = tx.get(e)
                            q.question.state = "deferred"
                            tx.put(q)
                            l0["deferred_for_cap"] += 1
                errs = tx.validate()
                if errs:
                    raise ValidationError(errs)
        # ---------------------------------------------------------------------------------------- L2, re-issued
        lc = LearnContext(repo=repo, wm=wm, resolve=resolve, level="L2", t=t, episode=f"automationbench:{ep}",
                          scope=info[ep]["scope"], session_id=f"{ep}-L2", max_writes=6)
        tools = {s.name: s for s in knowledge_tools(lc)}
        for c in calls:
            if c.get("level") != "L2" or c.get("episode") != ep or c.get("tool") not in WRITE_TOOLS:
                continue
            rec = {"episode": ep, "score": info[ep]["score"], "tool": c["tool"], "orig_ok": bool(c["ok"]),
                   "orig_result": c["result"][:160]}
            if not c["ok"] and c["result"].startswith(BUDGET):
                rec["replay"] = "not re-issued (original 12-call budget)"
                records.append(rec)
                continue
            a = json.loads(json.dumps(c["args"]))
            if c["tool"] == "kn_add" and c["ok"]:
                rec["orig_id"] = first_id(c["result"])
            if c["tool"] == "kn_supersede" and c["ok"]:
                rec["orig_id"] = re.findall(r"\[([^\]]+)\]", c["result"])[1]
            key = {"kn_confirm": "id", "kn_contradict": "id", "kn_supersede": "old_id"}.get(c["tool"])
            if key:
                tgt = a.get(key)
                if tgt in id_map:
                    if id_map[tgt] is None:
                        rec["replay"] = "cascade (its entry was not written)"
                        rec["target"] = tgt
                        records.append(rec)
                        continue
                    a[key] = id_map[tgt]
                rec["target"] = a[key]
            if c["tool"] == "kn_open_question" and a.get("about"):
                about = a["about"] if isinstance(a["about"], list) else [a["about"]]
                a["about"] = [id_map.get(x, x) for x in about if id_map.get(x, x) is not None]
            before = set(repo.view.ids())
            prev = repo.view.peek(str(a.get("id", ""))) if c["tool"] == "kn_confirm" else None
            r = tools[c["tool"]].handler(None, a)
            rec["replay"] = outcome(r)
            if prev is not None and prev.status == "confirmed" and rec["replay"] == "ok, promoted":
                rec["replay"] = "ok (already confirmed)"
            rec["replay_result"] = r.observation[:400]
            if c["tool"] in ("kn_add", "kn_supersede") and rec.get("orig_id"):
                if r.ok and rec["replay"] == "merged":
                    id_map[rec["orig_id"]] = first_id(r.observation)
                    rec["replay_id"] = id_map[rec["orig_id"]]
                elif r.ok:
                    nid = first_id(r.observation) if c["tool"] == "kn_add" else re.findall(r"\[([^\]]+)\]",
                                                                                             r.observation)[1]
                    id_map[rec["orig_id"]] = nid
                    rec["replay_id"] = nid
                else:
                    id_map[rec["orig_id"]] = None
            if c["tool"] == "kn_open_question" and r.ok:
                q = first_id(r.observation)
                rec["question_merged_into_existing"] = q in before
                rec["question_state"] = repo.view.peek(q).question.state
            records.append(rec)

    # -------------------------------------------------------------------------------------------- summaries
    pol = policy_of(repo)
    idx = EpisodeIndex(repo.view, pol)
    by_tool: dict[str, dict[str, int]] = {}
    for r in records:
        by_tool.setdefault(r["tool"], collections.Counter())[f"orig {'ok' if r['orig_ok'] else 'failed'} -> "
                                                             f"{r['replay']}"] += 1
    claims_now = [e for e in repo.view.entries(kinds=CLAIMS)]
    final = collections.Counter((e.kind, e.status) for e in claims_now)
    eligible = [e.id for e in claims_now if e.active and e.status != "confirmed"
                and not promotion_check(repo.view, e, pol, idx)]
    # entries the original learner wrote, judged one by one against the final original repo (order-free view)
    orig_repo = Repository.open(orig)
    oidx = EpisodeIndex(orig_repo.view, policy_of(orig_repo))
    standalone = collections.Counter()
    std_rows = []
    for c in calls:
        if c.get("tool") != "kn_add" or not c["ok"]:
            continue
        eid = first_id(c["result"])
        e = orig_repo.view.peek(eid)
        if e is None:
            continue
        ev = [x for x in c["args"].get("evidence", []) if isinstance(x, str)]
        toks = identifier_tokens(e.brief, oidx.local_ids())
        why = outcome_claim(e)
        ok, detail = outcome_gate(oidx.episodes(ev), oidx) if why else (True, "")
        row = {"id": eid, "kind": e.kind, "episode": c["episode"], "score": info[c["episode"]]["score"],
               "ids_in_brief": [t for t, _ in toks], "outcome_lesson": why, "outcome_gate_ok": ok,
               "support_episodes_at_head": len(support_episodes(e, oidx))}
        std_rows.append(row)
        standalone["entries"] += 1
        standalone["with_ids_in_brief"] += bool(toks)
        standalone["outcome_lessons"] += bool(why)
        standalone["outcome_lessons_failing_gate"] += bool(why) and not ok
        standalone["either_rule"] += bool(toks) or (bool(why) and not ok)
    orig_claims = list(orig_repo.view.entries(kinds=CLAIMS))
    orig_confirmed = [e.id for e in orig_claims if e.status == "confirmed"]
    orig_confirmed_ok = [i for i in orig_confirmed
                         if not promotion_check(orig_repo.view, orig_repo.view.peek(i), policy_of(orig_repo), oidx)]
    dup = {}
    for method in ("jaccard", "signature"):
        for thr in (0.3, 0.5, 0.75):
            g = find_near_duplicates(orig_repo.view, threshold=thr, method=method)
            dup[f"{method}@{thr}"] = [{"ids": x.ids, "similarity": round(x.similarity, 3)} for x in g]
    # the seven copies of the budget lesson
    seven = {}
    ents = {i: orig_repo.view.peek(i) for i in BUDGET_COPIES}
    for i, e in ents.items():
        rec = next((r for r in records if r.get("orig_id") == i), {})
        seven[i] = {"kind": e.kind if e else None, "brief": e.brief if e else None, "episode": rec.get("episode"),
                    "episode_score": rec.get("score"), "replay": rec.get("replay"),
                    "replay_reason": (rec.get("replay_result") or "")[:300],
                    "signature": sorted(claim_signature(e)[0]) if e else None}
    pairs = []
    ids = [i for i in BUDGET_COPIES if ents[i] is not None]
    for n, a_ in enumerate(ids):
        for b_ in ids[n + 1:]:
            ea, eb = ents[a_], ents[b_]
            wa, wb = _content(ea), _content(eb)
            sa, sb = claim_signature(ea), claim_signature(eb)
            pairs.append({"a": a_, "b": b_, "old_lexical": round(old_jaccard(wa[0], wb[0]), 3),
                          "old_same_numbers": wa[1] == wb[1], "old_same_kind": ea.kind == eb.kind,
                          "signature": round(jaccard(sa[0], sb[0]), 3), "signature_same_values": sa[1] == sb[1]})
    # candidates the write-time finder offers for each copy against the other six (as if all were active)
    cands = {}
    for i in ids:
        cs = [c for c in write_duplicates(orig_repo.view, ents[i], threshold=0.0) if c.id in ids]
        cands[i] = [{"id": c.id, "similarity": c.similarity, "same_values": c.same_values} for c in cs[:3]]
    result = {
        "note": "diagnostic counterfactual, not an acceptance result; thresholds = POLICY_DEFAULTS, fixed before "
                "this replay was run",
        "source": {"run": str(RUN.relative_to(SWM)), "knowledge_head": head, "repo_config": cfg},
        "policy": POLICY_DEFAULTS,
        "l0": dict(l0),
        "calls": len(records),
        "by_tool": {k: dict(v) for k, v in by_tool.items()},
        "replay_outcomes": dict(collections.Counter(r["replay"] for r in records)),
        "kn_add_refusals_by_rule": dict(collections.Counter(r["replay"] for r in records
                                                            if r["tool"] == "kn_add" and r["orig_ok"]
                                                            and r["replay"] not in ("ok",))),
        "final_replay_claims": {f"{k}/{s}": n for (k, s), n in sorted(final.items())},
        "final_replay_confirmed": sorted(e.id for e in claims_now if e.status == "confirmed"),
        "eligible_for_promotion_at_end_not_confirmed": eligible,
        "original": {"claim_entries": len(orig_claims), "confirmed": orig_confirmed,
                     "confirmed_meeting_R2.3": orig_confirmed_ok},
        "standalone": dict(standalone),
        "standalone_rows": std_rows,
        "near_duplicates_original_head": {k: {"groups": len(v), "detail": v} for k, v in dup.items()},
        "budget_copies": seven,
        "budget_copy_pairs": pairs,
        "budget_copy_candidates": cands,
        "records": records,
    }
    out_path.write_text(json.dumps(result, indent=1, default=str) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "replay_A.json"))
    r = replay(Path(ap.parse_args().out))
    print(json.dumps({k: r[k] for k in ("l0", "calls", "by_tool", "replay_outcomes", "kn_add_refusals_by_rule",
                                        "final_replay_claims", "final_replay_confirmed",
                                        "eligible_for_promotion_at_end_not_confirmed", "original", "standalone")},
                     indent=1))
    print({k: v["groups"] for k, v in r["near_duplicates_original_head"].items()})
    for p in r["budget_copy_pairs"]:
        print(p)
    for i, v in r["budget_copies"].items():
        print(i, v["episode"], v["episode_score"], v["replay"])


if __name__ == "__main__":
    main()
