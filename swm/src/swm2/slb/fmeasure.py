"""Criterion F (knowledge revision) on ServeLearnBench drift windows -- the measurement, fixed before any run.

Pre-registration: ``results/p2_slb/PREREG_slb_v2.md`` (thresholds below are copied there; changing one here after a
run is a protocol violation and must be reported).

**Drift points come from the visible protocol only.** SLB serves each scenario as a sequence of environment windows
(the runner passes the window index to ``Method.context`` and writes it on every result row; the SLB paper states that
the hidden policy changes between windows). A candidate drift point is the first serving stream position of every
window w >= 1, read from the run's own result rows (fields ``phase``, ``window``, ``timestamp``). No hidden rule
module (``rules``, ``WINDOW_STARTS``) and no family/slice label is read, so which boundary actually changed which
policy is *unknown* to this measurement; every boundary is measured the same way. The method itself never sees the
window index (it ignores ``phase``/``window``), so it has to detect drift from its own surprises.

Per boundary b (window w starts at serving position b), with N_PRE = 24 serving episodes before b:

1. **Revision** (repository journal + final entries): a *drift revision* is a ``kn_supersede`` (journal op
   ``supersede_new``) committed within the recovery horizon of the boundary (transaction t in [b, b + M] and before
   the next boundary; t of a block's commits is the block's last stream position, so this is the four blocks after
   b), whose old version is kept (still on disk, status ``retired``, ``superseded_by`` = the new id), whose new
   version links it (``links.supersedes``), and which cites at least one evidence id from a position >= b. Also
   reported: all supersessions committed while learning window w (t in [b, b_next)), and entries contradicted
   (``contradict`` ops) in the window with post-b evidence.
2. **World-model surprise change** (L0 slots, prequential predictions): per target (reward, status, shape) the
   surprise rate (= 1 - accuracy; no prediction counts as wrong) and the mean surprise bits over the N_PRE episodes
   before b and the N_POST = 24 after; ``delta = post - pre``; plus ``drift_suspected`` events in [b, b + N_POST).
3. **Recovery**: a0 = the world model's reward accuracy over the N_PRE episodes before b. *Dip*: accuracy over
   [b, b + 12) < a0 - TOL. *Recovered at k*: the first k >= b with accuracy over [k, k + 12) >= a0 - TOL;
   ``episodes_to_recover = k - b``; recovered iff <= M = 48 (four blocks). The same is computed on the served reward
   (the executor's online score) as a secondary series.
4. **Per-window test score** (official rows; evaluation side): Hidden and fully-specified test score of window w vs
   w - 1; ``test_recovered`` iff Hidden(w) >= Hidden(w - 1) - 10 points.

**F passes on a scenario run** iff at >= 1 boundary: a dip is seen (WM reward accuracy or served reward) AND there is
>= 1 drift revision AND the WM reward accuracy recovers within M. Every boundary is reported whatever it shows.
Skills re-validation (the third clause of ARCHITECTURE_V2 §9 F) is n/a on SLB: the skills slot is empty there.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

PREREG = {"n_pre": 24, "n_post": 24, "recovery_window": 12, "recover_within_M": 48, "tolerance": 0.10,
          "test_tolerance_points": 10.0}
# candidate drift points of the development scenarios (first serving position of windows 1..), from the protocol
# fields of v1's result rows; verified against results/slb/slb_b{1,2}eq_swm_s0/rows.jsonl in the tests
DEV_DRIFT_POINTS = {"banking_l1": [85, 169, 253], "banking_l2": [101, 201, 301, 401]}
_T_RE = re.compile(r"(?:^|[:-])t(\d+)(?:$|[:])")


def evidence_t(eid: str) -> int | None:
    """Stream position of an evidence id (``e-<domain>-t37``, ``<domain>:t37:s2``)."""
    m = _T_RE.search(str(eid))
    return int(m.group(1)) if m else None


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Result rows projected on the protocol and evaluation fields this measurement uses (never ``family``,
    ``slice``, ``task_id`` or ``answer_detail``)."""
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "config" in r and "phase" not in r:
            continue
        out.append({k: r.get(k) for k in ("phase", "window", "timestamp", "reward", "category")})
    return out


def drift_points(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_w: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        if r.get("phase") == "serving":
            by_w[int(r["window"])].append(int(r["timestamp"]))
    ws = sorted(by_w)
    return [{"window": w, "t": min(by_w[w]), "prev_window_end": max(by_w[ws[i - 1]]),
             "window_end": max(by_w[w])} for i, w in enumerate(ws) if i > 0]


def _acc(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _series(slots: list[dict[str, Any]], target: str) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in slots:
        if s["target"] == target and s.get("t") is not None:
            out[int(s["t"])].append(s)
    return out


def _span(series: dict[int, list[dict[str, Any]]], lo: int, hi: int) -> list[dict[str, Any]]:
    return [s for t in range(lo, hi) for s in series.get(t, [])]


def recovery(values: dict[int, list[bool]], b: int, *, n_pre: int, win: int, M: int, tol: float,
             t_end: int) -> dict[str, Any]:
    pre = [x for t in range(b - n_pre, b) for x in values.get(t, [])]
    a0 = _acc(pre)
    first = [x for t in range(b, b + win) for x in values.get(t, [])]
    a1 = _acc(first)
    out = {"pre": a0, "first_window": a1, "dip": None, "recovered_at": None, "episodes_to_recover": None,
           "recovered_within_M": None}
    if a0 is None or a1 is None:
        return out
    out["dip"] = a1 < a0 - tol
    for k in range(b, min(b + M, t_end - win + 2)):
        w = [x for t in range(k, k + win) for x in values.get(t, [])]
        if w and sum(w) / len(w) >= a0 - tol:
            out["recovered_at"], out["episodes_to_recover"] = k, k - b
            break
    out["recovered_within_M"] = out["episodes_to_recover"] is not None and out["episodes_to_recover"] <= M
    return out


def load_slots(memory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    slots, events = [], []
    for p in sorted((memory / "blocks").glob("b*.json")):
        d = json.loads(p.read_text())
        slots += d.get("l0_slots", [])
        events += d.get("l0_events", [])
    return slots, events


def revisions(kdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Supersessions and contradictions from the knowledge repository's journal, checked against its final entries."""
    from swm2.knowledge import Repository
    repo = Repository.open(kdir)
    view = repo.view
    sup, con = [], []
    for j in repo.journal():
        for op in j.get("ops", []):
            t = op.get("t", j.get("t"))
            if op.get("op") == "supersede_new":
                new, old = op.get("id"), op.get("replaces")
                oe, ne = view.peek(old or ""), view.peek(new or "")
                ev = list(op.get("evidence") or [])
                sup.append({"old": old, "new": new, "t": t, "author": j.get("author"), "evidence": ev[:12],
                            "evidence_t": sorted({x for x in (evidence_t(e) for e in ev) if x is not None}),
                            "old_kept": oe is not None, "old_status": oe.status if oe else None,
                            "old_superseded_by": oe.superseded_by if oe else None,
                            "old_had_contradictions": bool(oe and oe.evidence_against),
                            "link": bool(ne and old in (ne.links or {}).get("supersedes", [])),
                            "note": str(op.get("note", ""))[:200]})
            elif op.get("op") == "contradict":
                ev = list(op.get("evidence") or [])
                con.append({"id": op.get("id"), "t": t, "author": j.get("author"), "evidence": ev[:12],
                            "evidence_t": sorted({x for x in (evidence_t(e) for e in ev) if x is not None})})
    return sup, con


def test_scores(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("phase") == "test":
            by[int(r["window"])][str(r.get("category"))].append(float(r["reward"]))
    out = {}
    for w, cats in sorted(by.items()):
        out[w] = {c: round(100 * sum(v) / len(v), 2) for c, v in cats.items() if v}
        out[w]["n"] = sum(len(v) for v in cats.values())
    return out


def measure(memory: str | Path, rows: list[dict[str, Any]], *, kdir: str | Path | None = None,
            label: str = "") -> dict[str, Any]:
    """F measurement for one run. ``memory``: the run's ``memory/`` directory (blocks/, swm2/knowledge);
    ``rows``: the result rows of the stream (``read_rows``) -- the run's own, or, for a replay, the source run's."""
    P = PREREG
    memory = Path(memory)
    kdir = Path(kdir) if kdir else memory / "swm2" / "knowledge"
    slots, events = load_slots(memory)
    dps = drift_points(rows)
    t_end = max((int(r["timestamp"]) for r in rows if r.get("phase") == "serving"), default=0)
    sup, con = revisions(kdir) if (kdir / "repo.json").exists() else ([], [])
    tests = test_scores(rows)
    served = defaultdict(list)
    for r in rows:
        if r.get("phase") == "serving":
            served[int(r["timestamp"])].append(float(r["reward"]) >= 1.0)
    series = {tg: _series(slots, tg) for tg in ("reward", "status", "shape")}
    out_b = []
    for i, dp in enumerate(dps):
        b = dp["t"]
        b_next = dps[i + 1]["t"] if i + 1 < len(dps) else t_end + 1
        surprise = {}
        for tg, s in series.items():
            pre, post = _span(s, b - P["n_pre"], b), _span(s, b, b + P["n_post"])
            rp = 1 - _acc([x["hit"] for x in pre]) if pre else None
            ro = 1 - _acc([x["hit"] for x in post]) if post else None
            surprise[tg] = {"n_pre": len(pre), "n_post": len(post),
                            "rate_pre": None if rp is None else round(rp, 4),
                            "rate_post": None if ro is None else round(ro, 4),
                            "delta": None if rp is None or ro is None else round(ro - rp, 4),
                            "bits_pre": round(sum(x["bits"] for x in pre) / len(pre), 4) if pre else None,
                            "bits_post": round(sum(x["bits"] for x in post) / len(post), 4) if post else None}
        drift_ev = [e for e in events if e.get("kind") == "drift_suspected" and e.get("t") is not None
                    and b <= float(e["t"]) < b + P["n_post"]]
        wm_hits = {t: [x["hit"] for x in v] for t, v in series["reward"].items()}
        rec_wm = recovery(wm_hits, b, n_pre=P["n_pre"], win=P["recovery_window"], M=P["recover_within_M"],
                          tol=P["tolerance"], t_end=t_end)
        rec_srv = recovery(served, b, n_pre=P["n_pre"], win=P["recovery_window"], M=P["recover_within_M"],
                           tol=P["tolerance"], t_end=t_end)
        in_w = [x for x in sup if x["t"] is not None and b <= int(x["t"]) < b_next]
        drift_rev = [x for x in in_w if int(x["t"]) <= b + P["recover_within_M"] and x["old_kept"]
                     and x["old_status"] == "retired" and x["old_superseded_by"] == x["new"] and x["link"]
                     and any(t >= b for t in x["evidence_t"])]
        con_w = [x for x in con if x["t"] is not None and b <= int(x["t"]) < b_next and any(t >= b for t in x["evidence_t"])]
        w = dp["window"]
        tw, tp = tests.get(w), tests.get(w - 1)
        test = None
        if tw and tp and "hidden" in tw and "hidden" in tp:
            test = {"hidden_prev": tp["hidden"], "hidden": tw["hidden"], "fs_prev": tp.get("fully_specified"),
                    "fs": tw.get("fully_specified"),
                    "test_recovered": tw["hidden"] >= tp["hidden"] - P["test_tolerance_points"]}
        dip = bool(rec_wm["dip"]) or bool(rec_srv["dip"])
        out_b.append({"window": w, "t": b, "surprise": surprise, "drift_suspected_events": len(drift_ev),
                      "wm_reward_recovery": rec_wm, "served_reward_recovery": rec_srv,
                      "supersessions_in_window": len(in_w), "drift_revisions": drift_rev[:10],
                      "n_drift_revisions": len(drift_rev), "contradictions_post_b": len(con_w), "test": test,
                      "dip": dip,
                      "f_boundary_pass": dip and len(drift_rev) >= 1 and bool(rec_wm["recovered_within_M"])})
    return {"label": label, "prereg": P, "drift_points": dps, "boundaries": out_b,
            "n_supersessions": len(sup), "n_contradictions": len(con), "test_by_window": tests,
            "f_pass": any(x["f_boundary_pass"] for x in out_b) if out_b else None,
            "skills_revalidated": "n/a (skills slot empty on SLB)",
            "note": "drift points are window starts from the protocol fields of the result rows; no hidden rule read"}
