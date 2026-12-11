"""Cost model for the NEO plan ($0): low / central / high USD from real ledger rows, off-peak list prices.

    python experiments/p2/neo_ab/cost_model.py [--json OUT.json]

Data (read-only): ``results/cost_ledger.jsonl`` rows of live A and live E (run ids ``p2acc_live_A_20261209``,
``p2acc_live_E_20261209``; ds-flash, thinking off, every row off-peak; a cost recomputed from the row's tokens at the
off-peak price equals the booked cost), and the episode traces of A (52) and E's off arm (30) for turn counts and
stop reasons. Those runs had a 20-turn / 40-action cap; the plan runs AB_PROTOCOL (50 turns, no action cap).

* **Executor tokens per turn.** Mean prompt, cached and completion tokens of the ``act`` rows by turn index
  (A and E pooled, 1,978 rows); least-squares lines over turns 1-19 extrapolate turns 20-49 (turn 0 is the cache
  miss). A turn's cost is priced per model (ds-flash, ds-pro) from those tokens, so the same profile prices both.
* **Turns per episode under 50 turns.** Episodes that ended on their own keep their response count. Episodes stopped
  by the turn or action cap (right-censored) continue with a constant per-turn finishing hazard ``h`` estimated on
  turns 10-19 (finishes / episodes at risk), up to 50 responses: **central** ``h``; **low** the Wilson 95% upper
  bound of ``h`` (they finish sooner); **high** ``h = 0`` (every capped episode runs all 50 turns).
* **Builder (learner) per learning task.** L2: the per-session-turn token profile of the live L2 rows (100
  sessions, 5.62 calls each against a 6-turn cap) priced at the builder's price; 1x = the observed sessions; a k-x
  budget lets a session run up to k times the calls (prompt growth extrapolated linearly): low uses 1x calls
  (the learner stops when it is done), central (1 + k) / 2 x, high k x. L1: 0.99 calls per episode at 20 turns (A and
  E's on arm; the R2.5 gate fires less), scaled by the 50-turn/20-turn ratio of responses for central and high,
  unscaled for low. Skills synthesis (the skills component bound): 0 / 0.5 / 3 calls per learning task with the
  token profile of the ledger's ``skill_synthesize`` / ``learn_skills`` rows (thinking off: completion tokens net of
  reasoning). L3 consolidation has no LLM call in this code (none was booked in A or E).
* **Own notes (optional arm).** Per learning task one ``learn_notes`` call plus the observed share of
  ``consolidate_notes`` rewrites, token profile of the ledger's ds-flash notes rows (written with thinking on):
  low and central price the visible completion only (thinking off), high adds the observed reasoning tokens.
* **Briefing.** The act-token curve comes from runs whose executor was briefed with knowledge (A's system arm, E),
  so memory variants are priced on comparable prompts; the plain baseline is slightly overpriced (the knowledge
  record in those traces is about 3.4k characters, mostly cached after turn 0: about $0.0002 per ds-flash episode).
* **Map card** (Team MAP, ``swm2.map``): every SWM learning stream serves it and the test variants ``kn+map`` and
  ``all`` do. It adds ``MAP_CARD_TOKENS`` prompt tokens to every executor response of the episode (a miss on the
  first response, cached after), with the scenario's responses per episode. On an A-sized run (52 episodes) that is
  about 0.7M prompt tokens, about $0.01 for ds-flash (the map team's estimate).
* **Thinking.** Every role is priced with thinking off (as live A/E). ``builder_thinking_on`` shows the add-on if
  the builder ran with thinking on: the mean reasoning tokens per call of the 39 real ds-pro rows on the ledger.
* **Plan.** The shared no-memory baseline (test_dev minus the 19 tasks reusable from round 2's plain arm), each build
  (learning stream: executor episode + builder), each test variant (test_dev x reps, ds-flash executor), the pilot
  (10 learn, 10 test, arms none / swm_pro_1x:all / swm_flash_1x:all, 1 rep) and the full dev replication. Caps =
  high + 15%. Peak-hour prices are twice these (the harness refuses peak hours).

Method source (same repository): ``experiments/p2/r2_cost_estimate.py`` (per-turn ledger cost, capped episodes
extended); it is run as a cross-check, never edited.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
LEDGER = TRACK / "results" / "cost_ledger.jsonl"
RUNS = ("p2acc_live_A_20261209", "p2acc_live_E_20261209")
TRACES = (TRACK / "results/p2_dev/acceptance/A/ab_live/system/episodes",
          TRACK / "results/p2_dev/acceptance/E/ab_live/system_off/episodes")
PRICES = {  # USD per 1M tokens, off-peak = half of swm.llm's peak table (checked 2026-12-09)
    "ds-flash": {"in_miss": 0.15, "in_hit": 0.003, "out": 0.60},
    "ds-pro": {"in_miss": 0.66, "in_hit": 0.022, "out": 1.98},
}
T_MAX, CAP_T, CAP_A = 50, 20, 40
MAP_CARD_TOKENS = 600  # swm2.map card cap (SWMConfig.map_tokens); replay cards: median 590, max 600
ROUND2_OVERLAP = 19
SCEN = ("low", "central", "high")
DEFAULT_TEST = ["none", "swm_pro_1x:kn", "swm_pro_1x:kn+map", "swm_pro_1x:kn+skills", "swm_pro_1x:all",
                "swm_flash_1x:all"]  # harness.DEFAULT_VARIANTS plus the shared baseline
PILOT_TEST = ["none", "swm_pro_1x:kn", "swm_pro_1x:kn+map", "swm_pro_1x:kn+skills", "swm_pro_1x:all",
              "swm_flash_1x:all"]  # the 10:00 UTC pilot: 10 round-2-overlap test tasks, baseline from round 2


def price_table() -> dict[str, dict[str, float]]:
    """Off-peak prices from swm.llm (falls back to the constants above outside the track's source path)."""
    try:
        sys.path.insert(0, str(TRACK / "src"))
        from swm.llm import MODEL_ALIASES, price_for
        when = dt.datetime(2026, 12, 12, 12, tzinfo=dt.timezone.utc)  # a Saturday: off-peak
        out = {}
        for a in PRICES:
            p = price_for(*MODEL_ALIASES[a], when)
            out[a] = {"in_miss": p.in_miss, "in_hit": p.in_hit, "out": p.out}
        return out
    except Exception:  # noqa: BLE001
        return PRICES


def usd(p: float, c: float, o: float, pr: dict[str, float]) -> float:
    return ((p - c) * pr["in_miss"] + c * pr["in_hit"] + o * pr["out"]) / 1e6


def ols(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = k / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


# ============================================================================================== data
def ledger_rows(path: Path = LEDGER) -> list[dict[str, Any]]:
    out = []
    with open(path) as f:
        for line in f:
            if not any(r in line for r in RUNS):
                continue
            r = json.loads(line)
            if r.get("run_id") in RUNS:
                out.append(r)
    return out


def all_rows_with(purposes: tuple[str, ...], path: Path = LEDGER) -> list[dict[str, Any]]:
    out = []
    with open(path) as f:
        for line in f:
            if not any(f'"{p}"' in line for p in purposes):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("purpose") in purposes:
                out.append(r)
    return out


def token_curve(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        if r.get("purpose") == "act":
            by[int((r.get("meta") or {}).get("turn", 0))].append(r)
    obs = {t: {k: statistics.mean(float(x[k]) for x in v) for k in ("prompt_tokens", "cached_tokens",
                                                                     "completion_tokens")} | {"n": len(v)}
           for t, v in sorted(by.items())}
    xs = [t for t in obs if 1 <= t < CAP_T]
    fits = {k: ols(xs, [obs[t][k] for t in xs]) for k in ("prompt_tokens", "cached_tokens", "completion_tokens")}

    def at(t: int) -> dict[str, float]:
        if t in obs and t < CAP_T:
            return {k: obs[t][k] for k in fits}
        d = {k: max(0.0, a + b * t) for k, (a, b) in fits.items()}
        d["cached_tokens"] = min(d["cached_tokens"], d["prompt_tokens"])
        return d
    return {"observed": obs, "fits": fits, "at": at}


def episodes(dirs: tuple[Path, ...] = TRACES) -> list[dict[str, Any]]:
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("ep*.json")):
            tr = json.loads(p.read_text())
            turns = [int(c["turn"]) for c in tr.get("tool_calls", [])]
            n_resp = (max(turns) + 1 if turns else 0) + (1 if tr.get("stopped") in ("final", "error") else 0)
            capped = tr.get("stopped") == "max_turns" or len(tr.get("transitions", [])) >= CAP_A
            out.append({"responses": min(n_resp, CAP_T), "capped": capped, "src": d.parts[-4]})
    return out


def hazard(eps: list[dict[str, Any]], lo: int = 10, hi: int = 19) -> dict[str, float]:
    """Per-turn finishing hazard on turns lo..hi: an uncapped episode with n responses finished at turn n-1."""
    fin = risk = 0
    for t in range(lo, hi + 1):
        at_risk = [e for e in eps if e["responses"] > t]
        risk += len(at_risk)
        fin += sum(1 for e in at_risk if not e["capped"] and e["responses"] == t + 1)
    h = fin / risk if risk else 0.0
    return {"h": h, "finishes": fin, "at_risk_turns": risk, "h_upper95": wilson_upper(fin, risk)}


def exec_cost(curve: dict[str, Any], eps: list[dict[str, Any]], h: float, pr: dict[str, float]
              ) -> dict[str, float]:
    """Mean executor cost and responses per episode under T_MAX turns with finishing hazard ``h``."""
    tc = [usd(**{"p": curve["at"](t)["prompt_tokens"], "c": curve["at"](t)["cached_tokens"],
                 "o": curve["at"](t)["completion_tokens"]}, pr=pr) for t in range(T_MAX)]
    cost = resp = 0.0
    for e in eps:
        n = e["responses"]
        cost += sum(tc[:n])
        resp += n
        if e["capped"]:
            for k, t in enumerate(range(n, T_MAX)):
                w = (1 - h) ** k
                cost += w * tc[t]
                resp += w
    return {"usd": cost / len(eps), "responses": resp / len(eps)}


def learner_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    l2 = [r for r in rows if r.get("purpose") == "learn_L2"]
    by = defaultdict(list)
    for r in l2:
        by[int((r.get("meta") or {}).get("turn", 0))].append(r)
    n_sess = len(by.get(0, []))
    turns = {t: {"reach": len(v) / n_sess, **{k: statistics.mean(float(x[k]) for x in v)
                                               for k in ("prompt_tokens", "cached_tokens", "completion_tokens")}}
             for t, v in sorted(by.items())}
    xs = [t for t in turns if t >= 1]
    fits = {k: ols(xs, [turns[t][k] for t in xs]) for k in ("prompt_tokens", "cached_tokens", "completion_tokens")}
    l1 = [r for r in rows if r.get("purpose") == "learn_L1"]
    l1_eps = 52 + 30  # A (L1 on in stream and probes) + E's on arm (E's off arm has in-task learning off)
    return {"l2_sessions": n_sess, "l2_calls_per_session": len(l2) / n_sess, "l2_turns": turns, "l2_fits": fits,
            "l1_calls_per_episode": len(l1) / l1_eps,
            "l1_call": {k: statistics.mean(float(x[k]) for x in l1) for k in ("prompt_tokens", "cached_tokens",
                                                                             "completion_tokens")}}


def l2_session_cost(prof: dict[str, Any], mult: float, pr: dict[str, float]) -> float:
    """One L2 session whose calls are ``mult`` times the observed (later turns reached in the observed
    proportions, then a geometric tail with the last observed continuation ratio)."""
    turns, fits = prof["l2_turns"], prof["l2_fits"]
    last = max(turns)
    cont = turns[last]["reach"] / max(1e-9, turns[last - 1]["reach"])
    target = prof["l2_calls_per_session"] * mult
    cost, calls, t, reach = 0.0, 0.0, 0, 1.0
    while calls < target - 1e-9 and t < 200:
        if t in turns:
            tok, reach = turns[t], turns[t]["reach"]
        else:
            tok = {k: max(0.0, a + b * t) for k, (a, b) in fits.items()}
            reach = reach * cont if mult <= 1 else reach
        w = min(reach, target - calls)
        cost += w * usd(tok["prompt_tokens"], min(tok["cached_tokens"], tok["prompt_tokens"]),
                        tok["completion_tokens"], pr)
        calls += w
        t += 1
    return cost


def skills_profile() -> dict[str, float]:
    xs = all_rows_with(("skill_synthesize", "learn_skills"))
    if not xs:
        return {"prompt_tokens": 4000.0, "completion_tokens": 1500.0, "n": 0}
    return {"prompt_tokens": statistics.mean(float(x["prompt_tokens"]) for x in xs),
            "completion_tokens": statistics.mean(max(0.0, float(x["completion_tokens"])
                                                     - float(x.get("reasoning_tokens", 0) or 0)) for x in xs),
            "reasoning_tokens": statistics.mean(float(x.get("reasoning_tokens", 0) or 0) for x in xs), "n": len(xs)}


def notes_profile() -> dict[str, Any]:
    """Token profile of the own-notes learner (``learn_notes`` / ``consolidate_notes`` ds-flash rows, written with
    thinking on): per-call prompt, cached, visible completion and reasoning tokens; rewrites per note update."""
    xs = [r for r in all_rows_with(("learn_notes", "consolidate_notes")) if r.get("model") == "deepseek-flash"]
    out: dict[str, Any] = {}
    for p in ("learn_notes", "consolidate_notes"):
        v = [r for r in xs if r.get("purpose") == p]
        if not v:
            out[p] = {"n": 0, "prompt_tokens": 6000.0, "cached_tokens": 0.0, "completion_tokens": 300.0,
                      "reasoning_tokens": 6000.0}
            continue
        rt = [float(r.get("reasoning_tokens", 0) or 0) for r in v]
        out[p] = {"n": len(v), "prompt_tokens": statistics.mean(float(r["prompt_tokens"]) for r in v),
                  "cached_tokens": statistics.mean(float(r.get("cached_tokens", 0) or 0) for r in v),
                  "completion_tokens": statistics.mean(max(0.0, float(r["completion_tokens"]) - k)
                                                       for r, k in zip(v, rt)),
                  "reasoning_tokens": statistics.mean(rt)}
    out["rewrites_per_update"] = out["consolidate_notes"]["n"] / max(1, out["learn_notes"]["n"])
    return out


def pro_reasoning_per_call() -> dict[str, float]:
    xs = [r for r in all_rows_with(("learn_rules", "consolidate")) if r.get("model") == "deepseek-v4-pro"]
    return {"n": len(xs), "reasoning_tokens": statistics.mean(float(x.get("reasoning_tokens", 0) or 0) for x in xs)
            if xs else 8000.0}


# ============================================================================================== model
def build_model() -> dict[str, Any]:
    prices = price_table()
    rows = ledger_rows()
    curve = token_curve(rows)
    eps = episodes()
    hz = hazard(eps)
    hs = {"low": hz["h_upper95"], "central": hz["h"], "high": 0.0}
    ex = {m: {s: exec_cost(curve, eps, hs[s], prices[m]) for s in SCEN} for m in prices}
    resp20 = statistics.mean(e["responses"] for e in eps)
    prof = learner_profile(rows)
    sk = skills_profile()
    reason = pro_reasoning_per_call()
    nprof = notes_profile()

    def notes(m: str, s: str) -> float:
        """Own-notes learner per learning task: one update plus the observed share of rewrites; low and central
        thinking off, high with the observed reasoning tokens (the notes rows were written with thinking on)."""
        pr, tot = prices[m], 0.0
        for p, k in (("learn_notes", 1.0), ("consolidate_notes", nprof["rewrites_per_update"])):
            c = nprof[p]
            o = c["completion_tokens"] + (c["reasoning_tokens"] if s == "high" else 0.0)
            tot += k * usd(c["prompt_tokens"], c["cached_tokens"], o, pr)
        return tot

    def builder(m: str, x: int, s: str) -> dict[str, float]:
        pr = prices[m]
        mult = {"low": 1.0, "central": (1.0 + x) / 2.0, "high": float(x)}[s]
        l2 = l2_session_cost(prof, mult, pr)
        scale = 1.0 if s == "low" else ex["ds-flash"][s]["responses"] / resp20
        c1 = prof["l1_call"]
        l1 = prof["l1_calls_per_episode"] * scale * usd(c1["prompt_tokens"], c1["cached_tokens"],
                                                        c1["completion_tokens"], pr)
        n_sk = {"low": 0.0, "central": 0.5, "high": 3.0}[s]
        skc = n_sk * usd(sk["prompt_tokens"], 0.0, sk["completion_tokens"], pr)
        calls = prof["l2_calls_per_session"] * mult + prof["l1_calls_per_episode"] * scale + n_sk
        think = calls * reason["reasoning_tokens"] * pr["out"] / 1e6
        return {"usd": l2 + l1 + skc, "l2": l2, "l1": l1, "skills": skc, "calls": calls,
                "thinking_on_addon": think}
    def map_card(m: str, s: str) -> float:
        n = ex[m][s]["responses"]
        return usd(MAP_CARD_TOKENS * n, MAP_CARD_TOKENS * max(0.0, n - 1), 0.0, prices[m])
    return {"prices_off_peak": prices, "curve": curve, "episodes": eps, "hazard": hz, "hazards": hs,
            "map_card": map_card,
            "executor": ex, "responses_20turn": resp20, "learner": prof, "skills": sk, "pro_reasoning": reason,
            "builder": builder, "notes": notes, "notes_profile": nprof}


def plan(model: dict[str, Any], *, n_learn: int, n_test: int, reps: int, builds: list[str],
         variants: list[str], overlap: int = 0, stream_executor: str = "builder") -> dict[str, Any]:
    """USD per scenario for one plan. ``builds``: swm_<pro|flash>_<k>x; ``variants``: [ex@]<build>:<preset> or
    ``[ex@]none``. The no-memory arm per executor is costed once (``overlap`` tasks reused from round 2 for
    ds-flash)."""
    ex, builder = model["executor"], model["builder"]
    out: dict[str, Any] = {s: 0.0 for s in SCEN}
    items = []
    model_of = {"pro": "ds-pro", "flash": "ds-flash"}
    for b in builds:
        kind, who, *x = b.split("_")
        m = model_of[who]
        se = m if stream_executor == "builder" else stream_executor
        row = {"item": f"learn {b} ({n_learn} tasks; stream executor {se}, builder {m})"}
        for s in SCEN:
            per = ex[se][s]["usd"] + (model["notes"](m, s) if kind == "notes"
                                      else builder(m, int(x[0].rstrip("x")), s)["usd"] + model["map_card"](se, s))
            row[s] = n_learn * per
            row[f"{s}_per_task"] = per
        items.append(row)
    for v in variants:
        e = "ds-flash"
        if "@" in v:
            e, v = v.split("@", 1)
        n = n_test * reps if v != "none" else max(0, n_test - (overlap if e == "ds-flash" else 0))
        card = v.endswith((":all", "+map")) or ":map" in v
        row = {"item": f"test {e}@{v} ({n} episodes{', map card' if card else ''})"}
        for s in SCEN:
            per = ex[e][s]["usd"] + (model["map_card"](e, s) if card else 0.0)
            row[s] = n * per
            row[f"{s}_per_task"] = per
        items.append(row)
    for r in items:
        for s in SCEN:
            out[s] += r[s]
    out = {s: round(out[s], 2) for s in SCEN}
    out["cap_high_plus_15pct"] = round(out["high"] * 1.15, 2)
    return {"total": out, "items": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                    for r in items]}


def cross_check_r2() -> dict[str, Any] | None:
    """experiments/p2/r2_cost_estimate.py's own output (A only, cost line fit, capped extended to T)."""
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r2.json"
            subprocess.run([sys.executable, str(HERE.parent / "r2_cost_estimate.py"), str(p)], check=True,
                           capture_output=True, timeout=300)
            j = json.loads(p.read_text())
        return {T: round(v["executor_per_task"], 5) for T, v in j["scenarios"].items()}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}


def summary(model: dict[str, Any]) -> dict[str, Any]:
    b = model["builder"]
    ex = model["executor"]
    unit = {"executor_episode_50turns": {m: {s: round(ex[m][s]["usd"], 5) for s in SCEN} for m in ex},
            "executor_responses_per_episode": {s: round(ex["ds-flash"][s]["responses"], 1) for s in SCEN},
            "builder_per_learning_task": {f"{m}_{x}x": {s: round(b(m, x, s)["usd"], 5) for s in SCEN}
                                          for m in ("ds-pro", "ds-flash") for x in (1, 2, 4)},
            "notes_learner_per_task_ds-flash": {s: round(model["notes"]("ds-flash", s), 5) for s in SCEN},
            "builder_thinking_on_addon_per_task": {f"{m}_1x": {s: round(b(m, 1, s)["thinking_on_addon"], 4)
                                                               for s in SCEN} for m in ("ds-pro", "ds-flash")},
            "map_card_addon_per_episode": {m: {s: round(model["map_card"](m, s), 6) for s in SCEN} for m in ex},
            "map_card_A_sized_run_52_episodes_ds-flash": {s: {"prompt_tokens": round(52 * MAP_CARD_TOKENS * ex[
                "ds-flash"][s]["responses"]), "usd": round(52 * model["map_card"]("ds-flash", s), 4)} for s in SCEN},
            "practice_episode_flash_executor": {s: round(ex["ds-flash"][s]["usd"], 5) for s in SCEN}}
    shared = plan(model, n_learn=0, n_test=100, reps=1, builds=[], variants=["none"], overlap=ROUND2_OVERLAP)
    per_build = {bn: {se: plan(model, n_learn=100, n_test=0, reps=1, builds=[bn], variants=[],
                               stream_executor=se)["total"] for se in ("builder", "ds-flash")}
                 for bn in ("swm_pro_1x", "swm_flash_1x", "swm_pro_2x", "swm_pro_4x", "swm_flash_4x", "notes_flash")}
    per_variant = {"ds-flash, 1 rep": plan(model, n_learn=0, n_test=100, reps=1, builds=[],
                                           variants=["swm_x:all"])["total"],
                   "ds-flash, 2 reps": plan(model, n_learn=0, n_test=100, reps=2, builds=[],
                                            variants=["swm_x:all"])["total"],
                   "ds-pro, 1 rep (optional e)": plan(model, n_learn=0, n_test=100, reps=1, builds=[],
                                                      variants=["ds-pro@swm_x:all"])["total"],
                   "ds-pro no-memory baseline (optional e)": plan(model, n_learn=0, n_test=100, reps=1, builds=[],
                                                                  variants=["ds-pro@none"])["total"]}
    pilot = plan(model, n_learn=10, n_test=10, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                 variants=["none", "swm_pro_1x:all", "swm_flash_1x:all"])
    pilot_1000 = {se: plan(model, n_learn=10, n_test=10, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                           variants=PILOT_TEST, overlap=10, stream_executor=se) for se in ("builder", "ds-flash")}
    full_default = plan(model, n_learn=100, n_test=100, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                        variants=DEFAULT_TEST, overlap=ROUND2_OVERLAP)
    full_default_flash_stream = plan(model, n_learn=100, n_test=100, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                                     variants=DEFAULT_TEST, overlap=ROUND2_OVERLAP,
                                     stream_executor="ds-flash")
    brief_full = plan(model, n_learn=100, n_test=100, reps=2, builds=["swm_pro_1x", "swm_flash_1x"],
                      variants=["none", "none", "swm_pro_1x:all", "swm_flash_1x:all"], overlap=0)
    pilot_flash = plan(model, n_learn=10, n_test=10, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                       variants=["none", "swm_pro_1x:all", "swm_flash_1x:all"], stream_executor="ds-flash")

    def tot(**kw: Any) -> dict[str, float]:
        return plan(model, **kw)["total"]
    increments = {
        "test variant, 100 tasks x 1 rep (ds-flash)": tot(n_learn=0, n_test=100, reps=1, builds=[],
                                                         variants=["swm_x:all"]),
        "2nd rep: baseline on the 81 non-round-2 tasks + primary variant (181 episodes)":
            tot(n_learn=0, n_test=181, reps=1, builds=[], variants=["swm_x:all"]),
        "swm_pro_4x: learning (stream ds-flash) + one test variant":
            tot(n_learn=100, n_test=100, reps=1, builds=["swm_pro_4x"], variants=["swm_pro_4x:all"],
                stream_executor="ds-flash"),
        "swm_pro_4x: learning (stream ds-pro) + one test variant":
            tot(n_learn=100, n_test=100, reps=1, builds=["swm_pro_4x"], variants=["swm_pro_4x:all"]),
        "notes_flash: learning + test (optional arm b)":
            tot(n_learn=100, n_test=100, reps=1, builds=["notes_flash"], variants=["notes_flash:notes"]),
        "optional e: ds-pro baseline + ds-pro@swm_pro_1x:all": tot(n_learn=0, n_test=100, reps=1, builds=[],
                                                                   variants=["ds-pro@none", "ds-pro@swm_x:all"]),
    }

    def add(*xs: dict[str, float]) -> dict[str, float]:
        o = {s: round(sum(x[s] for x in xs), 2) for s in SCEN}
        o["cap_high_plus_15pct"] = round(o["high"] * 1.15, 2)
        return o
    round3 = {"10:00 pilot + default plan (stream executor = builder)": add(pilot_1000["builder"]["total"],
                                                                            full_default["total"]),
              "10:00 pilot + default plan (stream executor = ds-flash)": add(pilot_1000["ds-flash"]["total"],
                                                                           full_default_flash_stream["total"])}
    hz = model["hazard"]
    return {"prices_off_peak_per_1M": model["prices_off_peak"],
            "data": {"act_rows": sum(v["n"] for v in model["curve"]["observed"].values()),
                     "episodes_for_turns": len(model["episodes"]),
                     "capped_share": round(sum(e["capped"] for e in model["episodes"]) / len(model["episodes"]), 3),
                     "hazard_turns_10_19": {k: round(v, 4) if isinstance(v, float) else v for k, v in hz.items()},
                     "l2_sessions": model["learner"]["l2_sessions"],
                     "l2_calls_per_session": round(model["learner"]["l2_calls_per_session"], 2),
                     "l1_calls_per_episode": round(model["learner"]["l1_calls_per_episode"], 2),
                     "skills_rows": model["skills"].get("n"), "ds_pro_rows_for_reasoning": model["pro_reasoning"]["n"],
                     "ds_pro_reasoning_tokens_per_call": round(model["pro_reasoning"]["reasoning_tokens"])},
            "unit": unit, "shared_baseline_ds_flash_100_minus_round2_overlap": shared,
            "per_build_100_learning_tasks": per_build, "per_test_variant_100_tasks": per_variant,
            "pilot_10_10_a_c_d_1rep": pilot, "pilot_10_10_flash_stream": pilot_flash,
            "pilot_1000utc_round2_overlap_5_variants": pilot_1000,
            "full_default_plan_builder_stream": full_default,
            "full_default_plan_flash_stream": full_default_flash_stream,
            "full_brief_plan_a_c_d_2reps_no_reuse": brief_full, "increments": increments,
            "round3_totals_vs_25usd": round3, "cross_check_r2_cost_estimate_A_only": cross_check_r2()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    s = summary(build_model())
    txt = json.dumps(s, indent=1, default=str)
    if a.json:
        Path(a.json).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
