"""Deterministic behavioural-utility benchmark of consolidation (no LLM, no network).

A long synthetic stream (default 240 episodes) over a small simulated environment with a known ground truth, a
scripted *learner* that writes knowledge the way an imperfect post-task learner does, and a scripted *consumer* that
retrieves knowledge for held-out queries. The same stream (same seed, same writes) is run under three conditions:

  * ``off``  no consolidation;
  * ``l3``   the lexical L3 pass (``swm2.learner.levels.Consolidator.run``) every ``every`` episodes;
  * ``v2``   ``swm2.consolidation.consolidate`` every ``every`` episodes.

Environment (``World``): operations ``get_<service>/<thing>`` in three sub-scopes of ``shop``.
  * stable    the outcome never changes;
  * drift     the outcome changes once at a known tick (injected drift);
  * scoped    the outcome differs between sub-scopes (a per-workspace fact);
  * exception the operation works unless an argument has one value (injected exception);
  * every observation is replaced by ``err:timeout`` with probability ``noise`` (injected noise).
Learner (``write``): after an episode it writes, per observed operation with probability ``p_write``, a hypothesis
citing that observation -- in one of three wordings (injected duplicates; one wording is a paraphrase a lexical
signature does not match), at the environment-wide scope with probability ``p_over`` (injected overgeneralization),
never superseding what it wrote before (stale entries after drift), and it writes down noisy observations too. With
``claims="explicit"`` the learner also states its claim machine-readably (``meta.claim``); with ``"derived"`` it
does not (like today's L2) and consolidation reads claims off the cited evidence.

Consumer (``evaluate``): for every (operation, sub-scope[, argument value]) it asks a held-out query (a wording no
entry uses) and takes the top ``k`` catalog hits at that scope and situation. An entry *on the topic* is
  correct  if it asserts the outcome that is true now for that scope and situation,
  stale    if it asserts another outcome (outdated, contradicted, or valid elsewhere only),
  hedged   if it only says the outcome varies.
Metrics: (a) recall@k (a correct entry is served), precision (correct / on-topic served), first-hit accuracy (the
first on-topic entry is correct -- what a consumer that trusts the top entry does); (b) stale rate (stale / on-topic
served) and the share of queries served at least one stale entry; (c) tokens served per query (the push package
for that query: briefing + catalog, 1500-token budget, no framing); (d) retention: of the queries that were answered
correctly at an earlier checkpoint and whose truth has not changed since, the share still answered correctly at the
end. Ground-truth labels live in ``meta.bench`` (written by the scripted learner) or follow from the explicit claim
of entries consolidation created; no component under test reads ``meta.bench``.

    python -m swm2.consolidation.bench --out results/swm3/consolidation/bench_results.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from swm2.knowledge.schema import CATALOG_KINDS, approx_tokens

from .model import ConsolidationConfig, explicit_claims, layer_of
from .synth import Stream

SCOPES = ("shop/eu", "shop/us", "shop/uk")
NOUNS = ("refund limit", "shipping fee", "tax rate", "loyalty tier", "stock buffer", "invoice prefix", "return window",
         "discount cap", "payout delay", "credit line", "handling time", "batch size", "retry budget", "page length",
         "session timeout", "upload quota", "export format", "sync interval", "archive policy", "label layout",
         "voucher length")
WORDINGS = ("The {noun} lookup of the {svc} service gives {val}",
            "The {noun} lookup of the {svc} service gives {val} here",
            "Asking {svc} about its {noun} yields {val}")  # the third is a paraphrase (signature Jaccard < 0.75)
QUERY = "which {noun} does {svc} report"


class World:
    def __init__(self, seed: int, n_episodes: int):
        r = random.Random(seed)
        self.ops: list[dict[str, Any]] = []
        kinds = ["stable"] * 9 + ["drift"] * 4 + ["scoped"] * 4 + ["exception"] * 4
        for n, kind in enumerate(kinds):
            noun = NOUNS[n]
            svc = f"svc{n:02d}"
            op = {"kind": kind, "noun": noun, "svc": svc, "key": f"get_{svc}/{noun.replace(' ', '_')}",
                  "base": f"value:{100 + 7 * n}"}
            if kind == "drift":
                op["t_change"] = int(n_episodes * r.choice((0.3, 0.4, 0.5, 0.6)))
                op["after"] = f"value:{500 + 11 * n}"
            if kind == "scoped":
                op["by_scope"] = {SCOPES[0]: op["base"], SCOPES[1]: f"value:{300 + 13 * n}", SCOPES[2]: op["base"]}
            if kind == "exception":
                op["mode"] = "bulk"
                op["alt"] = "err:blocked"
            self.ops.append(op)

    def truth(self, op: dict[str, Any], scope: str, mode: str, t: int) -> str:
        if op["kind"] == "drift":
            return op["after"] if t >= op["t_change"] else op["base"]
        if op["kind"] == "scoped":
            return op["by_scope"][scope]
        if op["kind"] == "exception" and mode == op["mode"]:
            return op["alt"]
        return op["base"]

    def queries(self) -> list[tuple[dict[str, Any], str, str]]:
        out = []
        for op in self.ops:
            for sc in SCOPES:
                for mode in (("single", "bulk") if op["kind"] == "exception" else ("single",)):
                    out.append((op, sc, mode))
        return out


def _val_text(outcome: str) -> str:
    return outcome.split(":", 1)[1] if outcome.startswith("value:") else "an error " + outcome.split(":", 1)[1]


def _label(e: Any, by_key: dict[str, dict[str, Any]]) -> tuple[str, str, bool] | None:
    """(operation key, asserted outcome, hedged) of an entry, from the learner's label or an explicit claim."""
    b = (e.meta or {}).get("bench")
    if isinstance(b, dict):
        return b["key"], b["outcome"], False
    for c in explicit_claims(e):
        if c.key in by_key:
            return c.key, c.outcome, bool(c.alts)
    return None


def evaluate(s: Stream, world: World, t: int, k: int) -> dict[str, Any]:
    view = s.repo.view
    by_key = {op["key"]: op for op in world.ops}
    rows = []
    n_on = n_ok = n_stale = n_hedged = 0
    for op, sc, mode in world.queries():
        truth = world.truth(op, sc, mode, t)
        ctx = {"arg.mode": mode} if op["kind"] == "exception" else {}
        q = QUERY.format(noun=op["noun"], svc=op["svc"])
        hits = view.search(q, scope=sc, k=k, kinds=CATALOG_KINDS, context=ctx)
        on = []
        for h in hits:
            lab = _label(view.peek(h.id), by_key)
            if lab is not None and lab[0] == op["key"]:
                on.append("hedged" if lab[2] else "correct" if lab[1] == truth else "stale")
        pkg = view.package(task=q, scope=sc, context=ctx, budget_tokens=1500, include_framing=False, include_reach=False)
        rows.append({"q": (op["key"], sc, mode), "truth": truth, "recall": "correct" in on,
                     "first": bool(on) and on[0] == "correct", "on": len(on), "correct": on.count("correct"),
                     "stale": on.count("stale"), "tokens": pkg.tokens,
                     "hit_tokens": sum(approx_tokens(f"[{h.id}] {h.brief}\n") for h in hits)})
        n_on += len(on)
        n_ok += on.count("correct")
        n_stale += on.count("stale")
        n_hedged += on.count("hedged")
    n = len(rows)
    return {"t": t, "queries": n, "recall_at_k": round(sum(r["recall"] for r in rows) / n, 4),
            "first_hit_accuracy": round(sum(r["first"] for r in rows) / n, 4),
            "precision": round(n_ok / n_on, 4) if n_on else 0.0,
            "stale_rate": round(n_stale / n_on, 4) if n_on else 0.0,
            "queries_served_stale": round(sum(r["stale"] > 0 for r in rows) / n, 4),
            "hedged_share": round(n_hedged / n_on, 4) if n_on else 0.0,
            "tokens_per_query": round(sum(r["tokens"] for r in rows) / n, 1),
            "top_k_tokens_per_query": round(sum(r["hit_tokens"] for r in rows) / n, 1),
            "on_topic_served_per_query": round(n_on / n, 3), "rows": rows}


def run_condition(root: Path, condition: str, *, seed: int, n_episodes: int, every: int, k: int, claims: str,
                  p_write: float, p_over: float, noise: float, cfg: ConsolidationConfig | None = None) -> dict[str, Any]:
    world = World(seed, n_episodes)
    r = random.Random(seed + 1)  # the stream and the learner draw from one generator, independent of the repository
    s = Stream(root, env="bench")
    wm = None
    if condition == "l3":
        from swm2.learner.levels import Consolidator  # noqa: PLC0415
        from swm2.wm import WorldModel  # noqa: PLC0415
        wm, l3 = WorldModel(), Consolidator()
    checkpoints: list[dict[str, Any]] = []
    n_written = 0
    runs: list[dict[str, Any]] = []
    wall = 0.0
    for t in range(n_episodes):
        scope = SCOPES[r.randrange(3)]
        picked = r.sample(world.ops, 4)
        steps, labels = [], []
        for op in picked:
            mode = "bulk" if (op["kind"] == "exception" and r.random() < 0.3) else "single"
            out = world.truth(op, scope, mode, t)
            noisy = r.random() < noise
            if noisy:
                out = "err:timeout"
            steps.append((op["key"], out, {"mode": mode} if op["kind"] == "exception" else {}))
            labels.append((op, out, noisy))
        ask = picked[0]
        query = QUERY.format(noun=ask["noun"], svc=ask["svc"])
        ctx = {"arg.mode": steps[0][2].get("mode", "single")} if ask["kind"] == "exception" else {}
        served = [h.id for h in s.repo.view.search(query, scope=scope, k=k, kinds=CATALOG_KINDS, context=ctx)]
        by_key = {op["key"]: op for op in world.ops}
        first = next((lab for lab in (_label(s.repo.view.peek(i), by_key) for i in served)
                      if lab is not None and lab[0] == ask["key"]), None)
        score = 1.0 if (first is None or first[1] == steps[0][1]) else 0.5  # acting on a wrong entry costs the task
        ev = s.episode(steps, scope=scope, score=score, instruction=query, served=served, t=t)
        for i, (op, out, noisy) in enumerate(labels):
            draw_write, draw_word, draw_over = r.random(), r.randrange(3), r.random()
            if draw_write >= (p_write if not noisy else 0.5):
                continue
            n_written += 1
            brief = WORDINGS[draw_word].format(noun=op["noun"], svc=op["svc"], val=_val_text(out))
            s.entry(f"f-{op['svc']}-{n_written:04d}", brief, scope="shop" if draw_over < p_over else scope,
                    evidence=[f"{ev}:{i}"], claim=(op["key"], out) if claims == "explicit" else None, t=t,
                    meta={"bench": {"key": op["key"], "outcome": out}})
        if (t + 1) % every == 0:
            s.flush(f"learner writes up to t={t}")
            t0 = time.time()
            if condition == "l3":
                rep = l3.run(s.repo, wm, t=t + 1)
                runs.append({"t": t + 1, "ops": len(rep["ops"])})
            elif condition == "v2":
                rep = s.run(cfg)
                runs.append({"t": t + 1, "status": rep["status"], "ops": rep["ops_by_type"],
                             "retention": rep["retention"]["retention"], "lost": len(rep["retention"]["lost"]),
                             "contradictions": rep["contradictions"]["by_resolution"],
                             "abstractions": rep["abstractions"]["by_outcome"]})
            wall += time.time() - t0
            if (t + 1) % (every * 4) == 0 or t + 1 == n_episodes:
                checkpoints.append(evaluate(s, world, t + 1, k))
    s.flush()
    if not checkpoints or checkpoints[-1]["t"] != n_episodes:
        checkpoints.append(evaluate(s, world, n_episodes, k))
    final = checkpoints[-1]
    was_ok: dict[tuple, str] = {}
    for cp in checkpoints[:-1]:
        for row in cp["rows"]:
            if row["recall"]:
                was_ok[tuple(row["q"])] = row["truth"]
    still = [row for row in final["rows"] if was_ok.get(tuple(row["q"])) == row["truth"]]
    retention = round(sum(row["recall"] for row in still) / len(still), 4) if still else 1.0
    view = s.repo.view
    by_key = {op["key"]: op for op in world.ops}
    cal = []
    for i in view.ids(CATALOG_KINDS, ("hypothesis", "confirmed", "contradicted")):
        e = view.peek(i)
        lab = _label(e, by_key)
        if lab is None or lab[2] or e.confidence is None:
            continue
        op = by_key[lab[0]]
        scopes = [sc for sc in SCOPES if not e.scope.paths or any(sc == p or sc.startswith(p + "/") or p.startswith(sc)
                                                                  for p in e.scope.paths)]
        scopes = [sc for sc in scopes if sc not in e.scope.excludes]
        modes = [m for m in (("single", "bulk") if op["kind"] == "exception" else ("single",))
                 if m not in e.scope.where_not.get("arg.mode", []) and (not e.scope.where.get("arg.mode")
                                                                        or m in e.scope.where["arg.mode"])]
        cases = [(sc, m) for sc in scopes for m in modes]
        ok = bool(cases) and all(world.truth(op, sc, m, n_episodes) == lab[1] for sc, m in cases)
        cal.append((e.confidence, ok, e.status))
    calibration = {}
    for lo, hi in ((0.0, 0.4), (0.4, 0.55), (0.55, 0.7), (0.7, 0.85), (0.85, 1.01)):
        xs = [ok for c, ok, _ in cal if lo <= c < hi]
        if xs:
            calibration[f"{lo:.2f}-{min(hi, 1.0):.2f}"] = {"n": len(xs), "correct_everywhere_in_scope": round(sum(xs) / len(xs), 3)}
    confirmed = [ok for _, ok, st in cal if st == "confirmed"]
    layers: dict[str, int] = {}
    for i in view.ids(CATALOG_KINDS):
        layers[layer_of(view.peek(i))] = layers.get(layer_of(view.peek(i)), 0) + 1
    if wm is not None and hasattr(wm, "close"):
        wm.close()
    for cp in checkpoints:
        cp.pop("rows")
    return {"condition": condition, "episodes": n_episodes, "entries_written": n_written, "layers": dict(sorted(layers.items())),
            "final": final, "checkpoints": checkpoints, "retention_of_answerable": retention,
            "retention_base": len(still), "consolidation_wall_s": round(wall, 2), "runs": runs,
            "calibration": calibration,
            "confirmed_entries": {"n": len(confirmed), "correct_everywhere_in_scope":
                                  round(sum(confirmed) / len(confirmed), 3) if confirmed else None}}


def run_benchmark(root: str | Path | None = None, *, seed: int = 7, n_episodes: int = 240, every: int = 10, k: int = 5,
                  claims: str = "derived", p_write: float = 0.3, p_over: float = 0.5, noise: float = 0.03,
                  conditions: tuple[str, ...] = ("off", "l3", "v2"), keep: bool = False) -> dict[str, Any]:
    tmp = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="swm3-cbench-"))
    out: dict[str, Any] = {"config": {"seed": seed, "episodes": n_episodes, "consolidate_every": every, "k": k,
                                      "claims": claims, "p_write": p_write, "p_over": p_over, "noise": noise}}
    for c in conditions:
        d = tmp / f"{claims}-{c}"
        if d.exists():
            shutil.rmtree(d)
        out[c] = run_condition(d, c, seed=seed, n_episodes=n_episodes, every=every, k=k, claims=claims,
                               p_write=p_write, p_over=p_over, noise=noise)
    if root is None and not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def table(res: dict[str, Any]) -> str:
    cols = [c for c in ("off", "l3", "v2") if c in res]
    rows = [("recall@k (correct current entry served)", "recall_at_k"), ("first on-topic hit is correct", "first_hit_accuracy"),
            ("precision (correct / on-topic served)", "precision"), ("stale rate (stale / on-topic served)", "stale_rate"),
            ("queries served >=1 stale entry", "queries_served_stale"), ("tokens per query (push package)", "tokens_per_query"),
            ("tokens of the top-k hits", "top_k_tokens_per_query")]
    lines = [f"{'metric':<44}" + "".join(f"{c:>10}" for c in cols)]
    for name, key in rows:
        lines.append(f"{name:<44}" + "".join(f"{res[c]['final'][key]:>10}" for c in cols))
    lines.append(f"{'retention of previously answerable':<44}" + "".join(f"{res[c]['retention_of_answerable']:>10}" for c in cols))
    lines.append(f"{'active entries (A+H)':<44}" + "".join(
        f"{res[c]['layers'].get('A', 0) + res[c]['layers'].get('H', 0):>10}" for c in cols))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    res = {v: run_benchmark(seed=a.seed, n_episodes=a.episodes, claims=v) for v in ("derived", "explicit")}
    for v, r in res.items():
        print(f"== learner claims: {v}\n{table(r)}\n")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
