"""Prequential (predict-then-observe) evaluation of the world model on a transition stream.

Every outcome field of every transition is predicted *before* it is observed, from the model built on all earlier
transitions only; then the transition is observed (and the model revised). Episode feedback (``reward``) is
predicted at the decision step and revealed later: at the end of the episode (``reward_delay="episode"``) or at the
end of each block of ``block`` episodes (``"block"``, the ServeLearnBench serving protocol, where feedback reaches
the learner through ``Method.update`` after a block).

Baselines, scored on exactly the same predictions slots and updated at the same times:

* ``freq_global`` -- most frequent value of the target overall;
* ``freq_action`` -- most frequent value for (target, action): what a tool *map* (Phase I) can say;
* ``freq_sig``    -- most frequent value for (target, action, categorical arguments), backing off to
  ``freq_action``.

Baselines use add-1/2 (KT) smoothing with an explicit unseen-value mass for log-loss. All metrics are computed from
the per-slot log (``slots``), so learning curves can be re-binned offline.

CLI::

    python -m swm2.wm.prequential --scenario banking_l1 --runs slb_b1eq_swm_s0 --out results/p2_wm/primary
    python -m swm2.wm.prequential aggregate results/p2_wm/all_runs
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .hypothesis import same
from .model import WMConfig, WorldModel
from .records import Prediction, TargetPrediction, Transition, flatten_args, vkey

K_BINS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 10**9)]
POS_BINS = [(0, 24), (25, 49), (50, 99), (100, 199), (200, 399), (400, 799), (800, 1599), (1600, 3199),
            (3200, 10**9)]
FLOOR = 1e-3


def target_group(t: str) -> str:
    return "effect" if t.startswith("effect:") else t


def signature(tr: Transition) -> str:
    """Action + categorical arguments + type tags of identifier arguments (``TXN-1`` -> ``TXN``)."""
    flat = flatten_args(tr.args)
    sig = {k: v for k, v in sorted(flat.items())
           if k.endswith("#prefix") or (isinstance(v, str) and v and len(v) <= 32 and " " not in v
                                        and not any(ch.isdigit() for ch in v))}
    return json.dumps([tr.action, sig], sort_keys=True)


class FreqBaseline:
    """Smoothed frequency predictor over a key function."""

    def __init__(self, key: Callable[[Transition, str], tuple], backoff: "FreqBaseline | None" = None,
                 alpha: float = 0.5) -> None:
        self.key = key
        self.backoff = backoff
        self.alpha = alpha
        self.counts: dict[tuple, Counter] = defaultdict(Counter)

    def predict(self, tr: Transition, target: str) -> tuple[Counter, int, float] | None:
        """-> (counts, total, alpha) of the first level that has data, or None."""
        c = self.counts.get(self.key(tr, target))
        if not c:
            return self.backoff.predict(tr, target) if self.backoff else None
        return c, sum(c.values()), self.alpha  # type: ignore[return-value]

    def dist(self, tr: Transition, target: str) -> tuple[str | None, float, Callable[[Any], float]]:
        got = self.predict(tr, target)
        if got is None:
            return None, 0.0, lambda v: FLOOR
        c, n, a = got
        k = len(c)
        z = n + a * (k + 1)
        top = max(sorted(c), key=lambda key: c[key])
        return top, (c[top] + a) / z, lambda v: max(FLOOR, (c.get(vkey(v), 0) + a) / z)

    def update(self, tr: Transition, target: str, value: Any) -> None:
        self.counts[self.key(tr, target)][vkey(value)] += 1
        if self.backoff:
            self.backoff.update(tr, target, value)


def make_baselines() -> dict[str, FreqBaseline]:
    glob = FreqBaseline(lambda tr, t: (t,))
    act = FreqBaseline(lambda tr, t: (t, tr.action))
    sig_backoff = FreqBaseline(lambda tr, t: (t, tr.action))
    sig = FreqBaseline(lambda tr, t: (t, signature(tr)), backoff=sig_backoff)
    return {"freq_global": glob, "freq_action": act, "freq_sig": sig}


def _group_episodes(trs: list[Transition]) -> list[list[Transition]]:
    eps: dict[str, list[Transition]] = {}
    for tr in trs:
        eps.setdefault(tr.episode, []).append(tr)
    return list(eps.values())


def run_stream(trs: list[Transition], *, config: WMConfig | None = None, proposers: Iterable[Any] | None = None,
               reward_delay: str = "episode", block: int = 12, progress: int = 0,
               model: WorldModel | None = None) -> dict[str, Any]:
    wm = model if model is not None else WorldModel(proposers=proposers, config=config)
    base = make_baselines()
    seen_ta: Counter = Counter()
    seen_sig: Counter = Counter()
    slots: list[dict[str, Any]] = []
    pending: list[tuple[Transition, TargetPrediction, dict[str, Any], dict[str, Any]]] = []
    t0 = time.time()
    pos = 0
    episodes = _group_episodes(trs)

    def score_slot(tr: Transition, target: str, tp: TargetPrediction, bpred: dict[str, Any], value: Any,
                   k_ta: int, k_sig: int, p: int) -> dict[str, Any]:
        row = {"tid": tr.id, "target": target, "group": target_group(target), "action": tr.action, "k_action": k_ta,
               "k_sig": k_sig, "pos": p, "t": tr.t, "observed": value,
               "wm": {"value": tp.value if tp.has_value else None, "has": tp.has_value,
                      "hit": bool(tp.has_value and same(tp.value, value)), "conf": round(tp.confidence, 4),
                      "abstained": tp.abstained, "p_obs": round(tp.p(value), 6), "n_app": tp.n_applicable,
                      "hyps": tp.hypothesis_ids[:2]}}
        for name, (top, ptop, pfn) in bpred.items():
            row[name] = {"value": None if top is None else json.loads(top), "has": top is not None,
                         "hit": top is not None and top == vkey(value), "conf": round(ptop, 4),
                         "p_obs": round(pfn(value), 6)}
        return row

    def reveal(items: list) -> None:
        for tr, tp, bpred, meta in items:
            value = meta["value"]
            slots.append(score_slot(tr, "reward", tp, bpred, value, meta["k_ta"], meta["k_sig"], meta["pos"]))
            wm.amend(tr.id, {"reward": value}, prediction=Prediction(tr.action, tr.args, tr.t, {"reward": tp}))
            for b in base.values():
                b.update(tr, "reward", value)
            seen_ta[("reward", tr.action)] += 1
            seen_sig[("reward", signature(tr))] += 1

    for e_i, ep in enumerate(episodes):
        for tr in ep:
            now = {k: v for k, v in tr.outcome.items() if k != "reward" and v is not None}
            want = list(now) + (["reward"] if tr.outcome.get("reward") is not None else [])
            pred = wm.predict(tr.query(), want)
            bpreds = {t: {name: b.dist(tr, t) for name, b in base.items()} for t in want}
            for t in now:
                slots.append(score_slot(tr, t, pred.targets[t], bpreds[t], now[t], seen_ta[(t, tr.action)],
                                        seen_sig[(t, signature(tr))], pos))
            obs_tr = Transition(id=tr.id, episode=tr.episode, step=tr.step, action=tr.action, args=tr.args,
                                pre=tr.pre, outcome=now, t=tr.t, obs=tr.obs, env=tr.env, source=tr.source)
            wm.observe(obs_tr, prediction=Prediction(tr.action, tr.args, tr.t,
                                                     {t: pred.targets[t] for t in now}))
            for t, v in now.items():
                for b in base.values():
                    b.update(tr, t, v)
                seen_ta[(t, tr.action)] += 1
                seen_sig[(t, signature(tr))] += 1
            if "reward" in want:
                pending.append((tr, pred.targets["reward"], bpreds["reward"],
                                {"value": tr.outcome["reward"], "k_ta": seen_ta[("reward", tr.action)],
                                 "k_sig": seen_sig[("reward", signature(tr))], "pos": pos}))
            pos += 1
        if reward_delay == "episode" or (e_i + 1) % block == 0:
            reveal(pending)
            pending = []
        if progress and (e_i + 1) % progress == 0:
            print(f"  episode {e_i + 1}/{len(episodes)} transitions {pos} hyps {len(wm.hyps)} "
                  f"{time.time() - t0:.1f}s", flush=True)
    reveal(pending)
    return {"slots": slots, "model": wm, "seconds": time.time() - t0, "n_transitions": pos,
            "n_episodes": len(episodes)}


# ---------------------------------------------------------------------------------------------- metrics
def _metrics(rows: list[dict[str, Any]], who: str) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    hits = sum(r[who]["hit"] for r in rows)
    ll = sum(-math.log(max(FLOOR, r[who]["p_obs"])) for r in rows) / n
    brier = sum(((r[who]["conf"] if r[who]["has"] else 0.0) - (1.0 if r[who]["hit"] else 0.0)) ** 2
                for r in rows) / n
    bins = [[0, 0, 0.0] for _ in range(10)]
    for r in rows:
        c = r[who]["conf"] if r[who]["has"] else 0.0
        b = bins[min(9, int(c * 10))]
        b[0] += 1
        b[1] += int(r[who]["hit"])
        b[2] += c
    ece = sum(abs(b[1] - b[2]) for b in bins) / n
    out = {"n": n, "acc": round(hits / n, 4), "logloss": round(ll, 4), "brier": round(brier, 4),
           "ece": round(ece, 4)}
    if who == "wm":
        cov = [r for r in rows if r["wm"]["has"] and not r["wm"]["abstained"]]
        out["coverage"] = round(len(cov) / n, 4)
        out["acc_covered"] = round(sum(r["wm"]["hit"] for r in cov) / len(cov), 4) if cov else None
    return out


def _binned(rows: list[dict[str, Any]], key: str, bins: list[tuple[int, int]], whos: list[str]) -> list[dict]:
    out = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r[key] <= hi]
        if not sub:
            continue
        d = {"bin": f"{lo}-{hi}" if hi < 10**9 else f"{lo}+", "n": len(sub)}
        for w in whos:
            d[w] = round(sum(r[w]["hit"] for r in sub) / len(sub), 4)
            d[w + "_ll"] = round(sum(-math.log(max(FLOOR, r[w]["p_obs"])) for r in sub) / len(sub), 4)
        cov = [r for r in sub if r["wm"]["has"] and not r["wm"]["abstained"]]
        d["wm_coverage"] = round(len(cov) / len(sub), 4)
        out.append(d)
    return out


def _reward_detail(rows: list[dict[str, Any]], whos: list[str]) -> dict[str, Any]:
    """Failure prediction quality: does the model foresee a low score for the action taken?"""
    out = {}
    for w in whos:
        tp = fp = fn = 0
        for r in rows:
            fail = isinstance(r["observed"], (int, float)) and r["observed"] < 1.0
            v = r[w]["value"]
            pf = r[w]["has"] and isinstance(v, (int, float)) and v < 1.0 and not r[w].get("abstained", False)
            tp += fail and pf
            fp += (not fail) and pf
            fn += fail and not pf
        out[w] = {"fail_precision": round(tp / (tp + fp), 4) if tp + fp else None,
                  "fail_recall": round(tp / (tp + fn), 4) if tp + fn else None, "tp": tp, "fp": fp, "fn": fn}
    out["n_fail"] = sum(1 for r in rows if isinstance(r["observed"], (int, float)) and r["observed"] < 1.0)
    return out


def summarize(res: dict[str, Any]) -> dict[str, Any]:
    slots = res["slots"]
    whos = ["wm", "freq_global", "freq_action", "freq_sig"]
    groups = sorted({r["group"] for r in slots})
    out: dict[str, Any] = {"n_transitions": res["n_transitions"], "n_episodes": res["n_episodes"],
                           "n_slots": len(slots), "seconds": round(res["seconds"], 1),
                           "model": res["model"].summary()}
    out["overall"] = {w: _metrics(slots, w) for w in whos}
    out["by_group"] = {g: {w: _metrics([r for r in slots if r["group"] == g], w) for w in whos} for g in groups}
    out["curve_by_k_action"] = {g: _binned([r for r in slots if r["group"] == g], "k_action", K_BINS, whos)
                                for g in groups}
    out["curve_by_k_sig"] = {g: _binned([r for r in slots if r["group"] == g], "k_sig", K_BINS, whos)
                             for g in groups}
    out["curve_by_position"] = _binned(slots, "pos", POS_BINS, whos)
    out["curve_by_position_reward"] = _binned([r for r in slots if r["group"] == "reward"], "pos", POS_BINS, whos)
    rew = [r for r in slots if r["group"] == "reward"]
    if rew:
        out["reward_failures"] = _reward_detail(rew, whos)
    ev = Counter(e.kind for e in res["model"].events)
    out["surprise_events"] = dict(ev)
    return out


def top_hypotheses(wm: WorldModel, target_prefix: str, k: int = 12) -> list[str]:
    hs = [h for h in wm.live() if h.target.startswith(target_prefix) and wm.stats[h.id].n >= 3]
    hs.sort(key=lambda h: (-(wm.stats[h.id].c - 2 * wm.stats[h.id].w), h.dl(), h.id))
    return [f"{h.text()}  [{wm.stats[h.id].c}/{wm.stats[h.id].n}, {h.status}]" for h in hs[:k]]


def main(argv: Iterable[str] | None = None) -> None:
    from .extract_slb import ALLOWED_SCENARIOS, discover_runs, extract, load_parse_record

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", required=True, choices=ALLOWED_SCENARIOS)
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: all discovered)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--reward-delay", default="episode", choices=["episode", "block"])
    ap.add_argument("--max-transitions", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--progress", type=int, default=0)
    ap.add_argument("--no-slots", action="store_true", help="write only the summary JSON")
    a = ap.parse_args(list(argv) if argv is not None else None)
    parse, how = load_parse_record()
    runs = discover_runs(a.results, a.scenario)
    if a.runs:
        runs = [r for r in runs if r[0] in a.runs]
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, path in runs:
        trs = extract(path, name, a.scenario, parse)
        if not trs:
            print(f"{name}: no serving transitions")
            continue
        if a.max_transitions:
            trs = trs[: a.max_transitions]
        res = run_stream(trs, reward_delay=a.reward_delay, progress=a.progress)
        summ = summarize(res)
        summ.update(run=name, scenario=a.scenario, reward_delay=a.reward_delay, parser=how,
                    top_reward_hypotheses=top_hypotheses(res["model"], "reward"),
                    top_status_hypotheses=top_hypotheses(res["model"], "status", 6),
                    top_effect_hypotheses=top_hypotheses(res["model"], "effect:", 8))
        stem = f"{a.scenario}__{name}__{a.reward_delay}"
        (outdir / f"{stem}.json").write_text(json.dumps(summ, indent=1, default=str))
        if not a.no_slots:
            with (outdir / f"{stem}.slots.jsonl").open("w") as f:
                for r in res["slots"]:
                    f.write(json.dumps(r, default=str) + "\n")
        if a.save_model:
            res["model"].save(outdir / f"{stem}.model")
        o = summ["overall"]
        print(f"{name}: {summ['n_transitions']} transitions, {summ['n_slots']} slots, {summ['seconds']}s | acc "
              + " ".join(f"{w}={o[w]['acc']}" for w in o) + " | logloss "
              + " ".join(f"{w}={o[w]['logloss']}" for w in o), flush=True)




def aggregate(outdir: str | Path) -> dict[str, Any]:
    """Mean and range over runs of the per-group metrics in ``outdir/*.json`` (written by ``main``)."""
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for f in sorted(Path(outdir).glob("*__*.json")):
        s = json.loads(f.read_text())
        rows[(s["scenario"], s["reward_delay"])].append(s)
    out: dict[str, Any] = {}
    for (sc, delay), ss in sorted(rows.items()):
        d: dict[str, Any] = {"runs": [s["run"] for s in ss], "n_transitions": sum(s["n_transitions"] for s in ss)}
        groups = sorted({g for s in ss for g in s["by_group"]} | {"overall"})
        for g in groups:
            per = [s["overall"] if g == "overall" else s["by_group"].get(g) for s in ss]
            per = [p for p in per if p]
            gd: dict[str, Any] = {"n_runs": len(per), "n_slots": sum(p["wm"]["n"] for p in per)}
            for w in ("wm", "freq_global", "freq_action", "freq_sig"):
                for m in ("acc", "logloss", "ece") + (("coverage", "acc_covered") if w == "wm" else ()):
                    vals = [p[w][m] for p in per if p[w].get(m) is not None]
                    if vals:
                        gd[f"{w}.{m}"] = [round(sum(vals) / len(vals), 4), round(min(vals), 4), round(max(vals), 4)]
            wins = sum(1 for p in per if p["wm"]["logloss"] < min(p[b]["logloss"] for b in
                                                                 ("freq_global", "freq_action", "freq_sig")))
            gd["wm_best_logloss_runs"] = wins
            awins = sum(1 for p in per if p["wm"]["acc"] >= max(p[b]["acc"] for b in
                                                               ("freq_global", "freq_action", "freq_sig")))
            gd["wm_best_or_tied_acc_runs"] = awins
            d[g] = gd
        out[f"{sc}|{delay}"] = d
    return out


if __name__ == "__main__":
    import sys as _sys

    if _sys.argv[1:2] == ["aggregate"]:
        res = aggregate(_sys.argv[2])
        Path(_sys.argv[2], "AGGREGATE.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        main()
