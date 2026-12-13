"""Criterion-B baseline (ii): an LLM predicting tool-call outcomes WITHOUT the world model, at equal context.

ARCHITECTURE_V2 §9 B asks that the world model's next-outcome predictions beat (i) a frequency baseline and (ii) the
executor LLM prompted without the WM at equal context. This module is (ii):

* the LLM sees only agent-visible fields, the same ones the world model sees: for each earlier transition its
  action, arguments, a compact observable pre-state, the outcome fields that had been revealed by then (reward
  only once its episode ended) and, for document reads, the start of the text; for the query, its action,
  arguments and observable pre-state. Never the query's outcome;
* "equal context": the most recent transitions as text (up to ``same_action`` of the same action and ``other`` of
  others, newest last), cut to a fixed character budget, plus the vocabulary of values each requested field has
  taken so far (with counts) -- the summary statistics a frequency baseline also has;
* it predicts a distribution per outcome field (``status``: ok or the error class; ``effect:*`` fields), as JSON
  ``{"field": [[value, p], ...]}``; unlisted mass is "some other value";
* it is scored on exactly the slots, with exactly the metrics (accuracy, log-loss with floor 1e-3 in nats, Brier,
  ECE) of ``swm2.wm.prequential``, next to the world model and the frequency baselines run prequentially on the
  whole stream; paired bootstrap CIs.

The chat client is injected (``chat(messages) -> str``); tests use a scripted fake, a live run wraps
``swm.llm.LLMClient`` (``LLMClientChat``, with its own spend guard on top of the client's run cap).

CLI (pre-registered in ``PREREG_llm_predictor.md``)::

    python experiments/p2/baselines/llm_predictor.py --streams <dir with SLB stream jsonl> --toy <toy transitions>
        --model ds-flash --run-id p2dev_wm_llmbase --cap 0.60 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))

from swm2.wm.features import is_read_action  # noqa: E402
from swm2.wm.hypothesis import same  # noqa: E402
from swm2.wm.prequential import FLOOR, _metrics, run_stream, target_group  # noqa: E402
from swm2.wm.records import Transition, vkey  # noqa: E402

SYSTEM = ("You predict the outcome of a tool call in a customer-service software environment BEFORE it runs, "
          "from what an agent has observed so far. Answer with one JSON object only.")

INSTRUCTIONS = """Outcome fields:
- status: "ok", or "err:<error message with numbers and ids masked>"
- effect:<entity>.<field>: the new value of a field that the call changed
For each requested field give a probability distribution over values:
{{"status": [["ok", 0.9], ["err:...", 0.1]], "effect:...": [[value, p], ...]}}
Write values exactly as they appear below when you mean the same value. Probabilities sum to at most 1; any
remainder is the probability of a value you did not list.

VALUES EACH REQUESTED FIELD HAS TAKEN SO FAR (value: count for this action / count overall):
{vocab}

RECENT TOOL CALLS (oldest first; "state" is the observable state before the call):
{history}

NEW CALL:
{query}

Predict the fields: {targets}"""


def _short(x: Any, n: int) -> str:
    s = json.dumps(x, default=str, sort_keys=True) if not isinstance(x, str) else x
    return s if len(s) <= n else s[: n - 3] + "..."


def render_transition(tr: Transition, outcome: dict[str, Any] | None, state_chars: int = 240,
                      doc_chars: int = 240) -> str:
    """One transition as the agent saw it. ``outcome``: the fields revealed by then (None for the query)."""
    parts = [f"action: {tr.action}", f"args: {_short(tr.args or {}, 200)}"]
    if tr.pre:
        parts.append(f"state: {_short(tr.pre, state_chars)}")
    if outcome is not None:
        parts.append(f"outcome: {_short(outcome, 300)}")
        if tr.obs and tr.action == "read_docs":
            parts.append(f"text: {_short(tr.obs, doc_chars)}")
    return " | ".join(parts)


class LLMOutcomePredictor:
    """Builds the equal-context prompt, calls the injected chat client, parses the distribution."""

    def __init__(self, chat: Callable[[list[dict[str, str]]], str], *, context_chars: int = 8000,
                 same_action: int = 20, other: int = 10, vocab_k: int = 12, query_state_chars: int = 1500) -> None:
        self.chat = chat
        self.context_chars = context_chars
        self.same_action = same_action
        self.other = other
        self.vocab_k = vocab_k
        self.query_state_chars = query_state_chars
        self.calls = 0
        self.parse_failures = 0
        self.last_prompt = ""

    # ------------------------------------------------------------------ prompt
    def build_messages(self, history: list[tuple[Transition, dict[str, Any]]], query: Transition,
                       targets: list[str]) -> list[dict[str, str]]:
        same_ = [x for x in history if x[0].action == query.action][-self.same_action:]
        others = [x for x in history if x[0].action != query.action][-self.other:]
        keep = {id(x[0]) for x in same_ + others}
        chosen = [x for x in history if id(x[0]) in keep]  # chronological
        lines = [render_transition(tr, oc) for tr, oc in chosen]
        while lines and sum(len(s) + 1 for s in lines) > self.context_chars:
            lines.pop(0)  # drop the oldest first
        vocab = []
        for t in targets:
            per_a, glob = Counter(), Counter()
            for tr, oc in history:
                if t in oc:
                    glob[vkey(oc[t])] += 1
                    if tr.action == query.action:
                        per_a[vkey(oc[t])] += 1
            top = sorted(glob, key=lambda k: (-per_a[k], -glob[k], k))[: self.vocab_k]
            vocab.append(f"{t}: " + ("; ".join(f"{k}: {per_a[k]}/{glob[k]}" for k in top) or "(none yet)"))
        q = render_transition(query, None, state_chars=self.query_state_chars)
        prompt = INSTRUCTIONS.format(vocab="\n".join(vocab), history="\n".join(lines) or "(none)", query=q,
                                     targets=", ".join(targets))
        self.last_prompt = prompt
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    # ------------------------------------------------------------------ parse
    def parse(self, text: str, targets: list[str]) -> dict[str, dict[str, float]] | None:
        """-> {target: {value key: p}} (normalised so the listed mass is <= 1), or None if unparseable."""
        start, end = (text or "").find("{"), (text or "").rfind("}")
        try:
            data = json.loads(text[start:end + 1]) if start >= 0 and end > start else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return None
        out: dict[str, dict[str, float]] = {}
        for t in targets:
            raw = data.get(t)
            pairs: list[tuple[Any, float]] = []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], (int, float)):
                        pairs.append((item[0], float(item[1])))
            elif isinstance(raw, dict):  # tolerated: {"value": p}
                pairs = [(k, float(v)) for k, v in raw.items() if isinstance(v, (int, float))]
            d: dict[str, float] = {}
            for v, p in pairs:
                if p > 0 and math.isfinite(p):
                    d[vkey(v)] = d.get(vkey(v), 0.0) + p
            z = sum(d.values())
            if z > 1.0:
                d = {k: p / z for k, p in d.items()}
            out[t] = d
        return out

    def predict(self, history: list[tuple[Transition, dict[str, Any]]], query: Transition,
                targets: list[str]) -> dict[str, dict[str, float]] | None:
        msgs = self.build_messages(history, query, targets)
        self.calls += 1
        try:
            text = self.chat(msgs)
        except Exception as e:  # noqa: BLE001 -- budget guard or transport failure: no prediction
            if isinstance(e, BudgetStop):
                raise
            text = ""
        got = self.parse(text, targets)
        if got is None:
            self.parse_failures += 1
        return got


def p_of(dist: dict[str, float] | None, observed: Any) -> float:
    """Probability of the observed value: its listed mass, else the unlisted remainder (floored like every other
    predictor in ``swm2.wm.prequential``)."""
    if not dist:
        return FLOOR
    k = vkey(observed)
    if k in dist:
        return max(FLOOR, dist[k])
    alt = {vkey(str(observed)), json.dumps(str(observed))}  # an LLM may quote a number
    for a in alt:
        if a in dist:
            return max(FLOOR, dist[a])
    return max(FLOOR, 1.0 - sum(dist.values()))


def slot_entry(dist: dict[str, float] | None, observed: Any) -> dict[str, Any]:
    if not dist:
        return {"value": None, "has": False, "hit": False, "conf": 0.0, "p_obs": FLOOR}
    top = max(sorted(dist), key=lambda k: dist[k])
    tv = json.loads(top)
    return {"value": tv, "has": True, "hit": bool(same(tv, observed) or p_of({top: 1.0}, observed) == 1.0),
            "conf": round(dist[top], 4), "p_obs": round(p_of(dist, observed), 6)}


# ---------------------------------------------------------------------------------------------- comparison
def visible_history(trs: list[Transition], i: int) -> list[tuple[Transition, dict[str, Any]]]:
    """Transitions before i with the outcome fields revealed by then: reward only for finished episodes."""
    ep = trs[i].episode
    out = []
    for tr in trs[:i]:
        oc = {k: v for k, v in tr.outcome.items() if v is not None and not (k == "reward" and tr.episode == ep)}
        out.append((tr, oc))
    return out


def query_targets(tr: Transition) -> list[str]:
    return [t for t in tr.outcome if (t == "status" or t.startswith("effect:")) and tr.outcome[t] is not None]


def sample_indices(trs: list[Transition], per_stratum: int, seed: int, min_pos: int) -> dict[str, list[int]]:
    """Stratified sample: writes and reads (by the default name-prefix rule), uniformly within each stratum."""
    rng = random.Random(seed)
    strata: dict[str, list[int]] = {"write": [], "read": []}
    for i, tr in enumerate(trs):
        if i < min_pos or not query_targets(tr):
            continue
        strata["read" if is_read_action(tr.action) else "write"].append(i)
    return {s: sorted(rng.sample(ix, min(per_stratum, len(ix)))) for s, ix in strata.items()} | \
        {"_population": {s: len(ix) for s, ix in strata.items()}}  # type: ignore[dict-item]


class BudgetStop(RuntimeError):
    pass


def compare(trs: list[Transition], predictor: LLMOutcomePredictor, sample: dict[str, list[int]],
            *, log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """World model + frequency baselines prequentially on the whole stream (``run_stream``, episode-delayed
    reward), the LLM on the sampled transitions; per-slot rows for every predictor on the same slots."""
    res = run_stream(trs, reward_delay="episode")
    by = {(r["tid"], r["target"]): r for r in res["slots"]}
    rows = []
    stopped = None
    for stratum in ("write", "read"):
        for i in sample.get(stratum, []):
            tr = trs[i]
            targets = query_targets(tr)
            try:
                dist = predictor.predict(visible_history(trs, i), tr, targets)
            except BudgetStop as e:
                stopped = str(e)
                break
            for t in targets:
                base = by.get((tr.id, t))
                if base is None:
                    continue
                row = {k: base[k] for k in ("tid", "target", "group", "action", "observed", "wm", "freq_global",
                                            "freq_action", "freq_sig")}
                row["stratum"] = stratum
                row["llm"] = slot_entry((dist or {}).get(t), tr.outcome[t])
                rows.append(row)
            log(f"  {stratum} {i} {tr.action} {targets} parsed={dist is not None}")
        if stopped:
            break
    model = res["model"]
    model.close()
    return {"rows": rows, "population": sample.get("_population", {}), "stopped": stopped,
            "llm_calls": predictor.calls, "parse_failures": predictor.parse_failures,
            "wm_overall_stream": _metrics(res["slots"], "wm")}


WHOS = ["wm", "llm", "freq_sig", "freq_action", "freq_global"]


def _ll(r: dict[str, Any], who: str) -> float:
    return -math.log(max(FLOOR, r[who]["p_obs"]))


def bootstrap_diff(rows: list[dict[str, Any]], a: str, b: str, fn: Callable[[dict, str], float], n_boot: int = 2000,
                   seed: int = 0) -> dict[str, float]:
    """Paired bootstrap over transitions (all slots of a transition resampled together) of mean(a) - mean(b)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["tid"], []).append(r)
    keys = sorted(groups)
    if not keys:
        return {}

    def stat(ks: Iterable[str]) -> float:
        rs = [r for k in ks for r in groups[k]]
        return sum(fn(r, a) - fn(r, b) for r in rs) / len(rs)

    rng = random.Random(seed)
    boots = sorted(stat([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(n_boot))
    return {"diff": round(stat(keys), 4), "ci95": [round(boots[int(0.025 * n_boot)], 4),
                                                   round(boots[int(0.975 * n_boot) - 1], 4)]}


def summarize(cmp: dict[str, Any]) -> dict[str, Any]:
    rows = cmp["rows"]
    hit = lambda r, w: float(r[w]["hit"])  # noqa: E731
    out: dict[str, Any] = {"n_slots": len(rows), "n_transitions": len({r["tid"] for r in rows}),
                           "llm_calls": cmp["llm_calls"], "parse_failures": cmp["parse_failures"],
                           "stopped": cmp["stopped"], "population": cmp["population"]}
    out["overall"] = {w: _metrics(rows, w) for w in WHOS}
    out["by_stratum"] = {s: {w: _metrics([r for r in rows if r["stratum"] == s], w) for w in WHOS}
                         for s in ("write", "read")}
    out["by_group"] = {g: {w: _metrics([r for r in rows if r["group"] == g], w) for w in WHOS}
                       for g in sorted({r["group"] for r in rows})}
    out["paired"] = {f"{a}_minus_{b}": {"logloss": bootstrap_diff(rows, a, b, _ll), "acc": bootstrap_diff(rows, a, b, hit)}
                     for a, b in (("llm", "wm"), ("freq_sig", "wm"), ("llm", "freq_sig"))}
    pop = cmp["population"]
    tot = sum(pop.values()) or 1
    out["population_weighted"] = {}  # strata re-weighted to their share of the stream
    for w in WHOS:
        acc = ll = 0.0
        for s, n in pop.items():
            sub = [r for r in rows if r["stratum"] == s]
            if sub:
                acc += n / tot * sum(r[w]["hit"] for r in sub) / len(sub)
                ll += n / tot * sum(_ll(r, w) for r in sub) / len(sub)
        out["population_weighted"][w] = {"acc": round(acc, 4), "logloss": round(ll, 4)}
    return out


# ---------------------------------------------------------------------------------------------- live client
class LLMClientChat:
    """``chat(messages) -> str`` over ``swm.llm.LLMClient``, stopping before the run cap could be crossed: a call
    is made only if spent + 2 x the largest call so far (or ``first_call_usd``) stays within ``cap``."""

    def __init__(self, model: str, run_id: str, cap: float, max_tokens: int = 500,
                 first_call_usd: float = 0.004, run_cap: float | None = None, avoid_peak: bool = True) -> None:
        from swm.llm import LLMClient

        self.client = LLMClient(model, run_id=run_id, run_cap_usd=run_cap if run_cap is not None else cap,
                                thinking=False)
        self.cap = cap  # this process's share (several processes may share one run id and its run cap)
        self.avoid_peak = avoid_peak
        self.max_tokens = max_tokens
        self.spent = 0.0
        self.max_call = first_call_usd
        self.n = 0
        self.tokens = Counter()

    def __call__(self, messages: list[dict[str, str]]) -> str:
        from swm.llm import _deepseek_is_peak

        if self.avoid_peak and self.client.provider == "deepseek" and _deepseek_is_peak():
            raise BudgetStop("DeepSeek peak pricing hours: stopped (pre-registered)")
        if self.spent + 2 * self.max_call > self.cap:
            raise BudgetStop(f"spend guard: ${self.spent:.4f} spent, next call could exceed ${self.cap:.2f}")
        already = self.client._spent_run  # includes earlier spend under this run id (ledger)
        if already + 2 * self.max_call > self.client.run_cap_usd:
            raise BudgetStop(f"run cap guard: ${already:.4f} spent under {self.client.run_id}")
        res = self.client.chat(messages, purpose="baseline_predict", max_tokens=self.max_tokens, temperature=0.0,
                               json_mode=True, meta={"what": "criterion B LLM-without-WM baseline"})
        self.n += 1
        self.spent += res.usage.cost_usd
        self.max_call = max(self.max_call, res.usage.cost_usd)
        self.tokens.update({"prompt": res.usage.prompt_tokens, "cached": res.usage.cached_tokens,
                            "completion": res.usage.completion_tokens})
        return res.text


def load_stream(path: str | Path) -> list[Transition]:
    with open(path) as f:
        return [Transition.from_dict(json.loads(line)) for line in f if line.strip()]


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stream", action="append", default=[], help="name=path of a transitions JSONL")
    ap.add_argument("--per-stratum", type=int, default=40)
    ap.add_argument("--min-pos", type=int, default=50)
    ap.add_argument("--all-status", action="append", default=[],
                    help="name: score every transition of this stream (the toy criterion-B stream)")
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--run-id", default="p2dev_wm_llmbase")
    ap.add_argument("--cap", type=float, default=0.60, help="this process's spend share (USD)")
    ap.add_argument("--run-cap", type=float, default=0.60, help="LLMClient run cap for the run id (USD)")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if not a.run_id.startswith("p2dev_"):
        raise SystemExit("run ids must start with p2dev_")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chat = LLMClientChat(a.model, a.run_id, a.cap, run_cap=a.run_cap)
    results = {}
    for k, spec in enumerate(a.stream):
        name, path = spec.split("=", 1)
        trs = load_stream(path)
        if name in a.all_status:
            idx = [i for i, tr in enumerate(trs) if query_targets(tr)]
            sample = {"write": [i for i in idx if not is_read_action(trs[i].action)],
                      "read": [i for i in idx if is_read_action(trs[i].action)]}
            sample["_population"] = {s: len(v) for s, v in sample.items()}  # type: ignore[assignment]
        else:
            sample = sample_indices(trs, a.per_stratum, a.seed + k, a.min_pos)
        pred = LLMOutcomePredictor(chat)
        t0 = time.time()
        cmp = compare(trs, pred, sample, log=lambda s: print(s, flush=True))
        summ = summarize(cmp)
        summ.update(stream=name, path=str(path), seconds=round(time.time() - t0, 1), spent_so_far=round(chat.spent, 6))
        results[name] = summ
        (out / f"{name}.rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in cmp["rows"]))
        (out / f"{name}.json").write_text(json.dumps(summ, indent=1, default=str))
        (out / f"{name}.last_prompt.txt").write_text(pred.last_prompt)
        print(name, json.dumps({w: summ["overall"][w] for w in ("wm", "llm", "freq_sig")}), flush=True)
        if summ["stopped"]:
            break
    meta = {"model": a.model, "run_id": a.run_id, "cap": a.cap, "calls": chat.n, "spent_usd": round(chat.spent, 6),
            "tokens": dict(chat.tokens), "streams": list(results)}
    (out / "SUMMARY.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1, default=str))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
