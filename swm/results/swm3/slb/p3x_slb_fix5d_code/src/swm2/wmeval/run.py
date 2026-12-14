"""Offline evaluation of the predictor ladder W0..W5 on logged AutomationBench traces ($0: no LLM, no network).

    python -m swm2.wmeval.run --out results/swm3/wmeval/

Writes ``report.json`` (machine readable: per split, target and predictor -- accuracy, log loss, Brier, ECE,
coverage with task-cluster bootstrap CIs and paired differences vs W1; decision utility; model introspection) and
``report.md`` (the same as tables). Decision-utility numbers are counterfactual replays of logged episodes: offline
estimates, not live results.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import advisor, data, evalsuite, metrics, splits
from .context import unit_of
from .predictors import ladder
from .report import render

LEARNING_KS = (1, 2, 5, 10, 20, 40)
K_BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10 ** 9))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def summ(tab: evalsuite.Table, mask: np.ndarray | None = None, b: int = 1000) -> dict[str, Any]:
    return metrics.summarize(tab.arr, tab.clusters, binary=tab.binary, mask=mask, b=b, b_rank=max(50, b // 5))


def introspect(preds: Sequence[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in preds:
        if p.name == "W1":
            out["W1"] = {"strengths": {t: tab.m for t, tab in p.tabs.items()}, "n": p.n_fit}
        elif p.name == "W2":
            out["W2"] = {"l2": p.lam, "n_features": len(p.index), "top_weights": p.weights(25)}
        elif p.name == "W3":
            out["W3"] = {"n_rules": len(p.rules), "rules": [r.to_dict() for r in p.rules[:60]]}
        elif p.name == "W5":
            out["W5"] = {"summary": p.wm.summary()}
    return out


def subset_reports(tab: evalsuite.Table, train: list, test: list, b: int) -> dict[str, Any]:
    """Splits (b), (c), (e), (i) as row subsets of a frozen train/test table (rows are the test steps in order)."""
    assert len(test) == len(tab.clusters)
    masks = splits.unseen_combo_masks(train, test)
    out = {"b_unseen_action_arg": summ(tab, masks["unseen_combo"], b),
           "b1_unseen_action_key": summ(tab, masks["unseen_key"], b),
           "b2_seen_key_new_arg_pattern": summ(tab, masks["seen_key_new_pattern"], b),
           "c_unseen_entity_ids": summ(tab, splits.unseen_entity_mask(train, test), b),
           "e_context_dependent": summ(tab, splits.context_dependent_mask(train + test, test), b)}
    if tab.binary:
        y = tab.arr["W1"]["y"] == 1
        out["i_error_only_rows"] = summ(tab, y, b)
    return out


def run_frozen(preds: Sequence[Any], train: list, test: list, b: int, *, by_task: bool, seq: bool = True,
               effects: bool = True, targets: Sequence[str] = ("status", "shape")) -> dict[str, evalsuite.Table]:
    splits.train_test(train, test, by_task=by_task)
    evalsuite.fit_all(preds, train, effects=effects)
    return evalsuite.run(preds, test, targets, seq=seq, effects=effects)


def shift_synthetic(stream: list, base: list, with_w5: bool, n_units: int, t0: float) -> dict[str, Any]:
    """Flip one service unit to 'not connected' in every test episode; predictors pre-trained on the stream and
    updated online. Adaptation is read off the flipped calls in order."""
    ok_calls = Counter(unit_of(s.action) for e in base for s in e.steps if "/" in s.action and s.status == "ok")
    train_units = Counter(unit_of(s.action) for e in stream for s in e.steps if "/" in s.action and s.status == "ok")
    units = [u for u, _ in ok_calls.most_common() if train_units.get(u, 0) >= 10][:n_units]
    if not units:
        return {"units": [], "n_flipped": 0, "flipped_calls": {"n": 0}, "other_calls": {"n": 0},
                "by_kth_flipped_call": {}, "by_position_in_episode": {}, "by_episodes_since_shift": {},
                "note": "no service unit with enough successful training calls to flip"}
    rows: dict[str, list[dict[str, Any]]] = {}
    tabs_all = []
    for unit in units:
        flipped, flags = splits.flip_connectivity(base, unit)
        splits.assert_no_leakage(stream, flipped)
        preds = ladder(with_w5, online=True)
        for p in preds:
            p.fit(splits.steps(stream))
        tab = evalsuite.run(preds, flipped, ("status",), online=True)["status"]
        k = 0
        i = 0
        for ep_no, fl in enumerate(flags):
            j = 0
            for hit in fl:
                if hit:
                    k += 1
                    j += 1
                tab.meta[i].update({"flipped": hit, "k": k if hit else 0, "j": j if hit else 0, "unit": unit,
                                    "episodes_since_shift": ep_no + 1})
                i += 1
        tabs_all.append(tab)
        log(f"h_syn unit {unit}: {k} flipped calls", t0)
    tab = evalsuite.Table.concat(tabs_all)
    fl = tab.mask(lambda m: m["flipped"])
    out: dict[str, Any] = {"units": units, "n_flipped": int(fl.sum()),
                           "flipped_calls": summ(tab, fl, 500), "other_calls": summ(tab, ~fl, 500),
                           "by_kth_flipped_call": {}, "by_position_in_episode": {}, "by_episodes_since_shift": {}}
    base_arr = tab.arr["W1"]

    def cell(name: str, m: np.ndarray) -> dict[str, Any]:
        a = tab.arr[name]
        p = np.where(a["abst"], base_arr["p_pos"], a["p_pos"])[m]
        return {"n": int(m.sum()), "mean_p_err": round(float(p.mean()), 4) if m.any() else None,
                "accuracy": round(float((p >= 0.5).mean()), 4) if m.any() else None}

    for lo, hi in K_BINS:
        m = fl & tab.mask(lambda r: lo <= r["k"] <= hi)
        out["by_kth_flipped_call"][f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"] = {n: cell(n, m) for n in tab.arr}
    for lab, fn in (("1st", lambda r: r["j"] == 1), ("2nd", lambda r: r["j"] == 2), ("3rd+", lambda r: r["j"] >= 3)):
        m = fl & tab.mask(fn)
        out["by_position_in_episode"][lab] = {n: cell(n, m) for n in tab.arr}
    for lab, fn in (("1", lambda r: r["episodes_since_shift"] == 1), ("2-5", lambda r: 2 <= r["episodes_since_shift"] <= 5),
                    ("6-20", lambda r: 6 <= r["episodes_since_shift"] <= 20), ("21+", lambda r: r["episodes_since_shift"] >= 21)):
        m = fl & tab.mask(lambda r, fn=fn: r["j"] == 1 and fn(r))
        out["by_episodes_since_shift"][lab] = {n: cell(n, m) for n in tab.arr}
    out["note"] = ("by_episodes_since_shift: only the FIRST flipped call of each episode (no in-episode evidence "
                   "yet): what the model learned across episodes. by_position_in_episode: in-episode adaptation.")
    return out


def utility(tab: evalsuite.Table, thresholds: dict[str, Any], train_steps: list, test: list) -> dict[str, Any]:
    flags = advisor.flag_utility(tab, thresholds, len(test))
    red = advisor.redundant_discovery(train_steps, test)
    best = {}
    for mode in ("train", "calibrated_0.8"):
        for name in ("W1", "W4", "W5"):
            if name not in tab.arr or mode not in flags["predictors"][name]:
                continue
            thr = flags["predictors"][name][mode]["threshold"]
            r = advisor.saveable_per_task(tab, name, thr, red)
            if name != "W4":
                r.pop("per_task")  # the per-task breakdown is kept for W4 only (report size)
            best[f"{name}@{mode}"] = r
    return {"label": "OFFLINE counterfactual replay of logged episodes -- estimates, not live results",
            "flagged_errors": flags, "redundant_discovery": {k: v for k, v in red.items() if k != "per_task"},
            "saveable": best}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/swm3/wmeval/")
    ap.add_argument("--no-w5", action="store_true", help="skip the wrapped swm2.wm model (fast)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of stages to skip: a,d,f,h,cv")
    ap.add_argument("--max-probe-episodes", type=int, default=0, help="debug: cap the probe test set")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    skip = {x for x in a.skip.split(",") if x}
    w5, b, t0 = not a.no_w5, a.boot, time.time()
    eps = data.corpus(out, rebuild=a.rebuild_corpus)
    src = data.by_source(eps)
    stream, a_stream = src["r2_stream"], src["a_stream"]
    probes = [e for s in sorted(src) if s not in ("r2_stream", "a_stream") for e in src[s]]
    if a.max_probe_episodes:
        probes = probes[:: max(1, len(probes) // a.max_probe_episodes)]
    train_steps = splits.steps(stream)
    report: dict[str, Any] = {
        "meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "bootstrap": b, "cluster": "task",
                 "ci": "95% percentile, task-cluster bootstrap", "reference": "W1", "with_w5": w5,
                 "status_label": "binary form of swm2.wm classify_obs status (ok vs err:*)",
                 "full_view": "abstentions answered by W1; 'covered' = rows the predictor answers itself",
                 "corpus": {s: {"episodes": len(v), "tasks": len({e.task for e in v}),
                                "transitions": sum(len(e.steps) for e in v),
                                "error_rate": round(float(np.mean([x.status == "err" for e in v for x in e.steps])), 4)}
                            for s, v in src.items()},
                 "train_stream": {"episodes": len(stream), "transitions": len(train_steps),
                                  "errors": sum(s.status == "err" for s in train_steps)},
                 "probe_test": {"episodes": len(probes), "tasks": len({e.task for e in probes}),
                                "transitions": sum(len(e.steps) for e in probes)}},
        "splits": {}, "models": {}}
    S = report["splits"]
    thresholds: dict[str, Any] = {}

    # ---------------------------------------------------------------- (a) in-distribution prequential
    if "a" not in skip:
        preds = ladder(w5, online=True)
        seq_eps = stream + src["r2_probe_learned_r0"]
        tabs = evalsuite.run(preds, seq_eps, ("status", "status_detail", "shape"), online=True, logged=True)
        for t, tab in tabs.items():
            is_stream = tab.mask(lambda m: m["source"] == "r2_stream")
            S.setdefault("a_prequential_stream", {})[t] = summ(tab, is_stream, b)
            S.setdefault("a_prequential_probe_after_stream", {})[t] = summ(tab, ~is_stream, b)
        st = tabs["status"]
        thresholds = advisor.choose_thresholds(st, mask=st.mask(lambda m: m["source"] == "r2_stream"))
        report["thresholds_train_precision_0.8"] = thresholds
        report["models"]["online_after_stream_and_probe"] = introspect(preds)
        log("(a) prequential done", t0)

    # ---------------------------------------------------------------- (d) held-out tasks, + (b) (c) (e) (g) (i)
    frozen = None
    if "d" not in skip:
        frozen = ladder(w5, online=False)
        tabs = run_frozen(frozen, stream, probes, b, by_task=True)
        test_steps = splits.steps(probes)
        S["d_heldout_tasks"] = {t: summ(tabs[t], None, b) for t in ("status", "shape", "effect")}
        for name, rep in subset_reports(tabs["status"], train_steps, test_steps, b).items():
            S.setdefault(name, {})["status"] = rep
        for name, rep in subset_reports(tabs["shape"], train_steps, test_steps, b).items():
            S.setdefault(name, {})["shape"] = rep
        S["g_multistep"] = {t: summ(tabs[t], None, b) for t in evalsuite.SEQ_TARGETS}
        S["g_multistep"]["status+0"] = S["d_heldout_tasks"]["status"]
        report["models"]["frozen_on_stream"] = introspect(frozen)
        report["decision_utility"] = {"stream_to_probes": utility(tabs["status"], thresholds, train_steps, probes)}
        log("(d,b,c,e,g,i) frozen stream -> probes done", t0)

    # ---------------------------------------------------------------- (f) learning curves
    if "f" not in skip:
        S["f_learning_curve"] = {}
        probes_f = [e for e in probes if e.source.startswith("r2_probe")] or probes  # same-system probe episodes
        report["meta"]["learning_curve_test"] = {"episodes": len(probes_f),
                                                 "transitions": sum(len(e.steps) for e in probes_f)}
        for k, prefix in splits.prefixes(stream, LEARNING_KS):
            preds = ladder(w5, online=False)
            tabs = run_frozen(preds, prefix, probes_f, b, by_task=True, seq=False, effects=False,
                              targets=("status",))
            S["f_learning_curve"][str(k)] = {"train_transitions": sum(len(e.steps) for e in prefix),
                                             "status": summ(tabs["status"], None, max(200, b // 2))}
            log(f"(f) k={k} done", t0)

    # ---------------------------------------------------------------- (h) dynamics shift
    if "h" not in skip:
        preds = ladder(w5, online=False)
        tabs = run_frozen(preds, a_stream, stream, b, by_task=False, seq=False, effects=False, targets=("status",))
        S["h_cross_system_A_to_round2"] = {"status": summ(tabs["status"], None, b)}
        preds = frozen if frozen is not None else ladder(w5, online=False)
        tabs = run_frozen(preds, stream, a_stream, b, by_task=False, seq=False, effects=False, targets=("status",))
        S["h_cross_system_round2_to_A"] = {"status": summ(tabs["status"], None, b)}
        log("(h) cross-system done", t0)
        base = src["r2_probe_fresh_r0"] + src["r2_probe_fresh_r1"]
        S["h_synthetic_connectivity_flip"] = shift_synthetic(stream, base, w5, 3, t0)
        log("(h) synthetic shift done", t0)

    # ---------------------------------------------------------------- grouped 5-fold CV by task (more power; no W5)
    if "cv" not in skip:
        parts: dict[str, list] = {}
        sub: dict[str, dict[str, list]] = {}
        red_all, n_test = Counter(), 0
        for i, (tr, te) in enumerate(splits.kfold_by_task(eps, 5)):
            preds = ladder(False, online=False)
            tabs = run_frozen(preds, tr, te, b, by_task=True)
            for t, tab in tabs.items():
                parts.setdefault(t, []).append(tab)
            trs, tes = splits.steps(tr), splits.steps(te)
            m = splits.unseen_combo_masks(trs, tes)
            masks = {"b_unseen_action_arg": m["unseen_combo"], "b1_unseen_action_key": m["unseen_key"],
                     "b2_seen_key_new_arg_pattern": m["seen_key_new_pattern"],
                     "c_unseen_entity_ids": splits.unseen_entity_mask(trs, tes),
                     "e_context_dependent": splits.context_dependent_mask(trs + tes, tes)}
            for k, v in masks.items():
                sub.setdefault(k, []).append(v)
            red = advisor.redundant_discovery(trs, te)
            for k in ("searches", "redundant", "needed", "unused", "next_fetch_known"):
                red_all[k] += red[k]
            n_test += len(te)
            if i == 0:
                report["models"]["cv_fold0"] = introspect(preds)
            log(f"(cv) fold {i} done: train {len(trs)} test {len(tes)}", t0)
        cat = {t: evalsuite.Table.concat(v) for t, v in parts.items()}
        S["cv_heldout_tasks_5fold"] = {t: summ(cat[t], None, b) for t in ("status", "shape", "effect")}
        for k, v in sub.items():
            mk = np.concatenate(v)
            S["cv_" + k] = {"status": summ(cat["status"], mk, b), "shape": summ(cat["shape"], mk, b)}
        S["cv_i_error_only_rows"] = {"status": summ(cat["status"], cat["status"].arr["W1"]["y"] == 1, b)}
        S["cv_g_multistep"] = {t: summ(cat[t], None, b) for t in evalsuite.SEQ_TARGETS}
        S["cv_g_multistep"]["status+0"] = S["cv_heldout_tasks_5fold"]["status"]
        flags = advisor.flag_utility(cat["status"], {}, n_test)
        red_all = dict(red_all)
        red_all.update({"redundant_share": round(red_all["redundant"] / max(1, red_all["searches"]), 4),
                        "redundant_per_episode": round(red_all["redundant"] / max(1, n_test), 3),
                        "searches_per_episode": round(red_all["searches"] / max(1, n_test), 3)})
        report.setdefault("decision_utility", {})["cv_5fold"] = {
            "label": "OFFLINE counterfactual replay of logged episodes -- estimates, not live results",
            "flagged_errors": flags, "redundant_discovery": red_all}
        log("(cv) done", t0)

    report["meta"]["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "report.md").write_text(render(report))
    log(f"wrote {out / 'report.json'} and report.md", t0)
    return report


if __name__ == "__main__":
    main()
