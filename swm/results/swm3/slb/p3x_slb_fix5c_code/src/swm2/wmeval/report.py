"""Markdown rendering of the machine-readable report (one table per split and target, all predictors)."""
from __future__ import annotations

from typing import Any

ORDER = ("W0", "W1", "W2", "W3", "W4", "W5", "W5raw", "W5log")


def _f(x: Any, nd: int = 4) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _ci(d: dict[str, Any] | None, nd: int = 4, signed: bool = False) -> str:
    if not d or d.get("est") is None:
        return "–"
    s = "+" if signed else ""
    if d.get("lo") is None:
        return f"{d['est']:{s}.{nd}f}"
    return f"{d['est']:{s}.{nd}f} [{d['lo']:{s}.{nd}f}, {d['hi']:{s}.{nd}f}]"


def table(rep: dict[str, Any], binary: bool) -> str:
    if not rep or not rep.get("predictors"):
        return f"(no rows: n={rep.get('n', 0) if rep else 0})\n"
    head = ["pred", "acc", "log loss", "Brier", "ECE", "coverage", "Δacc vs W1 [95% CI]", "Δlog loss vs W1 [95% CI]",
            "covered-only: n / acc / Δacc vs W1"]
    if binary:
        head += ["AUROC", "AUPRC", "ΔAUPRC vs W1", "P/R @0.5", "P/R @0.8"]
    lines = [f"n={rep['n']}, task clusters={rep['n_clusters']}" + (
        f", positives={next(iter(rep['predictors'].values())).get('positives')}" if binary else ""), "",
        "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    names = [n for n in ORDER if n in rep["predictors"]] + [n for n in rep["predictors"] if n not in ORDER]
    for n in names:
        r = rep["predictors"][n]
        d = r.get("diff_vs_W1", {})
        cv = r.get("covered", {})
        cvs = "–"
        if cv.get("n"):
            cvs = f"{cv['n']} / {_f(cv['accuracy']['est'])} / {_ci(cv['diff_vs_W1']['accuracy'], signed=True)}"
        elif cv.get("n") == 0:
            cvs = "0"
        row = [n, _f(r["accuracy"]["est"]), _f(r["log_loss"]["est"]), _f(r["brier"]["est"]), _f(r["ece"]["est"]),
               _f(r["coverage"]["est"], 3), _ci(d.get("accuracy"), signed=True), _ci(d.get("log_loss"), signed=True),
               cvs]
        if binary:
            def pr(k: str) -> str:
                x = r.get(k) or {}
                return f"{_f(x.get('precision'), 2)}/{_f(x.get('recall'), 2)} ({x.get('flagged', 0)})"
            row += [_f(r["auroc"]["est"], 3), _f(r["auprc"]["est"], 3), _ci(d.get("auprc"), 3, True), pr("at_0.5"),
                    pr("at_0.8")]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


BINARY = ("status", "status+0", "status+1", "status+2", "allok2", "allok3", "effect")


def render(report: dict[str, Any]) -> str:
    m = report["meta"]
    out = ["# swm2.wmeval -- offline world-model predictor evaluation", "",
           f"Generated {m['generated']}; {m['ci']}; B={m['bootstrap']}; reference predictor W1.",
           "`full` view: abstentions are answered by W1. Status = binary ok/err (positive class = err).",
           "P/R @t = precision/recall of flagging P(err) >= t (number flagged).", "",
           "## Corpus", "", "| source | episodes | tasks | transitions | error rate |", "|---|---|---|---|---|"]
    for s, v in m["corpus"].items():
        out.append(f"| {s} | {v['episodes']} | {v['tasks']} | {v['transitions']} | {v['error_rate']} |")
    out.append("")
    for split, body in report["splits"].items():
        out += [f"## {split}", ""]
        if split == "f_learning_curve":
            for k, v in body.items():
                out += [f"### train on first {k} stream episodes ({v['train_transitions']} transitions) -- status", "",
                        table(v["status"], True)]
            continue
        if split == "h_synthetic_connectivity_flip":
            out += [f"units flipped: {body['units']}; flipped calls: {body['n_flipped']}", "",
                    "### flipped calls (all now fail) -- status", "", table(body["flipped_calls"], True),
                    "### other calls -- status", "", table(body["other_calls"], True)]
            for key in ("by_kth_flipped_call", "by_position_in_episode", "by_episodes_since_shift"):
                bins = body[key]
                if not bins:
                    continue
                names = [n for n in ORDER if n in next(iter(bins.values()))]
                out += [f"### mean P(err) on flipped calls, {key}", "",
                        "| bin | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
                for lab, cells in bins.items():
                    n = next(iter(cells.values()))["n"]
                    out.append(f"| {lab} | {n} | " + " | ".join(_f(cells[x]["mean_p_err"], 3) for x in names) + " |")
                out.append("")
            out += [body["note"], ""]
            continue
        for target, rep in body.items():
            out += [f"### {target}", "", table(rep, target in BINARY)]
    du = report.get("decision_utility") or {}
    for key, body in du.items():
        out += [f"## decision utility: {key}", "", f"**{body['label']}**", ""]
        fl = body["flagged_errors"]
        out += [f"actions={fl['n_actions']}, episodes={fl['n_episodes']}, errors={fl['n_errors']} "
                f"({fl['errors_per_episode']} per episode)", "",
                "| pred | threshold mode | thr | flagged | TP | FP | precision | recall | avoidable errors / episode "
                "[95% CI] | false alarms / episode |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n in [x for x in ORDER if x in fl["predictors"]]:
            for mode, r in fl["predictors"][n].items():
                out.append(f"| {n} | {mode} | {_f(r['threshold'], 3)} | {r['flagged']} | {r['tp']} | {r['fp']} | "
                           f"{_f(r['precision'], 3)} | {_f(r['recall'], 3)} | {_ci(r['avoidable_per_episode'], 3)} | "
                           f"{_f(r['false_alarms_per_episode'], 3)} |")
        out += ["", "redundant discovery: " + ", ".join(f"{k}={v}" for k, v in body["redundant_discovery"].items()
                                                         if not isinstance(v, dict)), ""]
        for k, v in (body.get("saveable") or {}).items():
            out.append(f"- saveable actions/episode, {k} (thr {v['threshold']}): {_ci(v['mean_saveable_per_episode'], 3)}"
                       f" of {v['mean_actions_per_episode']} actions/episode ({v['share_of_actions']} of actions); "
                       f"tasks with any saving {v['tasks_with_any_saving']}/{v['n_tasks']}")
        out.append("")
    for key, body in (report.get("models") or {}).items():
        out += [f"## models: {key}", ""]
        if "W1" in body:
            out.append(f"W1 backoff strengths: {body['W1']['strengths']}")
        if "W2" in body:
            out.append(f"W2 L2={body['W2']['l2']}, features={body['W2']['n_features']}; top weights: "
                       f"{body['W2']['top_weights'][:15]}")
        if "W3" in body:
            out += [f"W3 rules ({body['W3']['n_rules']}):", ""]
            out += [f"- {r['rule']} (support {r['support']}, p {r['p']}, gain {r['gain_nats_vs_W1']})"
                    for r in body["W3"]["rules"][:30]]
        if "W5" in body:
            out.append(f"W5: {body['W5']['summary']}")
        out.append("")
    return "\n".join(out)
