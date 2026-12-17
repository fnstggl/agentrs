"""EXPLORATORY (not pre-registered; $0, sandbox only, no model calls): how much predictive value is in the libraries
themselves, independent of whether the LLM agent used them?

On the same 48 evaluation worlds and the same data, the same prequential protocol (refit before every tick, ticks
6..35, experimenter scales) is applied to:
  * ``auto_<lib>``: a schema-only agent -- at each of the 4 call ticks it grounds the library exactly like the LLM
    agent does (data so far only) and uses the top-ranked schema as its model for the next block;
  * ``fixed_<lib>_<ID>``: one schema used as the model for the whole episode;
  * ``step``: a hand-written generic program (persistence + ridge regression of each target's change on the change of
    every lever), written for the plumbing test before any paid run;
and compared with the LLM agents' AC from eval/records.jsonl.

    PYTHONPATH=src /home/user/carc/venv/bin/python experiments/swm3/gml_cru/exploratory_schema_only.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as RUN  # noqa: E402
from swm2.gml_cru import metrics as M  # noqa: E402
from swm2.gml_cru import runner as R  # noqa: E402
from swm2.gml_cru import stats as ST  # noqa: E402
from swm2.gml_cru.agent import EpisodeConfig  # noqa: E402
from swm2.gml_cru.sandbox import run_job  # noqa: E402
from swm2.gml_cru.schemas import Library, ground  # noqa: E402

RES = TRACK / "results" / "swm3" / "gml_cru"


def preq_preds(code: str, spec: dict, hist: list[dict], a: int, b: int) -> list:
    res = run_job([code], spec, {"main": hist[:b]}, [{"op": "preq", "hist": "main", "from": a, "to": b}])[0]
    if res.get("load") or not res.get("ops"):
        return [None] * (b - a)
    return M.preds_of(res["ops"][0])


def ac(preds: dict, spec: dict, hist: list[dict], probe: list[dict], cfg: EpisodeConfig) -> float | None:
    sc = M.scales(hist + probe, spec["targets"])
    ticks = list(range(min(cfg.calls), cfg.ticks))
    m = M.mean(M.series_errors([preds.get(t) for t in ticks], hist, ticks, sc))
    b = M.mean(M.persistence_errors(hist, ticks, sc))
    return M.ratio(m, b)


def one_world(w, libs: dict[str, Library], cfg: EpisodeConfig) -> dict:
    spec = w.public_spec()
    hist, probe = R.world_data(w, spec, cfg.ticks)
    bounds = list(cfg.calls) + [cfg.ticks]
    out = {"world": w.wid, "family": w.family, "transfer": w.transfer}
    preds = {}
    for t, p in zip(range(min(cfg.calls), cfg.ticks), preq_preds(RUN.STEP, spec, hist, min(cfg.calls), cfg.ticks)):
        preds[t] = p
    out["step"] = ac(preds, spec, hist, probe, cfg)
    for name, lib in libs.items():
        preds = {}
        picks = []
        for a, b in zip(bounds, bounds[1:]):
            g = ground(lib, spec, hist[:a])
            top = g["ranking"][0]["id"]
            picks.append(top)
            for t, p in zip(range(a, b), preq_preds(lib.get(top).code, spec, hist, a, b)):
                preds[t] = p
        out[f"auto_{name}"] = ac(preds, spec, hist, probe, cfg)
        out[f"picks_{name}"] = picks
        for s in lib.schemas:
            pr = dict(zip(range(min(cfg.calls), cfg.ticks), preq_preds(s.code, spec, hist, min(cfg.calls), cfg.ticks)))
            out[f"fixed_{name}_{s.id}"] = ac(pr, spec, hist, probe, cfg)
    return out


def main() -> None:
    cfg = EpisodeConfig()
    libs = {"exp12": Library.load(RES / "artifacts" / "library_exp.json").upto(12),
            "ctrl12": Library.load(RES / "artifacts" / "library_ctrl_matched.json")}
    worlds = RUN.eval_worlds(12)
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda w: one_world(w, libs, cfg), worlds))
    llm = {}
    for line in (RES / "eval" / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        llm.setdefault(r["world"], {})[r["arm"]] = r["preq"]["ratio"]
    for row in rows:
        for arm, v in llm[row["world"]].items():
            row[f"llm_{arm}"] = v
    keys = [k for k in rows[0] if k not in ("world", "family", "transfer") and not k.startswith("picks_")]
    summary = {"note": "EXPLORATORY, not pre-registered; $0 (sandbox only)", "n_worlds": len(rows),
               "AC_means": {k: ST.mean_ci([r[k] for r in rows]) for k in keys},
               "AC_means_per_relation": {rel: {k: ST.mean_ci([r[k] for r in rows if r["transfer"] == rel])
                                               for k in keys} for rel in ("compositional", "structural", "cross_impl")},
               "paired_vs_llm_fresh": {k: ST.paired([r["llm_fresh"] for r in rows], [r[k] for r in rows])
                                       for k in keys if k != "llm_fresh"},
               "auto_exp12_vs_auto_ctrl12": ST.paired([r["auto_ctrl12"] for r in rows], [r["auto_exp12"] for r in rows]),
               "picks": {name: {} for name in libs}}
    for name in libs:
        for r in rows:
            for p in r[f"picks_{name}"]:
                summary["picks"][name][p] = summary["picks"][name].get(p, 0) + 1
    (RES / "exploratory_schema_only.json").write_text(json.dumps(summary, indent=1, default=float))
    print("| program | AC mean [95% CI] | gain vs LLM fresh (positive = better) | wins/losses |\n|---|---|---|---|")
    for k in keys:
        s = summary["AC_means"][k]
        p = summary["paired_vs_llm_fresh"].get(k)
        g = "" if p is None else f"{p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] | {p['wins']}/{p['losses']}"
        print(f"| {k} | {s['mean']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] | {g} |")
    a = summary["auto_exp12_vs_auto_ctrl12"]
    print(f"\nauto_exp12 vs auto_ctrl12 (positive = exp better): {a['mean']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]"
          f" {a['wins']}/{a['losses']} p={a['sign_p']:.3f}")
    print("\nper relation (AC means):")
    for rel, d in summary["AC_means_per_relation"].items():
        print(rel, {k: round(v["mean"], 3) for k, v in d.items() if v["mean"] is not None})
    print("\npicks:", summary["picks"])


if __name__ == "__main__":
    main()
