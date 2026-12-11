"""Cost estimate ($0) for Team SW's practice build ``swm_pro_1x_practice``: low / central / high USD from real ledger
rows, off-peak list prices (the harness refuses peak hours; peak prices are twice these).

    python experiments/p2/neo_ab/practice_cost.py [--json OUT.json]

Reuses ``cost_model.build_model()`` (NEO's model, read-only; method in its docstring) for everything that is not
practice: the 50-turn executor episode per model, the 1x builder per learning task (L1, L2, skills synthesis), the map
card. Practice adds, per learning-stream task:

* **executor episodes** of the build's STREAM executor (swm_pro_1x: ds-pro, the PREREG's builder-model stream;
  ``--stream-executor ds-flash`` variant shown too), priced as one 50-turn episode each (``cost_model`` curve; practice
  episodes carry no briefing or map card, so this overprices them slightly):
  natural pool episodes (low 0.5 / central 1.5 / high 4 = the cap; the run total is capped by the pool size, 240,
  since each pool task runs once), stream re-attempts (0 / 0.3 / 1 = the cap), SkillWeaver explore episodes
  (1 / 1.5 / 2 = the cap; the TEST branch runs a skill in the sandbox, no executor call);
* **builder calls** (ds-pro):
  - synthesis-sized calls (new skills, repair, SkillWeaver refine): token profile of the ledger's real
    ``skill_synthesize`` + ``skill_repair`` rows (item-A resynth and the skills smoke; prompt, cached, completion);
    low / central price the visible completion (thinking off, as the NEO builder), high adds the rows' reasoning
    tokens. Calls per task: synthesis 0.2 / 0.5 / 2, repair + refine 0.2 / 1.0 / 4 (the resynth made 2.2 repair
    calls per synthesis call);
  - small calls (propose, practice arguments, judge): prompt tokens measured by rendering the port's prompts on the
    AB catalogue (central about 2.2k, high about 5.2k: a two-service, 40-entry endpoint list), completion 300 /
    300 / 1500 tokens, no cache; calls per task 2 / 3 / 4;
  - the high case is also checked against the practice builder-token cap (120k per task): the high calls use less.
* **test variants** ``all`` and ``kn+skills`` of the build: ``cost_model``'s ds-flash test episode (``all`` with the
  map card), 100 test_dev tasks x 1 rep (pilot: 10).

Plans: (a) pilot -- 10 learning tasks + practice (pool: the full partition's, ``--pilot-pool``), learning only and
with the two variants on the 10 pilot test tasks; (b) the full build -- 100 learning tasks + practice; (c) its
``all`` and ``kn+skills`` variants on 100 test_dev tasks, 1 rep. Caps = high + 15%.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from neo_ab import cost_model as CM  # noqa: E402

SCEN = CM.SCEN
POOL_SIZE = 240
EXEC = {"pool": {"low": 0.5, "central": 1.5, "high": 4.0}, "reattempt": {"low": 0.0, "central": 0.3, "high": 1.0},
        "explore": {"low": 1.0, "central": 1.5, "high": 2.0}}
SYNTH = {"synth": {"low": 0.2, "central": 0.5, "high": 2.0}, "repair": {"low": 0.2, "central": 1.0, "high": 4.0}}
SMALL = {"calls": {"low": 2.0, "central": 3.0, "high": 4.0}, "prompt": {"low": 2200, "central": 2200, "high": 5200},
         "completion": {"low": 300, "central": 300, "high": 1500}}
PRACTICE_BUILDER_TOKENS = 120_000


def synth_profile() -> dict[str, float]:
    xs = [r for r in CM.all_rows_with(("skill_synthesize", "skill_repair"))
          if str(r.get("run_id", "")).startswith(("p2dev_skills_resynth", "p2dev_skills_smoke"))]
    m = lambda k: statistics.mean(float(x.get(k) or 0) for x in xs)  # noqa: E731
    return {"n": len(xs), "prompt_tokens": m("prompt_tokens"), "cached_tokens": m("cached_tokens"),
            "completion_visible": statistics.mean(max(0.0, float(x["completion_tokens"]) - float(
                x.get("reasoning_tokens") or 0)) for x in xs), "reasoning_tokens": m("reasoning_tokens"),
            "models": sorted({str(x.get("model")) for x in xs})}


def practice_per_task(model: dict[str, Any], sp: dict[str, float], stream_executor: str) -> dict[str, Any]:
    pr = model["prices_off_peak"]["ds-pro"]
    ex = model["executor"][stream_executor]
    out = {}
    for s in SCEN:
        o = sp["completion_visible"] + (sp["reasoning_tokens"] if s == "high" else 0.0)
        synth_call = CM.usd(sp["prompt_tokens"], sp["cached_tokens"], o, pr)
        n_syn = SYNTH["synth"][s] + SYNTH["repair"][s]
        small_call = CM.usd(SMALL["prompt"][s], 0.0, SMALL["completion"][s], pr)
        tokens = n_syn * (sp["prompt_tokens"] + o) + SMALL["calls"][s] * (SMALL["prompt"][s] + SMALL["completion"][s])
        out[s] = {"episodes_nonpool": EXEC["reattempt"][s] + EXEC["explore"][s], "pool_per_task": EXEC["pool"][s],
                  "episode_usd": ex[s]["usd"], "builder_usd": n_syn * synth_call + SMALL["calls"][s] * small_call,
                  "synth_call_usd": synth_call, "small_call_usd": small_call, "builder_tokens": round(tokens),
                  "within_practice_token_cap": tokens <= PRACTICE_BUILDER_TOKENS}
    return out


def learn_plan(model: dict[str, Any], pp: dict[str, Any], n_learn: int, stream_executor: str) -> dict[str, Any]:
    """swm_pro_1x learning (NEO model) + practice for ``n_learn`` tasks."""
    base = CM.plan(model, n_learn=n_learn, n_test=0, reps=1, builds=["swm_pro_1x"], variants=[],
                   stream_executor=stream_executor)["total"]
    out: dict[str, Any] = {}
    for s in SCEN:
        p = pp[s]
        pool = min(n_learn * p["pool_per_task"], POOL_SIZE)
        eps = pool + n_learn * p["episodes_nonpool"]
        prac = eps * p["episode_usd"] + n_learn * p["builder_usd"]
        out[s] = {"swm_pro_1x_learning": base[s], "practice_executor_episodes": round(eps, 1),
                  "practice_executor": round(eps * p["episode_usd"], 2),
                  "practice_builder": round(n_learn * p["builder_usd"], 2), "practice": round(prac, 2),
                  "total": round(base[s] + prac, 2)}
    out["cap_high_plus_15pct"] = round(out["high"]["total"] * 1.15, 2)
    return out


def test_plan(model: dict[str, Any], n_test: int) -> dict[str, Any]:
    v = CM.plan(model, n_learn=0, n_test=n_test, reps=1, builds=[],
                variants=["swm_pro_1x_practice:all", "swm_pro_1x_practice:kn+skills"])
    return {**v["total"], "items": [{k: r[k] for k in ("item", *SCEN)} for r in v["items"]]}


def summary() -> dict[str, Any]:
    model = CM.build_model()
    sp = synth_profile()
    out: dict[str, Any] = {"prices_off_peak_per_1M": model["prices_off_peak"], "synth_profile_ledger": sp,
                           "assumptions": {"executor_episodes_per_task": EXEC, "synthesis_sized_calls_per_task": SYNTH,
                                           "small_calls": SMALL, "pool_size": POOL_SIZE}}
    for se in ("ds-pro", "ds-flash"):
        pp = practice_per_task(model, sp, se)
        key = "builder_stream_ds-pro" if se == "ds-pro" else "stream_ds-flash"
        out[key] = {
            "per_task_practice": {s: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in pp[s].items()}
                                  for s in SCEN},
            "a_pilot_10_learning": learn_plan(model, pp, 10, se),
            "b_full_100_learning": learn_plan(model, pp, 100, se),
        }
    out["c_test_variants_100_tasks_1rep_ds-flash"] = test_plan(model, 100)
    out["a_pilot_test_variants_10_tasks_1rep_ds-flash"] = test_plan(model, 10)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    txt = json.dumps(summary(), indent=1, default=str)
    if a.json:
        Path(a.json).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
