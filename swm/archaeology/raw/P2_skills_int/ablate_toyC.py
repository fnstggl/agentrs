"""Toy C anomaly: $0 ablations (scripted fakes, toy env; mechanics only, not evidence).

Re-runs criterion C's two arms exactly as experiments/p2/acceptance.py:crit_C builds them (SWMConfig(engine="E4",
l3_every=10); SkillAwareToyExecutor + ScriptedSkillLearner + ScriptedL1; ToyShopDev(n=60, seed=0,
orders_per_task=(2,2), p_pending=0.0); TemplateSkillWriter bound as the skills model), plus variants that switch
off one suspected channel at a time. No code under src/ is changed: the variants are subclasses / monkeypatches
that live in this script only.

  off            skills component dormant (NullSkills)                     = recorded system_off
  on             skills bound, executor may call skills                    = recorded system_on
  on_noexec      skills bound (capture, L2 skill tools, admission, L3), executor never calls a skill tool
  on_hide_all    as on, but the world model (L0/L1) never sees transitions whose source is skill:* or probe:*
  on_hide_probe  as on, but the world model never sees the component's read-back probes (probe:skills)
  on_hide_reads  as on, but the world model never sees READS made by a skill or a probe (skill writes still seen)
  off_noredundant / on_noredundant   as off / on, with L3's "redundant" hypothesis retirement switched off
  on_noretry_skill  as on, but the executor's retry path (escalate after a failed refund) never uses a skill
                 (the executor's skill policy then matches its pre-registered description: "predicted ok" only)

Usage:  cd swm && PYTHONPATH=src <swm venv python> archaeology/raw/P2_skills_int/ablate_toyC.py [variant ...]
        SWM_DIAG_SEED=<k> (default 0 = the recorded run's seed) re-draws the toy task stream.
System roots go to $SWM_DIAG_ROOT (default: a temp dir; never inside the repo). Writes ablate_toyC.json beside this
file. The expected decision per order is recomputed with ToyShopDev.expected for the diagnosis only.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[2]
sys.path.insert(0, str(SWM / "src"))
os.environ.setdefault("SWM_COST_LEDGER", str(SWM / "results" / "cost_ledger.jsonl"))

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core import plugins as core_plugins  # noqa: E402
from swm2.core.fakes import ScriptedL1  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402
from swm2.skills.fakes import ScriptedSkillLearner, SkillAwareToyExecutor, TemplateSkillWriter  # noqa: E402
from swm2.wm.features import is_read_action  # noqa: E402

N, SEED = 60, int(os.environ.get("SWM_DIAG_SEED", "0"))  # seed 0 = the recorded C run
RECORDED = json.loads((SWM / "results/p2_dev/acceptance_skillsint/C/toy_fake/summary.json").read_text())
CMP = RECORDED["measured"]["comparison"]["instances"]


def dev() -> ToyShopDev:
    return ToyShopDev(n_tasks=N, seed=SEED, orders_per_task=(2, 2), p_pending=0.0)


class NoSkillExecutor(SkillAwareToyExecutor):
    """Never calls a skill tool (sees them, ignores them)."""

    @staticmethod
    def _skills(tools):  # type: ignore[override]
        return []


class NoRetrySkillExecutor(SkillAwareToyExecutor):
    """Uses a skill only for a write the world model predicted ok; the retry path stays primitive."""

    def _next(self, st, names, skills):  # type: ignore[override]
        if st["phase"] != "inspect" and st["queue"]:
            oid, amt, action, source = st["queue"].pop(0)
            return self._write(names, skills, [(oid, amt, action)], source, single=False)
        return super()._next(st, names, skills)


# ------------------------------------------------------------------ world-model hiding (monkeypatch, this process)
_ORIG_AFTER = core_plugins.WorldModelRuntime.after_action
HIDE: dict[str, bool] = {"on": False, "probe_only": False, "reads_only": False}


def _hidden(tr) -> bool:
    if not HIDE["on"]:
        return False
    src = str(getattr(tr, "source", "llm"))
    if not src.startswith(("skill:", "probe:")):
        return False
    if HIDE["probe_only"]:
        return src.startswith("probe:")
    if HIDE["reads_only"]:
        return is_read_action(tr.action)
    return True


def _after(self, ctx, tr):
    if _hidden(tr):
        self._pending = None
        self.inner.pending.pop(ctx.task.id, None)
        self.trace["steps"].append({"step": tr.step, "turn": tr.turn, "source": tr.source, "action": tr.action,
                                    "key": tr.action, "args": dict(tr.args or {}), "ok": tr.ok,
                                    "obs": tr.observation[:300], "hidden_from_wm": True, "note": None,
                                    "id": f"{self.inner.env or tr.env}:{ctx.task.id}:{tr.step}"})
        return None
    return _ORIG_AFTER(self, ctx, tr)


core_plugins.WorldModelRuntime.after_action = _after

# ------------------------------------------------------------------ L3 redundancy retirement off (monkeypatch)
from swm2.learner import levels as _levels  # noqa: E402
from swm2.wm import model as _wm_model  # noqa: E402

_ORIG_REDUNDANT = _levels._redundant
NO_REDUNDANT = {"on": False}
_levels._redundant = lambda wm: [] if NO_REDUNDANT["on"] else _ORIG_REDUNDANT(wm)

# instrumentation: when is the relational "exceeds the order total" rule retired, and why
RULE = [["eq", "action", "refund"], ["eqp", "args.order_id", "order.order_id"], ["lep", "order.total", "args.amount"]]
RETIRED: list[dict] = []
_ORIG_RETIRE = _wm_model.WorldModel.retire


def _retire(self, hid, reason):
    h = self.hyps.get(hid)
    if h is not None and h.target == "status" and [[x.op, x.path, x.value] for x in h.lits] == RULE:
        st = self.stats[hid]
        RETIRED.append({"hid": hid, "reason": reason, "wm_seq": self.baseline.seq, "n": st.n,
                        "acc": round(st.acc, 4) if hasattr(st, "acc") else None})
    return _ORIG_RETIRE(self, hid, reason)


_wm_model.WorldModel.retire = _retire


# ------------------------------------------------------------------ one arm
def run(variant: str, root: Path) -> dict:
    HIDE.update(on=variant.startswith("on_hide"), probe_only=variant == "on_hide_probe",
                reads_only=variant == "on_hide_reads")
    NO_REDUNDANT["on"] = variant.endswith("_noredundant")
    RETIRED.clear()
    ex = {"on_noexec": NoSkillExecutor, "on_noretry_skill": NoRetrySkillExecutor}.get(variant, SkillAwareToyExecutor)()
    d = dev()
    swm = SWMv2(root / variant, SWMConfig(engine="E4", l3_every=10), executor_llm=ex,
                learner_llm=ScriptedSkillLearner(), l1_llm=ScriptedL1(), is_read=None)
    if not variant.startswith("off"):
        swm.skills.bind(swm, llm=TemplateSkillWriter(), dev=d, run_id=f"p2dev_skills_diag_{variant}")
    t0 = time.time()
    recs = swm.run_stream(d, d.task_refs(), stream="C")
    ok = {r["ref"]: bool(r["feedback"]["success"]) for r in recs}
    eps = {}
    for p in sorted((root / variant / "episodes").glob("ep*.json")):
        e = json.loads(p.read_text())
        eps[e["ref"]] = e
    # decisions per order, and what made each wrong one
    wrong = Counter()
    skill_writes = Counter()
    for ref, e in eps.items():
        dec: dict[str, str] = {}
        for s in e["wm"]["steps"]:
            if s["action"] == "escalate" and s["ok"]:
                dec.setdefault(s["args"]["order_id"], "escalate")
            elif s["action"] == "refund" and s["ok"]:
                dec[s["args"]["order_id"]] = "refund"
            if s["action"] in ("refund", "escalate") and str(s["source"]).startswith("skill:"):
                skill_writes[s["source"]] += 1
        for r in d.requests(ref):
            exp = d.expected(r, e["t"])
            got = dec.get(r.order_id, "none")
            if got != exp:
                wrong[f"{got} (expected {exp})"] += 1
    wm_sources = Counter()
    tp = root / variant / "ckpt" / "wm" / "transitions.jsonl"
    if tp.exists():
        for line in tp.read_text().splitlines():
            x = json.loads(line)
            s = x.get("source")
            wm_sources[(s or {}).get("source", "?") if isinstance(s, dict) else str(s)] += 1
    st = swm.skills.status() if hasattr(swm.skills, "status") else {}
    return {"variant": variant, "seconds": round(time.time() - t0, 1),
            "success_all60": round(sum(ok.values()) / len(ok), 4),
            "success_recorded_comparison_set": round(sum(ok[i] for i in CMP) / len(CMP), 4) if SEED == 0 else None,
            "success_by_block_of_10": [sum(ok[r] for r in d.task_refs()[k:k + 10]) for k in range(0, N, 10)],
            "wrong_decisions": dict(wrong), "skill_writes": dict(skill_writes),
            "wm_transitions_by_source": dict(wm_sources),
            "skills_by_status": (st or {}).get("by_status"),
            "relational_exceeds_total_rule": {"status": next((h.status for h in swm.wm.hyps.values()
                                                              if h.target == "status" and h.lits
                                                              and [[x.op, x.path, x.value] for x in h.lits] == RULE), "never proposed"),
                                              "retirements": list(RETIRED)},
            "l3_wm_revision_applied": [json.loads(p.read_text()).get("wm_revision", {}).get("applied")
                                       for p in sorted((root / variant / "l3").glob("l3_*.json"))],
            "ok_by_ref": ok}


def main() -> None:
    variants = sys.argv[1:] or ["off", "on", "on_noexec", "on_hide_all", "on_hide_probe", "on_hide_reads",
                                "on_noretry_skill"]
    root = Path(os.environ.get("SWM_DIAG_ROOT") or tempfile.mkdtemp(prefix="swm_diag_toyC_"))
    print("roots:", root, flush=True)
    out_p = HERE / ("ablate_toyC.json" if SEED == 0 else f"ablate_toyC_seed{SEED}.json")
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    out.setdefault("label", "mechanics only, not evidence (scripted fake LLMs; toy environment); $0")
    out.setdefault("variants", {})
    for v in variants:
        res = run(v, root)
        out["variants"][v] = res
        print(json.dumps({k: res[k] for k in res if k != "ok_by_ref"}), flush=True)
        out_p.write_text(json.dumps(out, indent=1, default=str))
    # paired comparison against off, if both present
    vs = out["variants"]
    if "off" in vs:
        off = vs["off"]["ok_by_ref"]
        out["paired_vs_off"] = {v: dict(Counter(f"({r['ok_by_ref'][k]},{off[k]})" for k in off))
                                for v, r in vs.items() if v != "off"}
    out_p.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out.get("paired_vs_off"), indent=1))


if __name__ == "__main__":
    main()
