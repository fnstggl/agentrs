"""Replay the PAID smoke (p2dev_skills_smoke) through the CURRENT pipeline, the way a fresh run would execute it:
the 4 recorded model outputs (llm_calls.jsonl, same order, same finish_reasons) are served by a fake model to
SkillsKit.synthesize, then SkillsKit.admit runs once per skill -- exactly resynth.py main() minus spend. No LLM call.

Optional argv[1]: a variant directory from build_variants.py (default: the real src/swm2).
Compares with summary.json (paid run) and summary_revalidated.json (the team's free revalidation).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
variant = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
sys.path.insert(0, str(HERE))
from _common import OUT, PILOT, SMOKE, task_name_from_file  # noqa: E402  (puts src/ first on sys.path)
if variant:
    sys.path.insert(0, str(variant))

from swm.llm import ChatResult, Usage  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv, is_dev  # noqa: E402
from swm2.skills.capture import TraceStore, from_v1_trajectory  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
import swm2.skills  # noqa: E402
assert variant is None or Path(swm2.skills.__file__).resolve().is_relative_to(variant), swm2.skills.__file__


class ReplayLLM:
    alias = "replay-of-p2dev_skills_smoke"

    def __init__(self, calls):
        self.calls = list(calls)

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, **kw):
        c = self.calls.pop(0)
        return ChatResult(c["text"], c.get("reasoning", ""), Usage(calls=1),
                          {"choices": [{"finish_reason": c["finish_reason"]}]})


def main() -> None:
    name = variant.name if variant else "current_src"
    out = OUT / "replay_smoke" / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    recorded = [json.loads(x) for x in (SMOKE / "llm_calls.jsonl").read_text().splitlines() if x.strip()]
    paid = json.loads((SMOKE / "summary.json").read_text())
    ad = ABSkillEnv()
    store = TraceStore()
    for p in sorted((PILOT / "trajectories").glob("*.json")):
        if is_dev(task_name_from_file(p)):
            store.add(from_v1_trajectory(p))
    log = LLMCallLog(out / "llm_calls_replayed.jsonl")
    lib = SkillLibrary.open(out / "library", log)
    val = Validator(ad, run_id="p2review_replay", audit=AuditLog(out / "audit.jsonl"), audit_reference=True)
    kit = SkillsKit(lib, ad, ReplayLLM(recorded), log, val, traces=store, learner_run="p2dev_skills_smoke",
                    budget=12000, retry_budget=24000)
    rows = []
    for u in paid["units"]:
        s = kit.synthesize(u["unit"])
        row = {"unit": u["unit"], "synth_ok": s.get("ok"), "name": s.get("name"),
               "ungrounded": s.get("ungrounded_args")}
        if s.get("ok"):
            a = kit.admit(s["name"])
            rec = lib.current(s["name"])
            row.update(status=rec.status, route=rec.route_default, reasons=a.get("reasons"), l2=a.get("l2"),
                       signature_before_admit="empty (synthesis never sets it; the static gate does, inside admit)",
                       l2_unbound=(rec.meta.get("l2_unbound") or [])[:3])
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("name", "status", "route", "reasons", "l2_unbound")},
                         default=str)[:600])
    res = {"code": str(Path(swm2.skills.__file__).parent), "rows": rows,
           "paid_summary_final": paid["final_status_by_skill"],
           "team_revalidation_final": json.loads((SMOKE / "summary_revalidated.json").read_text())[
               "final_status_by_skill"]}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
