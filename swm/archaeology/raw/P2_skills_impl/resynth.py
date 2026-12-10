"""Re-synthesis of skills from the AB pilot's successful DEVELOPMENT trajectories with swm2.skills
(P2_skills_diagnosis §4.7 item A, pre-registration sketch §4.8; the paid smoke is the same script with a small cap
and 1-3 units).

    # paid smoke (done once, 2026-12-09 23:22 UTC, $0.027395; see p2dev_skills_smoke/summary.json):
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_skills_impl/resynth.py --run-id p2dev_skills_smoke --cap 0.15 --units 3
    # free re-run of the ladder on the smoke's records with the current validator code (no LLM call):
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_skills_impl/resynth.py --run-id p2dev_skills_smoke --cap 0.15 --revalidate
    # item A (pre-registered in PREREG_item_A.md; NOT run -- the lead decides):
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_skills_impl/resynth.py --run-id p2dev_skills_resynth_s0 --cap 1.00 --units 25 --repair \
        --retry-budget 32000

What it does, with no grader and no simulator-state access in any decision:
1. loads the pilot trajectories (results/ab_pilot_swm_s0/trajectories) after checking, from the FILE NAME, that
   each task is a development task (ab.is_dev; reserved AB_HO_ID / AB_HO_APPS names are never opened);
2. discovers effect units (LLM-free) in the 7 successful learn trajectories (episodes 2, 3, 5, 6, 9, 11, 12) and
   ranks them; families (same unit key in other traces, any of the 36 dev trajectories) supply L2 instances;
3. synthesises one skill per selected unit (one LLM call each; truncation -> one retry with a larger budget ->
   logged failure), through swm.llm.LLMClient with the given run_id and run_cap_usd, plus a pre-call guard that
   refuses a call whose worst-case cost would cross the cap;
4. runs the ladder: static gate -> L1 (source instance, request equivalence + read-back probes) -> L2 (other dev
   instances of the same unit key, arguments bound LLM-free); optionally repair (2 rounds x 2 draws) for failures;
5. writes the library (knowledge repo), the LLM call log, the audit log (harness diffs, analyst only) and a
   summary JSON into archaeology/raw/P2_skills_impl/<run_id>/.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm.llm import BudgetExceeded, LLMClient, ledger_spend, price_for  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv, is_dev  # noqa: E402
from swm2.skills.capture import TraceStore, from_v1_trajectory  # noqa: E402
from swm2.skills.discovery import discover, families, rank_units  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402

PILOT = TRACK / "results" / "ab_pilot_swm_s0"
SUCCESSFUL_LEARN = (2, 3, 5, 6, 9, 11, 12)


class GuardedLLM:
    """LLMClient wrapper: refuses a call whose worst-case cost (prompt estimate + max_tokens at the current price)
    would take the run past its cap (LLMClient checks the cap only before a call, so one call could overshoot)."""

    def __init__(self, client: LLMClient, cap: float):
        self.client = client
        self.llm = client     # pass-through convention (llmlog.base_llm): origin "live", llm_run_id
        self.cap = cap
        self.alias = client.alias

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, **kw):
        p = price_for(self.client.provider, self.client.model)
        prompt_tok = sum(len(str(m.get("content", ""))) for m in messages) / 3.0
        worst = (prompt_tok * p.in_miss + max_tokens * p.out) / 1e6
        spent = ledger_spend(run_id=self.client.run_id)
        if spent + worst > self.cap:
            raise BudgetExceeded(f"guard: spent ${spent:.4f} + worst case ${worst:.4f} > cap ${self.cap:.2f}")
        return self.client.chat(messages, purpose=purpose, max_tokens=max_tokens, meta=meta, **kw)


def task_name_from_file(p: Path) -> str:
    m = re.match(r"(?:learn|test)_\d+_([a-z]+)_(.+)$", p.stem)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def load_traces() -> tuple[TraceStore, list]:
    store = TraceStore()
    learn_ok = []
    for p in sorted((PILOT / "trajectories").glob("*.json")):
        name = task_name_from_file(p)
        if not is_dev(name):                     # checked before the file is opened
            print(f"skip non-dev {p.name}")
            continue
        t = from_v1_trajectory(p)
        assert t.instance_ref == name, (t.instance_ref, name)
        store.add(t)
        m = re.match(r"learn_(\d+)_", p.stem)
        if m and int(m.group(1)) in SUCCESSFUL_LEARN and t.success:
            learn_ok.append(t)
    return store, learn_ok


def revalidate(out: Path, ad, store: TraceStore, run_id: str) -> None:
    """Free (no LLM call): the run's synthesised records go through the ladder again with the current validator
    code, in a FRESH library (library_revalidated/). Each record is reset to the candidate it was when synthesis
    stored it (same code, same LLM provenance -- re-verified on propose; only its L1 replay case is kept), so a
    revalidation never builds on an earlier revalidation. Writes summary_revalidated.json / audit_revalidated.jsonl.

    DISABLED (lead architect decision (b) after the independent review, P2_review_skills.md §3 "Reval" column):
    this path kept the old record's signature / effects / literals and re-admitted it outside the fresh pipeline, and
    it rewrote a library produced by a paid run. Admission happens only through the fresh pipeline
    (SkillsKit.synthesize -> propose -> admit); a paid run's library is never mutated afterwards. The body below is
    kept for the record of what the smoke's library_revalidated/ was made with."""
    raise RuntimeError("resynth.revalidate is disabled: admission only through the fresh pipeline "
                       "(decision (b), P2_review_skills.md); see CHANGES.md")
    import dataclasses
    import shutil

    from swm2.skills.admission import reference_writes
    from swm2.skills.generalize import ground_args
    log = LLMCallLog(out / "llm_calls.jsonl")
    src = SkillLibrary.open(out / "library", log)
    dst_dir = out / "library_revalidated"
    shutil.rmtree(dst_dir, ignore_errors=True)
    lib = SkillLibrary.open(dst_dir, log)
    (out / "audit_revalidated.jsonl").unlink(missing_ok=True)
    audit = AuditLog(out / "audit_revalidated.jsonl")
    val = Validator(ad, run_id=run_id + ":revalidate", audit=audit, audit_reference=True)
    kit = SkillsKit(lib, ad, None, log, val, traces=store, learner_run=run_id)
    keep_meta = ("unit", "origin", "instance")
    rows = []
    for old in sorted(src.records(), key=lambda r: r.record_id):
        rec = dataclasses.replace(
            old, status="candidate", status_before_suspect="", route_default="skip", evidence=[], holds=[],
            gate={}, repairs=0, uses_ok=0, uses_failed=0,
            regression_cases=[c for c in old.regression_cases if c.level == "L1"],
            meta={k: v for k, v in old.meta.items() if k in keep_meta})
        unit = kit.unit(rec.meta["unit"])
        tr = store.get(unit.trace_id)
        bad_all = []
        for c in rec.regression_cases:
            c.arg_provenance, bad = ground_args(c.args, tr, skill_doc=rec.doc)
            c.expected_requests = reference_writes(tr, ad, [unit.write_step])   # current reference code
            bad_all += bad
        rec.meta["case_holds"] = [f"replay args not found in the source trace: {bad_all}"] if bad_all else []
        rec.meta["replay_args_ungrounded"] = bad_all
        lib.propose(rec)                          # provenance (logged LLM output) verified again here
        kit.unit_of[rec.name] = unit.unit_id
        ladder = kit.admit(rec.name, rec.version)
        after = lib.get(rec.name, rec.version)
        rows.append({"record_id": rec.record_id, "status": after.status, "ladder": ladder,
                     "l2_skipped_or_unbound": (after.meta.get("l2_unbound") or [])[:5]})
    final = {r.name: lib.current(r.name).status for r in lib.records()}
    summ = {"run_id": run_id, "mode": "revalidate (no LLM call; fresh library_revalidated/)", "rows": rows,
            "final_status_by_skill": final,
            "admitted_L1": sum(1 for s in final.values() if s == "admitted_L1"),
            "admitted_L2_or_higher": sum(1 for s in final.values() if s in ("admitted_L2", "trusted")),
            "spend_usd_ledger": round(ledger_spend(run_id=run_id), 6),
            "audit_agreement_analyst_only": audit.agreement()}
    (out / "summary_revalidated.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str)[:8000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--units", type=int, default=3)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--budget", type=int, default=12000, help="max_tokens of a synthesis/repair call")
    ap.add_argument("--retry-budget", type=int, default=24000, help="max_tokens of the one retry after truncation")
    ap.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                    help="DeepSeek thinking mode (LLMClient thinking=); default leaves the provider default")
    ap.add_argument("--effort", default=None, help="reasoning effort passed to LLMClient (provider-dependent)")
    ap.add_argument("--revalidate", action="store_true",
                    help="no LLM call: re-run the ladder (current validator code) on the run's stored candidates")
    args = ap.parse_args()
    assert args.run_id.startswith("p2dev_"), "run ids of this track start with p2dev_"
    out = Path(__file__).resolve().parent / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ad = ABSkillEnv()
    store, learn_ok = load_traces()
    if args.revalidate:
        revalidate(out, ad, store, args.run_id)
        return
    assert sorted(int(re.match(r".*/learn_(\d+)_", t.trace_id).group(1)) for t in learn_ok) == list(SUCCESSFUL_LEARN)
    units = rank_units(discover(learn_ok, ad))
    fam = {f.key: len(f.traces) for f in families(discover(store.all(), ad), min_traces=1)}
    picked, keys = [], set()
    for u in units:                              # one unit per key, in rank order
        if u.key in keys:
            continue
        keys.add(u.key)
        picked.append(u)
        if len(picked) >= args.units:
            break
    client = LLMClient(args.model, run_id=args.run_id, run_cap_usd=args.cap,
                       thinking={"default": None, "on": True, "off": False}[args.thinking], effort=args.effort)
    llm = GuardedLLM(client, args.cap)
    log = LLMCallLog(out / "llm_calls.jsonl")
    lib = SkillLibrary.open(out / "library", log)
    audit = AuditLog(out / "audit.jsonl")
    val = Validator(ad, run_id=args.run_id, audit=audit, audit_reference=True)
    kit = SkillsKit(lib, ad, llm, log, val, traces=store, learner_run=args.run_id, budget=args.budget,
                    retry_budget=args.retry_budget)
    rows = []
    stop = ""
    for u in picked:
        row = {"unit": u.unit_id, "key": u.key, "traces_with_key": fam.get(u.key, 1), "readback": u.has_readback}
        try:
            s = kit.synthesize(u.unit_id)
        except BudgetExceeded as e:
            stop = str(e)
            row["synthesis"] = {"ok": False, "error": stop}
            rows.append(row)
            break
        row["synthesis"] = {k: s.get(k) for k in ("ok", "name", "record_id", "error", "calls", "cost",
                                                  "replay_args", "ungrounded_args")}
        if s.get("ok"):
            a = kit.admit(s["name"])
            row["ladder"] = a
            if args.repair and lib.current(s["name"]).status == "candidate":
                try:
                    row["repair"] = kit.repair(s["name"])
                except BudgetExceeded as e:
                    stop = str(e)
                    row["repair"] = {"ok": False, "error": stop}
        rows.append(row)
        if stop:
            break
    calls = log.all()
    statuses = collections.Counter(r.status for r in lib.records())
    final = {r.name: lib.current(r.name).status for r in lib.records()}
    summary = {
        "run_id": args.run_id, "model": args.model, "cap_usd": args.cap, "budget": args.budget,
        "retry_budget": args.retry_budget, "thinking": args.thinking, "effort": args.effort,
        "spend_usd_ledger": round(ledger_spend(run_id=args.run_id), 6),
        "n_units_selected": len(picked), "units": rows, "stopped": stop,
        "llm_calls": len(calls), "llm_status": dict(collections.Counter(c["status"] for c in calls)),
        "finish_reasons": dict(collections.Counter(c["finish_reason"] for c in calls)),
        "truncation_rate": round(sum(1 for c in calls if c["finish_reason"] == "length") / max(1, len(calls)), 3),
        "record_statuses": dict(statuses), "final_status_by_skill": final,
        "admitted_L1": sum(1 for s in final.values() if s == "admitted_L1"),
        "admitted_L2_or_higher": sum(1 for s in final.values() if s in ("admitted_L2", "trusted")),
        "audit_agreement_analyst_only": audit.agreement(), "wall_s": round(time.time() - t0, 1),
        "grader": "not used (no grader access in this script)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "units"}, indent=1, default=str))
    for r in rows:
        lad = r.get("ladder") or {}
        print(f"- {r['unit']} [{r['key'][:60]}] synth={r['synthesis'].get('ok')} name={r['synthesis'].get('name')} "
              f"status={lad.get('status')} reasons={str(lad.get('reasons'))[:300]}")


if __name__ == "__main__":
    main()
