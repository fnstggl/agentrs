"""$0 recomputation of a resynth run's admission levels with the CURRENT checker (PREREG_item_A.md, "Admission
recomputation"; lead decision B after the review-4 re-check).

The run's own library is never touched. The run's LLM call log is COPIED into a fresh output directory, and the run
is replayed through the same fresh pipeline as resynth.py (``SkillsKit.synthesize`` -> ``propose`` -> ``admit``,
then ``repair`` for candidates), in PRODUCTION mode (no ``allow_fake``), with one difference: ``call_logged`` (in
``synthesis`` and ``repair``) is replaced by a REPLAY that returns the logged attempt chain whose purpose, learner
run and message digest (``llmlog.messages_sha``) equal the new request, instead of calling the model. No model is
called (the client object only names the run id; its ``chat`` raises). Every record therefore carries the
ORIGINAL call ids and is verified by the library exactly as in the run: the call is in the hash-chained log, the
code is that call's output, and the call matches one cost-ledger row by nonce, run id and top-level
``response_sha256``. A request with no logged chain of the exact digest is matched, second, modulo the 16-hex-digit
ids the AB environment generates afresh on each run (``masked_sha``; listed in ``replayed_modulo_generated_ids``);
one with neither (for example a repair prompt that now differs because the checker's failure reasons differ) is
reported as "not replayable" and gets no record.

    cd /home/user/agentrs/swm && SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl PYTHONPATH=src \\
        /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills_int/recompute_admission.py \\
        --run-dir archaeology/raw/P2_skills_impl/p2dev_skills_resynth_s0 --run-id p2dev_skills_resynth_s0 \\
        --units 25 --repair --retry-budget 32000 --out archaeology/raw/P2_skills_int/p2dev_skills_resynth_s0_recomputed
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sys
import time
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(TRACK / "archaeology" / "raw" / "P2_skills_impl"))

from swm.llm import LLMClient  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
import importlib  # noqa: E402

repair_mod = importlib.import_module("swm2.skills.repair")            # (the package exports functions of these names)
synthesis_mod = importlib.import_module("swm2.skills.synthesis")
from swm2.skills.ab import ABSkillEnv  # noqa: E402
from swm2.skills.contract import describe, loose_fields  # noqa: E402
from swm2.skills.discovery import discover, families, rank_units  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
from swm2.skills.llmlog import messages_sha  # noqa: E402
from swm2.skills.record import route_for  # noqa: E402
from resynth import SUCCESSFUL_LEARN, load_traces  # noqa: E402


class NoCall:
    """Names the run's ``LLMClient`` (origin "live", ``llm_run_id``) for provenance; any model call is an error."""

    def __init__(self, client: LLMClient):
        self.llm = client
        self.alias = client.alias

    def chat(self, *a, **k):
        raise RuntimeError("recompute_admission: no model call is allowed ($0 replay only)")


_GEN_ID = re.compile(r"\b[0-9a-f]{16}\b")


def masked_sha(messages: list[dict]) -> str:
    """Digest of the messages with every 16-hex-digit token masked: the ids the AB environment generates afresh on
    each run (e.g. a sent Gmail message's id, quoted in a repair prompt's failure evidence). Used ONLY when no logged
    call has the exact digest; such replays are listed separately (``replayed_modulo_generated_ids``)."""
    return messages_sha([{**m, "content": _GEN_ID.sub("<id>", str(m.get("content")))} for m in messages])


class Replay:
    def __init__(self, log: LLMCallLog):
        self.chains: dict[tuple, list[list[dict]]] = collections.defaultdict(list)
        self.masked: dict[tuple, list[list[dict]]] = collections.defaultdict(list)
        recs = log.all()
        by_id = {r["call_id"]: r for r in recs}
        for r in recs:
            if r.get("attempt") == 1 or not r.get("retry_of"):
                chain = [r]
                nxt = [x for x in recs if x.get("retry_of") == r["call_id"]]
                while nxt:
                    chain.append(nxt[0])
                    nxt = [x for x in recs if x.get("retry_of") == nxt[0]["call_id"]]
                self.chains[(r["purpose"], r.get("learner_run", ""), r.get("msgs_sha", ""))].append(chain)
                self.masked[(r["purpose"], r.get("learner_run", ""), masked_sha(r.get("messages") or []))].append(chain)
        self.by_id = by_id
        self.used: list[str] = []
        self.missed: list[dict] = []
        self.modulo_ids: list[dict] = []

    def _take(self, chain: list[dict]) -> None:
        for table in (self.chains, self.masked):
            for v in table.values():
                if chain in v:
                    v.remove(chain)

    def call_logged(self, llm, log, messages, *, purpose, learner_run, budget=0, retry_budget=0, meta=None,
                    parse=synthesis_mod._parse):
        k = (purpose, learner_run, messages_sha(messages))
        if self.chains.get(k):
            chain = self.chains[k][0]
        else:
            km = (purpose, learner_run, masked_sha(messages))
            if not self.masked.get(km):
                self.missed.append({"purpose": purpose, "meta": dict(meta or {}), "msgs_sha": k[2]})
                return "failed", None, [], 0.0, "not replayable: no logged call with this purpose and these messages"
            chain = self.masked[km][0]
            self.modulo_ids.append({"purpose": purpose, "meta": dict(meta or {}), "msgs_sha": k[2],
                                    "logged_msgs_sha": chain[0].get("msgs_sha"),
                                    "call_ids": [r["call_id"] for r in chain]})
        self._take(chain)
        ids = [r["call_id"] for r in chain]
        self.used.extend(ids)
        last = chain[-1]
        if last.get("status") == "ok":
            parsed = parse(last.get("text") or "")
            if parsed is not None:
                return "ok", parsed, ids, 0.0, ""
        return "failed", None, ids, 0.0, str(last.get("error") or "truncated or unparsable (as logged)")


def evidence(lib, rec) -> dict:
    c = rec.meta.get("contract") or {}
    return {"record_id": rec.record_id, "status": rec.status, "route": route_for(rec), "post_kind": rec.post_kind,
            "effects": [(e.key, e.post_kind) for e in rec.writes()],
            "l2_instances_passed": sorted(rec.l2_instances_passed()),
            "contract": describe(c), "loose": loose_fields(c), "pinned": rec.meta.get("pinned_params"),
            "readback_downgraded": rec.meta.get("readback_downgraded"), "holds": rec.holds,
            "origin": rec.provenance.origin, "llm_call_ids": rec.provenance.llm_call_ids,
            "evidence": rec.evidence_summary()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", type=int, default=25)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--retry-budget", type=int, default=32000)
    args = ap.parse_args()
    t0 = time.time()
    run_dir, out = Path(args.run_dir), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: a recomputation always starts in a fresh directory")
    out.mkdir(parents=True)
    shutil.copy(run_dir / "llm_calls.jsonl", out / "llm_calls.jsonl")          # a COPY; the run's log is not written
    log = LLMCallLog(out / "llm_calls.jsonl")
    replay = Replay(log)
    synthesis_mod.call_logged = replay.call_logged
    repair_mod.call_logged = replay.call_logged
    ad = ABSkillEnv()
    store, learn_ok = load_traces()
    assert sorted(int(re.match(r".*/learn_(\d+)_", t.trace_id).group(1)) for t in learn_ok) == list(SUCCESSFUL_LEARN)
    units = rank_units(discover(learn_ok, ad))
    fam = {f.key: len(f.traces) for f in families(discover(store.all(), ad), min_traces=1)}
    picked, keys = [], set()
    for u in units:
        if u.key in keys:
            continue
        keys.add(u.key)
        picked.append(u)
        if len(picked) >= args.units:
            break
    llm = NoCall(LLMClient(args.model, run_id=args.run_id, run_cap_usd=0.0))
    lib = SkillLibrary.open(out / "library", log)                               # production mode
    audit = AuditLog(out / "audit.jsonl")
    val = Validator(ad, run_id=args.run_id + ":recompute", audit=audit, audit_reference=True)
    kit = SkillsKit(lib, ad, llm, log, val, traces=store, learner_run=args.run_id, budget=args.budget,
                    retry_budget=args.retry_budget)
    rows = []
    for u in picked:
        row = {"unit": u.unit_id, "key": u.key, "traces_with_key": fam.get(u.key, 1)}
        s = kit.synthesize(u.unit_id)
        row["synthesis"] = {k: s.get(k) for k in ("ok", "name", "record_id", "error")}
        if s.get("ok"):
            row["ladder"] = {k: v for k, v in kit.admit(s["name"]).items() if k in ("status", "reasons", "holds")}
            if args.repair and lib.current(s["name"]).status == "candidate":
                r = kit.repair(s["name"])
                row["repair"] = {k: r.get(k) for k in ("ok", "status", "error", "versions")} if isinstance(r, dict) else r
        rows.append(row)
    final = {r.name: lib.current(r.name) for r in lib.records()}
    summary = {
        "run_id": args.run_id, "mode": "production", "replayed_calls": len(replay.used),
        "replayed_modulo_generated_ids": replay.modulo_ids, "not_replayable": replay.missed, "units": rows,
        "final_status_by_skill": {n: r.status for n, r in final.items()},
        "admitted": {n: evidence(lib, r) for n, r in final.items() if r.status in ("admitted_L1", "admitted_L2",
                                                                                   "trusted")},
        "admitted_L1": sum(1 for r in final.values() if r.status == "admitted_L1"),
        "admitted_L2_or_higher": sum(1 for r in final.values() if r.status in ("admitted_L2", "trusted")),
        "routes": dict(collections.Counter(route_for(r) for r in final.values())),
        "audit_agreement_analyst_only": audit.agreement(), "wall_s": round(time.time() - t0, 1),
        "llm_calls_made": 0, "grader": "not used",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("units", "admitted")}, indent=1, default=str))
    for n, e in summary["admitted"].items():
        print(f"- {n}: {e['status']} route={e['route']} L2={e['l2_instances_passed']} contract={e['contract']} "
              f"loose={e['loose']}")


if __name__ == "__main__":
    main()
