"""One-time migration of a skill library whose admitted records do not verify (audit round 2, SK-01).

    PYTHONPATH=src python -m swm2.skills.migrate --repo <root>/knowledge --data <root>/skills \
        --adapter <module>:<factory> [--backend interp] [--allow-fake] [--ledger <cost ledger>] [--dry-run]

Which records: every admitted record for which ``SkillLibrary.status_errors`` is not empty -- a LEGACY record (no
lifecycle history / no integrity anchor / evidence that names no recorded run), a library MOVED from another machine
or account (anchored under another key), or an entry EDITED by hand. Nothing is grandfathered:

1. if the repository's history holds a state of the record that this library itself wrote and that still verifies
   (``SkillLibrary.heal``), that state is restored (the edit is reverted);
2. otherwise the record is reset to a candidate and must pass the WHOLE ladder again under the given environment
   adapter (``admission.migrate_unverified``): static gate, L1, contract rung, its L2 cases on >= 2 other instances.
   A record that does not pass stays a candidate; a record whose provenance does not verify is left untouched and
   stays not admitted.

``--adapter`` names a callable ``module:attr`` that returns the SkillEnv adapter of the environment the skills were
learned on (it is called without arguments). ``--traces`` (default ``<data>/traces.jsonl``) gives the captured
traces the static gate classifies literals against. The report is printed as JSON; exit code 0 when every admitted
record verifies afterwards, 1 otherwise.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter", required=True, help="module:factory returning the environment's skill adapter")
    ap.add_argument("--backend", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--traces", default="")
    ap.add_argument("--run-id", default="swm3_migrate")
    ap.add_argument("--allow-fake", action="store_true", help="mechanics libraries only (fake-model provenance)")
    ap.add_argument("--dry-run", action="store_true", help="report what does not verify; change nothing")
    args = ap.parse_args(argv)

    from swm2.knowledge import Repository

    from .admission import AuditLog, Validator, migrate_unverified
    from .capture import Trace
    from .library import SkillLibrary
    from .llmlog import LLMCallLog
    from .record import ADMITTED
    data = Path(args.data)
    mod, _, attr = args.adapter.partition(":")
    adapter = getattr(importlib.import_module(mod), attr)()
    lib = SkillLibrary(Repository.open(args.repo), LLMCallLog(data / "llm_calls.jsonl"), ledger=args.ledger or None,
                       allow_fake=bool(args.allow_fake), author="learner/migrate")
    val = Validator(adapter, run_id=args.run_id, audit=AuditLog(data / "audit.jsonl"), backend=args.backend or None)
    traces = []
    tp = Path(args.traces) if args.traces else data / "traces.jsonl"
    if tp.exists():
        for line in tp.read_text().splitlines():
            if line.strip():
                try:
                    traces.append(Trace.from_dict(json.loads(line)))
                except Exception:  # noqa: BLE001 -- an unreadable trace line is skipped
                    continue
    report: dict = {"healed": []}
    if not args.dry_run:
        for rec in lib.records():
            if rec.status != "retired" and lib.anchor_errors(rec) and lib.heal(rec.record_id) is not None:
                report["healed"].append(rec.record_id)
    report.update(migrate_unverified(lib, val, traces=traces, dry_run=bool(args.dry_run)))
    left = {r.record_id: lib.status_errors(r)[:2] for r in lib.records(ADMITTED) if lib.status_errors(r)}
    report["unverified_after"] = left
    print(json.dumps(report, indent=1, default=str))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
