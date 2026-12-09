"""CRIT-D3: population-level D3 confirmation of continual acquisitions (docs/CONTINUAL_PROTOCOL.md 3.3). EVALUATOR SIDE.

    out = confirm(root, "c6-cl-demo-1", condition="continual", learner="ppo", which="phase_final")

For every (stream, condition, phase) whose capability has a D3 verifier (Family A), the condition's learner seeds'
checkpoints at one training step (the phase-final checkpoint, or the first checkpoint at which at least half of the
seeds met CRIT-B, when kept) are scored with discovery.scoring.score_checkpoints(levels=("D3",)) on WS-DX's held-out
blocks from START (gen.disc dev/v1 val and test-novel; no other workstream uses them), with every training seed of the
stream excluded. Results go to <root>/<stream>/d3/ (0700) and are attached by continual.analysis. Family C (and any
capability without a D3 verifier): UNAVAILABLE, with the reason.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .capability import atomic_write, private_dir
from .spec import StreamSpec, capability

START = 9000
SCHEMA = "crucible6/continual/d3-confirmation/v1"


def _units(root: Path, experiment_id: str, condition: str):
    for sp in sorted((root / "spec").glob("*.json")):
        d = json.loads(sp.read_text())
        if d["experiment_id"] != experiment_id:
            continue
        spec = StreamSpec.from_dict(d)
        states = {}
        for ud in sorted((root / spec.stream_id).glob(f"{condition}-s*")):
            f = ud / "state.json"
            if f.exists():
                st = json.loads(f.read_text())
                states[int(st["seed"])] = st
        yield spec, states


def _first_met(st: dict, k: int, cid: str):
    """The first checkpoint of phase k at which this seed met CRIT-B on E_acq for the phase's capability, if its
    checkpoint file was kept."""
    from ..telemetry import read_run_record
    recs = read_run_record(Path(st["phases"][str(k)]["dir"]) / "run_record.jsonl")
    cks = {r.get("checkpoint_id"): r for r in recs if r["record_type"] == "checkpoint"}
    for r in recs:
        if r["record_type"] == "evaluation" and ((r["metrics"]["capabilities"].get(cid) or {}).get("acq") or {}) \
                .get("met"):
            ck = cks.get(r.get("checkpoint_id"))
            if ck and ck.get("path") and Path(ck["path"]).exists():
                return ck
            return None
    return None


def confirm(root, experiment_id: str, condition: str = "continual", learner: str = "ppo", which: str = "phase_final",
            hp_overrides: dict | None = None, n_worlds: int = 32, log=print) -> list:
    from ..discovery import scoring
    from .runner import StreamWorlds, learner_factory
    root = Path(root)
    out = []
    for spec, states in _units(root, experiment_id, condition):
        if len(states) < 2:
            log(f"[d3] {spec.stream_id}/{condition}: {len(states)} seed(s); D3 needs >= 2 (skipped)")
            continue
        worlds = StreamWorlds(spec, root)
        train_seeds = set()
        for c in spec.order:
            p, _ = worlds.pool(c)
            train_seeds |= {int(s) for s in p.seeds} | {int(s) for s in p.seeds_used}
        cfg = worlds.pool(spec.order[0])[0].cfg
        make = learner_factory(learner, cfg, hp_overrides)

        def factory(_cfg, s):
            return make(s)
        for k, cid in enumerate(spec.order, 1):
            cap = capability(cid)
            row = {"schema": SCHEMA, "stream_id": spec.stream_id, "condition": condition, "phase": k,
                   "capability": cid, "which": which, "development": True}
            done = [s for s, st in states.items() if (st["phases"].get(str(k)) or {}).get("status") == "completed"]
            if not cap.d3_applicable:
                row.update(verdict="UNAVAILABLE", reason="no D3 verifier for this family (DISCOVERY_PROTOCOL O3)")
                out.append(row)
                continue
            cks = {}
            for s in sorted(done):
                st = states[s]
                if which == "phase_final":
                    fin = st["phases"][str(k)]["final_checkpoint"]
                    cks[s] = (fin, Path(fin["path"]))
                else:
                    ck = _first_met(st, k, cid)
                    if ck is not None:
                        cks[s] = ({"agent_environment_transitions": ck["agent_environment_transitions"],
                                   "sha256": ck["checkpoint_sha256"]}, Path(ck["path"]))
            if len(cks) < 2:
                row.update(verdict="UNAVAILABLE", reason=f"{len(cks)} seed checkpoint(s) at this step; D3 needs >= 2")
                out.append(row)
                continue
            blobs = {s: p.read_bytes() for s, (_, p) in cks.items()}
            n = max(int(c["agent_environment_transitions"]) for c, _ in cks.values())
            odir = private_dir(root / spec.stream_id / "d3" / f"{condition}-p{k}-{which}")
            t0 = time.time()
            res = scoring.score_checkpoints(
                learner_id=f"{spec.stream_id}/{condition}/{learner}", factory=factory, checkpoints=blobs,
                checkpoint={"id": f"p{k}-{which}", "transitions": n, "previous_transitions": 0},
                types=(cap.mtype,), held_out=scoring.HeldOut(start=START, n_worlds=n_worlds,
                                                             exclude_seeds=tuple(sorted(train_seeds))),
                out_dir=odir, levels=("D3",), log=lambda *a: None)
            d3 = res["results"][cap.mtype]["D3"]
            row.update(verdict=d3["verdict"], failed_checks=d3["failed_checks"], checks=d3["checks"],
                       candidate_rate=d3.get("candidate_rate"), random_rate=d3.get("random_rate"),
                       seeds=sorted(blobs), incremental_transitions=n, wall_s=time.time() - t0,
                       cost=res["cost"], evidence=str(odir))
            atomic_write(odir / "confirmation.json", json.dumps(row, indent=1, sort_keys=True, default=str).encode())
            log(f"[d3] {spec.stream_id}/{condition} p{k} {cid}: {row['verdict']} {row.get('failed_checks')}")
            out.append(row)
    return out


def load_confirmations(root, experiment_id: str) -> list:
    root = Path(root)
    rows = []
    for sp in sorted((root / "spec").glob("*.json")):
        d = json.loads(sp.read_text())
        if d["experiment_id"] != experiment_id:
            continue
        for f in sorted((root / d["stream_id"] / "d3").glob("*/confirmation.json")) if \
                (root / d["stream_id"] / "d3").exists() else []:
            rows.append(json.loads(f.read_text()))
    return rows
