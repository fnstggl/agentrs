"""Dependency graph, dependency depth and reuse (INTERFACE_CONTRACTS_v2 6.5); lineage persistence (6.6).

* ``merge(a absorbs b)`` creates the dependency edge a -> b. The edge is **functional** if the unbond probe with
  footprint ``art == root(a) and part in subtree(b)`` is functional (the live composite that now carries a).
  ``depth(a) = 1 + max depth over a's functional dependencies`` (0 if it has none). Computed at evaluation
  checkpoints (``evaluate_dependencies``), never online.
* **Reuse**: a ``use`` by an agent that is not among a's builders at that time, or an incorporation (a's id absorbed
  by a merge whose ATTACHing agents include one outside builders(a)). Builders of a composite include the builders
  of every artifact it absorbed (status F.json reading). Pre-existing artifacts (no builders) count every use.
* Lineage records go to ``runs/<id>/artifacts.jsonl``; tracker states are checkpointed as content-addressed blobs
  ``runs/<id>/artifacts/<sha>.trk`` indexed by ``artifacts/index.jsonl`` so a resume is exact (E12).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .tracker import Tracker, TrackerState, footprint, root_of


# ====================================================================== dependency graph and depth
def dependency_edges(records) -> list[dict]:
    """[{a, b, tick, agents}] for every merge record (a absorbed b), in record order."""
    out = []
    for r in records:
        if r["kind"] == "merge":
            for b in r["absorbed"]:
                out.append({"a": int(r["id"]), "b": int(b), "tick": int(r["tick"]),
                            "agents": {int(k): int(v) for k, v in r.get("agents", {}).items()}})
    return out


def depth(edges, functional) -> dict[int, int]:
    """depth per id from edges a -> b and ``functional[(a, b)] -> bool`` (missing = not functional)."""
    deps: dict[int, list] = {}
    ids = set()
    for e in edges:
        a, b = (e["a"], e["b"]) if isinstance(e, dict) else e
        ids.update((a, b))
        if functional.get((a, b), False):
            deps.setdefault(a, []).append(b)
    memo: dict[int, int] = {}

    def d(x, stack=()):
        if x in memo:
            return memo[x]
        if x in stack:                                  # impossible (ids are absorbed once); guard anyway
            raise ValueError(f"dependency cycle through {x}")
        v = 0 if x not in deps else 1 + max(d(y, stack + (x,)) for y in deps[x])
        memo[x] = v
        return v
    return {x: d(x) for x in sorted(ids)}


def evaluate_dependencies(backend, state0, ts: TrackerState, actions, horizon: int, mode: str = "unbond",
                          controls: bool = False) -> dict:
    """Probe every dependency edge of the artifacts alive in ``ts`` at ``state0`` and return
    {"edges": [...], "functional": {(a, b): bool}, "depth": {id: depth}, "reports": {"a->b": compact report}}."""
    from . import probe as pr
    edges = []
    for aid, e in sorted(ts.info.items()):
        for b in e.absorbed:
            edges.append({"a": int(aid), "b": int(b)})
    functional, reports = {}, {}
    for e in edges:
        root = root_of(ts, e["a"])
        if root not in ts.info or not ts.info[root].alive():
            continue
        F = footprint(ts, root, part=e["b"])
        if not F.any():
            continue
        if controls:
            rep = pr.probe_with_controls(backend, state0, F, actions, horizon, mode)
            ok = rep["verdict"] == "functional"
        else:
            rep = pr.run_branches(backend, state0, F, mode, horizon, actions)
            ok = rep["functional"]
        functional[(e["a"], e["b"])] = bool(ok)
        reports[f"{e['a']}->{e['b']}"] = {"root": int(root), "footprint_cells": int(F.sum()), **pr.compact(rep)}
    return {"edges": edges, "functional": functional, "depth": depth(edges, functional), "reports": reports}


# ====================================================================== reuse
def reuse_events(records) -> list[dict]:
    """Chronological reuse events from tracker records (init records included or not)."""
    builders: dict[int, set] = {}
    absorbed_into: dict[int, int] = {}
    out = []

    def eff(a):                                          # effective builders of a (own + absorbed, transitively)
        seen, stack, res = set(), [a], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            res |= builders.get(x, set())
            stack.extend(q for q, into in absorbed_into.items() if into == x)
        return res
    for r in records:
        kind, aid = r["kind"], int(r["id"])
        if kind == "merge":
            for q in r["absorbed"]:
                q = int(q)
                outsiders = sorted(int(a) for a in r.get("agents", {}) if int(a) not in eff(q))
                for a in outsiders:
                    out.append({"tick": int(r["tick"]), "kind": "incorporation", "id": q, "into": aid, "agent": a})
                absorbed_into[q] = aid
        elif kind == "modify":
            builders.setdefault(aid, set()).update(int(a) for a in r["agents"])
        elif kind == "use":
            b = eff(aid)
            for a, n in r["agents"].items():
                if int(a) not in b:
                    out.append({"tick": int(r["tick"]), "kind": "use", "id": aid, "agent": int(a), "n": int(n),
                                "builderless": not b})
    return out


def reuse_summary(records) -> dict:
    ev = reuse_events(records)
    per = {}
    for e in ev:
        per.setdefault(e["id"], {"use": 0, "incorporation": 0, "agents": set()})
        per[e["id"]][e["kind"]] += e.get("n", 1)
        per[e["id"]]["agents"].add(e["agent"])
    return {"events": len(ev), "artifacts_reused": len(per),
            "per_artifact": {int(k): {"use": v["use"], "incorporation": v["incorporation"],
                                      "agents": sorted(v["agents"])} for k, v in sorted(per.items())}}


# ====================================================================== persistence (runs/<id>/artifacts*)
class LineageLog:
    """Append-only JSONL of tracker records and content-addressed tracker checkpoints beside a kernel run."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.records_path = self.dir / "artifacts.jsonl"
        self.blob_dir = self.dir / "artifacts"

    def append(self, records) -> None:
        if not records:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.records_path, "a") as f:
            for r in records:
                f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read(self) -> list[dict]:
        if not self.records_path.exists():
            return []
        out = []
        for line in self.records_path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:             # torn last line after a crash
                break
        return out

    def truncate_after(self, tick: int) -> None:
        """Drop records after ``tick`` (used when a run resumes from an earlier checkpoint)."""
        keep = [r for r in self.read() if int(r["tick"]) <= int(tick)]
        tmp = self.records_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in keep))
        os.replace(tmp, self.records_path)

    def checkpoint(self, ts: TrackerState, state_sha: str | None = None) -> str:
        data = ts.to_bytes()
        sha = hashlib.sha256(data).hexdigest()
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        p = self.blob_dir / f"{sha}.trk"
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        with open(self.blob_dir / "index.jsonl", "a") as f:
            f.write(json.dumps({"tick": int(ts.tick), "tracker_sha": sha, "state_sha": state_sha},
                               sort_keys=True) + "\n")
        return sha

    def load(self, sha: str) -> TrackerState:
        data = (self.blob_dir / f"{sha}.trk").read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"tracker blob {sha[:12]} is corrupt")
        return TrackerState.from_bytes(data)

    def index(self) -> list[dict]:
        p = self.blob_dir / "index.jsonl"
        if not p.exists():
            return []
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def track_store(store, from_sha: str | None = None, to_tick: int | None = None, backend: str = "ref",
                ts: TrackerState | None = None, log: LineageLog | None = None) -> tuple[TrackerState, list[dict]]:
    """Track a kernel run post hoc by re-executing its recorded actions (contract 6.6 "via store.replay"):
    from checkpoint ``from_sha`` (default: the lineage's first) to ``to_tick`` (default: the head). With ``ts``
    (a tracker state saved at ``from_sha``'s tick) tracking continues exactly; otherwise it initialises there."""
    from .backends import store_backend
    be = store_backend(store, backend)
    if from_sha is None:
        from_sha = store.lineage_checkpoints()[0]["state_sha"]
    state = store.load(from_sha)
    t = int(state["tick"])
    to_tick = store.head_tick if to_tick is None else int(to_tick)
    tr = Tracker(be.spec)
    if ts is None:
        ts = tr.init(state)
        records = list(ts.init_records)
    else:
        if int(ts.tick) != t:
            raise ValueError(f"tracker state is at tick {ts.tick}, checkpoint at {t}")
        records = []
    acts = store.actions(t, to_tick)
    for k in range(acts.shape[0]):
        state, ev = be.step(state, acts[k])
        ts, r = tr.step(ts, state, ev)
        records.extend(r)
    if log is not None:
        log.append(records)
    return ts, records


def functional_artifacts(backend, state0, ts: TrackerState, actions, horizon: int, mode: str = "unbond",
                         min_size: int = 1) -> dict:
    """Probe every live artifact (size >= min_size) at ``state0``: {id: compact report} plus the count of
    functional ones (the L5 metric numerator, 6.5/8). Controls are run once (null + loose-matter placebo)."""
    from . import probe as pr
    out, n_func = {}, 0
    for aid in ts.live_ids():
        F = ts.art == aid
        if int(F.sum()) < min_size:
            continue
        rep = pr.run_branches(backend, state0, F, mode, horizon, actions)
        out[aid] = pr.compact(rep)
        n_func += bool(rep["functional"])
    ctl = pr.probe_with_controls(backend, state0, np.zeros((backend.spec.H, backend.spec.W), bool), actions, horizon, mode)
    return {"artifacts": out, "n_functional": n_func, "n_probed": len(out),
            "controls": {"null_ok": ctl["controls"]["null"]["ok"], "placebo_ok": ctl["controls"]["placebo"]["ok"]}}
