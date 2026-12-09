"""VCEN V0+ and V1 as clr.core.Learner / clr.evalx learners (SYN-VCEN DESIGN §1, §6.2 item 7).

Factories (evalx: ``factory(public_spec, **kwargs)``; ``public_spec = {in_dim, out_dim, kind}``):

  clr.candidates.vcen:build_v0p          V0+  MAIN ARM, schema-free (refuses a ``layout`` kwarg)
  clr.candidates.vcen:build_v1           V1   MAIN ARM, schema-free (refuses a ``layout`` kwarg)
  clr.candidates.vcen:build_v0p_schema   V0+  SCHEMA-CONDITIONAL arm (needs ``layout`` = the family's public x_layout)
  clr.candidates.vcen:build_v1_schema    V1   SCHEMA-CONDITIONAL arm (needs ``layout``)

The learner never uses task ids, boundaries or ``end_task`` (they are ignored even if a Setting grants them), never
reads batch-mates at prediction, and persists everything it uses in ``state_dict`` (registry incl. random-feature
bytes, every version's statistics + W + ledger + cue model + snapshots, the stream filter, the pending window and the
BOCPD candidate rows as raw inputs, logs). ``query_mode`` ("independent" | "stream") is the declared deployment
property of DESIGN §1.3a; it is a factory kwarg chosen per family by EVAL-P5 (ADV-MATH O9 / ADV-FAIR O1(d): it is
evaluator-protocol knowledge, so mode-swap diagnostic arms should be run).
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np

from ...core import BaseLearner, nbytes_of
from .assign import SlotEngine
from .schema import Schema, parse_layout, schema_free
from .substrate import PRIOR_GRID, build_registry, view_features, view_slices, VRegistry
from .version import Version

RUNGS = ("V0+", "V1")


class VCENLearner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", rung: str = "V1",
                 layout=None, D_rf: int = 256, D_rf_tensor: int = 64, rf_scale: float = 1.0, a0: float = 1.0,
                 b0: float = 1e-2, accumulation: str = "float64", query_mode: str = "independent",
                 slots: str = "channel", hazard: float = 1.0 / 64.0, beta: float = 0.5, tau: float = 10.0,
                 m_p: int = 2, L_f: int = 2, R_new: int = 8, top_k: int = 3, eps_r: float = 0.2,
                 theta_u: float = 1.0, prior_growth: float = 2.0, prior_sweeps: int = 3, seal: bool = True,
                 blocked_keep: int = 16, routability: str = "corrected", seed: int = 0,
                 name: Optional[str] = None):
        super().__init__()
        if rung not in RUNGS:
            raise ValueError(f"rung must be one of {RUNGS} (V2-V6 are not built: R4 verdicts)")
        if accumulation not in ("float64", "exact"):
            raise ValueError(accumulation)
        if query_mode not in ("independent", "stream"):
            raise ValueError(query_mode)
        if routability not in ("corrected", "off"):
            raise ValueError(routability)
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.schema: Schema = parse_layout(layout, self.in_dim) if layout is not None else schema_free(self.in_dim)
        canonical = accumulation == "exact"
        self.cfg = dict(rung=rung, layout=self.schema.to_json(), D_rf=int(D_rf), D_rf_tensor=int(D_rf_tensor),
                        rf_scale=float(rf_scale), a0=float(a0), b0=float(b0), accumulation=accumulation,
                        canonical=canonical, query_mode=query_mode, slots=slots, hazard=float(hazard),
                        beta=float(beta), tau=float(tau), m_p=int(m_p), L_f=int(L_f), R_new=int(R_new),
                        top_k=int(top_k), eps_r=float(eps_r), theta_u=float(theta_u),
                        prior_growth=float(prior_growth), prior_sweeps=int(prior_sweeps), seal=bool(seal),
                        blocked_keep=int(blocked_keep), routability=routability, seed=int(seed), kind=kind,
                        in_dim=self.in_dim,
                        out_dim=self.out_dim)
        arm = "schema" if self.schema.declared else "schema-free"
        self.name = name or (f"vcen[{rung},{arm},{query_mode}{',canonical' if canonical else ''}"
                             f"{',routability-off' if routability == 'off' else ''}]")
        # ---- slots: one per output channel for regression with out_dim <= 8, else one slot (DESIGN §1.2)
        if kind == "classification" or slots == "joint" or self.out_dim > 8:
            self.slot_channels = [list(range(self.out_dim))]
        else:
            self.slot_channels = [[j] for j in range(self.out_dim)]
        if self.schema.slot_x and len(self.slot_channels) != len(self.schema.slot_x):
            raise ValueError("declared slot blocks need one slot per output channel")
        self.reg, self.views = build_registry(self.schema, len(self.slot_channels), D_rf, D_rf_tensor, rf_scale, seed)
        self.n_events = 0
        self._build_slots()

    # ------------------------------------------------------------------------------------------------- structure
    def _cue_block(self, j: int) -> Optional[tuple]:
        sc = self.schema
        if not sc.declared:
            return (0, self.in_dim)                       # DESIGN §1.2: schema-free cue = all of x
        if sc.slot_cue:
            return sc.slot_cue[j]
        if sc.cue is not None:
            return sc.cue
        return sc.e

    def _build_slots(self) -> None:
        c = self.cfg
        self.slots = []
        for j, ch in enumerate(self.slot_channels):
            sl = view_slices(self.reg, self.views[j])
            D = sl[-1].stop
            cb = self._cue_block(j)
            dc = 0 if cb is None else cb[1] - cb[0]
            view = self.views[j]
            if c["rung"] == "V0+":
                v = Version(0, D, len(ch), 0, sl, [0.1] * len(sl), c["a0"], c["b0"], c["accumulation"],
                            c["canonical"], 0, 0, name=f"s{j}v0")
                self.slots.append({"kind": "V0+", "version": v, "slices": sl, "cue": cb, "dc": dc})
            else:
                eng = SlotEngine(j, len(ch), D, dc, sl, c, featurize=(lambda X, _v=view: self._feats(_v, X)))
                self.slots.append({"kind": "V1", "engine": eng, "slices": sl, "cue": cb, "dc": dc})

    def _feats(self, view: list, X: np.ndarray) -> np.ndarray:
        return view_features(self.reg, view, np.asarray(X, np.float64))

    def _targets(self, y) -> np.ndarray:
        if self.kind == "classification":
            lab = np.asarray(y, np.int64).reshape(-1)
            T = np.zeros((len(lab), self.out_dim))
            T[np.arange(len(lab)), lab] = 1.0
            return T
        return np.asarray(y, np.float64).reshape(len(y), self.out_dim)

    # ---------------------------------------------------------------------------------------------------- learning
    def observe(self, x, y, task_id=None) -> None:
        """One public event. ``task_id`` is ignored (never used, whatever the Setting)."""
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        T = self._targets(y)
        eid = f"e{self.n_events}"
        cache: dict = {}
        for j, s in enumerate(self.slots):
            key = tuple(self.views[j])
            if key not in cache:
                cache[key] = self._feats(self.views[j], X)
            Z = cache[key]
            Y = T[:, self.slot_channels[j]]
            C = None if s["cue"] is None else X[:, s["cue"][0]:s["cue"][1]].copy()
            if s["kind"] == "V0+":
                s["version"].add_event(Z, Y, None, eid, self.cfg["prior_growth"], PRIOR_GRID, self.cfg["prior_sweeps"])
            else:
                s["engine"].observe_event(X.copy(), Z, Y, C, eid)
        self.n_events += 1
        self.n_observed += len(X)

    def end_task(self, task_id=None) -> None:          # boundaries are never used
        return None

    # -------------------------------------------------------------------------------------------------- inference
    def _slot_predict(self, j: int, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
        s = self.slots[j]
        if s["kind"] == "V0+":
            return s["version"].mean(Z)
        C = None if s["cue"] is None else X[:, s["cue"][0]:s["cue"][1]]
        out, _ = s["engine"].query(Z, C, self.cfg["query_mode"])
        return out

    def predict(self, x, task_id=None) -> np.ndarray:
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        out = np.zeros((len(X), self.out_dim))
        cache: dict = {}
        for j in range(len(self.slots)):
            key = tuple(self.views[j])
            if key not in cache:
                cache[key] = self._feats(self.views[j], X)
            out[:, self.slot_channels[j]] = self._slot_predict(j, X, cache[key])
        return out

    def route(self, x) -> np.ndarray:
        """One integer routing decision per query (evaluator interface, (n,)): the tuple of per-slot MAP version
        uids encoded in mixed radix (uid + 1 per slot; 0 = provisional new version). Per-slot: ``route_slots``."""
        R = self.route_slots(x) + 1
        base = int(R.max()) + 1 if R.size else 1
        code = np.zeros(len(R), np.int64)
        for j in range(R.shape[1]):
            code = code * base + R[:, j]
        return code

    def route_slots(self, x) -> np.ndarray:
        """MAP version uid per query and slot (n, n_slots); -1 = provisional new version (diagnostic)."""
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        cols = []
        for j, s in enumerate(self.slots):
            if s["kind"] == "V0+":
                cols.append(np.zeros(len(X), np.int64))
                continue
            Z = self._feats(self.views[j], X)
            C = None if s["cue"] is None else X[:, s["cue"][0]:s["cue"][1]]
            _, P = s["engine"].query(Z, C, self.cfg["query_mode"])
            uids = np.array(list(s["engine"].uids) + [-1])
            cols.append(uids[np.argmax(P, 1)] if P.shape[1] else np.full(len(X), -1))
        return np.stack(cols, 1)

    # ------------------------------------------------------------------------------------------------ persistence
    def config_json(self) -> str:
        return json.dumps(self.cfg, sort_keys=True)

    def state_dict(self) -> dict:
        slots = []
        for s in self.slots:
            if s["kind"] == "V0+":
                slots.append({"kind": "V0+", "version": s["version"].state()})
            else:
                slots.append({"kind": "V1", "engine": s["engine"].vstate()})
        return {"format": "clr.candidates.vcen/1", "config_json": self.config_json(), "registry": self.reg.state_dict(),
                "views": [list(v) for v in self.views], "n_events": int(self.n_events),
                "n_observed": int(self.n_observed), "slots": slots}

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("format") != "clr.candidates.vcen/1":
            raise ValueError("not a VCEN state")
        if json.loads(sd["config_json"]) != json.loads(self.config_json()):
            raise ValueError("refusing to load: VCEN configuration differs")
        self.reg = VRegistry.from_state_dict(sd["registry"])
        self.views = [list(v) for v in sd["views"]]
        self.n_events, self.n_observed = int(sd["n_events"]), int(sd["n_observed"])
        self._build_slots()
        for s, st in zip(self.slots, sd["slots"]):
            if s["kind"] == "V0+":
                s["version"] = Version.from_state(st["version"], s["slices"])
            else:
                s["engine"].load_vstate(st["engine"])

    # ----------------------------------------------------------------------------------------------- accounting
    def resources(self) -> dict:
        sd = self.state_dict()
        arr = nbytes_of(sd)
        txt = _text_bytes(sd)
        n_ver = sum(1 if s["kind"] == "V0+" else s["engine"].K() for s in self.slots)
        n_par = sum(int(np.prod(v.ev.W.shape)) for s in self.slots
                    for v in ([s["version"]] if s["kind"] == "V0+" else s["engine"].mods))
        stored = sum(0 if s["kind"] == "V0+" else
                     sum(len(w["x"]) for w in s["engine"].win) + sum(len(r["x"]) for r in s["engine"].recent)
                     + sum(len(b["x"]) for b in s["engine"].blocked) for s in self.slots)
        return {"n_params_total": int(n_par), "n_params_active": int(n_par), "persistent_bytes": int(arr + txt),
                "persistent_bytes_arrays": int(arr), "persistent_bytes_text": int(txt), "stored_samples": int(stored),
                "train_flops": 0.0, "n_versions": int(n_ver),
                "notes": "self-reported estimate (arrays + text leaves of state_dict); EVAL-P5 measures the file"}

    def integrity_manifest(self) -> dict:
        """Protected units (family A): registry families (content-hashed parameter bytes) and every sealed snapshot.
        Digests are computed exactly as the evaluator recomputes them from the saved state."""
        from ...verify import _digest_lines, _leaf_digest, _select, flatten_tree
        sd = self.state_dict()
        flat = flatten_tree(sd)
        units = [{"name": "registry_families", "keys": ["registry.families"]}]
        for j, s in enumerate(self.slots):
            if s["kind"] != "V1":
                continue
            for i, v in enumerate(s["engine"].mods):
                for q in range(len(v.snapshots)):
                    units.append({"name": f"slot{j}.uid{v.uid}.snap{q}",
                                  "keys": [f"slots[{j}].engine.versions[{i}].snapshots[{q}]"]})
        for u in units:
            sel = _select(flat, u["keys"])
            u["digest"] = _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}) if sel else "EMPTY"
        return {"protected": units, "deterministic": True,
                "note": "snapshots are stored objects, not the served predictor (ADV-MATH O4)"}

    def diagnostics(self, x=None) -> dict:
        out = {"name": self.name, "rung": self.cfg["rung"], "schema": self.schema.raw, "n_events": self.n_events,
               "slots": []}
        for j, s in enumerate(self.slots):
            if s["kind"] == "V0+":
                v = s["version"]
                out["slots"].append({"versions": 1, "lam_f": v.lam_f, "n": v.n})
                continue
            e = s["engine"]
            out["slots"].append({"versions": e.K(), "uids": list(e.uids), "decisions": dict(e.decisions),
                                 "events": dict(e.events), "n_per_version": [v.n for v in e.mods],
                                 "lam_f": [v.lam_f for v in e.mods], "cue_groups": [v.cue_group for v in e.mods],
                                 "snapshots": [len(v.snapshots) for v in e.mods],
                                 "route_log_tail": e.route_log[-5:], "blocked_buffer": len(e.blocked)})
        return out


def _text_bytes(o) -> int:
    if isinstance(o, str):
        return len(o.encode())
    if isinstance(o, dict):
        return sum(len(str(k)) + _text_bytes(v) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return sum(_text_bytes(v) for v in o)
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return 8
    return 0


# =====================================================================================================================
# evalx factories
# =====================================================================================================================
def _mk(public_spec: dict, rung: str, layout, seed: int, kw: dict) -> VCENLearner:
    from ...neural_base import set_threads
    set_threads(1)
    return VCENLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"], rung=rung,
                       layout=layout, seed=seed, **kw)


def build_v0p(public_spec: dict, seed: int = 0, **kw) -> VCENLearner:
    """MAIN ARM V0+ (schema-free)."""
    if "layout" in kw:
        raise ValueError("main VCEN arms are schema-free; use build_v0p_schema for the schema-conditional arm")
    return _mk(public_spec, "V0+", None, seed, kw)


def build_v1(public_spec: dict, seed: int = 0, **kw) -> VCENLearner:
    """MAIN ARM V1 (schema-free)."""
    if "layout" in kw:
        raise ValueError("main VCEN arms are schema-free; use build_v1_schema for the schema-conditional arm")
    return _mk(public_spec, "V1", None, seed, kw)


def build_v0p_schema(public_spec: dict, layout, seed: int = 0, **kw) -> VCENLearner:
    """SCHEMA-CONDITIONAL V0+ (uses the family's declared x_layout: privileged structure, ADV-FAIR O1)."""
    return _mk(public_spec, "V0+", layout, seed, kw)


def build_v1_schema(public_spec: dict, layout, seed: int = 0, **kw) -> VCENLearner:
    """SCHEMA-CONDITIONAL V1 (uses the family's declared x_layout: privileged structure, ADV-FAIR O1)."""
    return _mk(public_spec, "V1", layout, seed, kw)
