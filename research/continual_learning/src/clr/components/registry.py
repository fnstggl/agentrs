"""Component A — versioned feature registry (DIRECTIVE Part 5 §13).

A FEATURE FAMILY phi_j: R^{in} -> R^{out_j} is an immutable record:

  identity           ``family_id`` = sha256 content hash of (kind, version, input schema, output dim, activation
                     support certificate, dependencies, and the BYTES of every parameter array). Parameters are
                     persisted, never regenerated from seeds (R2-NUM on X1 O6 / on H1 N4c: NumPy's NEP 19 does not
                     guarantee Generator streams across releases); the hash is re-checked on load.
  parameter version  ``version`` (an integer; a new parameter version is a NEW family, related by a migration record)
  input schema       {"source": "x" | "families", "in_dim", "dtype", "encoder"} — "families" = hierarchical: the input
                     is the concatenation of other families' outputs (listed in ``dependencies``)
  output dim         ``out_dim``
  activation support ``support``: {"type": "dense"} or a CERTIFICATE {"type": "zero_on_box", "lo", "hi"} meaning
                     phi(x) == 0 exactly for every x in the box, by construction of the gate (``gate`` param)
  provenance         who / when / why / proposal method / parent families
  training evidence  samples (count, digest) used to construct or fit the parameters (0 for random families)
  dependency closure ``dependencies`` (direct) + ``FeatureRegistry.closure`` (transitive), incl. the input encoder
  applicable context ``context`` (e.g. {"scope": "global"} or an isolation tag)
  storage / compute  ``cost()``: parameter bytes, flops per sample, marginal statistic bytes at a given width

z(x) = concat(phi_1(x), ..., phi_K(x)) in REGISTRY ORDER (append-only; this is the canonical key order the exact
accumulators and the bitwise mode rely on).

The REGISTRY is append-only: families are admitted (``admit``, normally through ``clr.components.admission``),
retired only through an explicit ``MigrationRecord`` (``supersede`` / ``retire``), and retired ids are TOMBSTONED:
they can never be re-admitted silently (R2-NUM on X1 O4: pruning + lazy re-materialisation resurrected features
with zero history, predictions off by 1.68). The manifest is checksummed with ``clr.verify`` digests; ``save`` /
``load`` use the pickle-free checksummed state format and refuse a family whose recomputed content hash differs.

Also here: ``HistoryEnvelope`` (an exact, mergeable, order-invariant max/min semilattice summary of historical inputs
used to DISCHARGE the Case-1 proof obligation of §13 without the raw data) and the raw-data archives used for Case-2
backfill (``FullArchive``: exact; ``ReservoirArchive``: uniform subsample, approximate).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any, Callable, Optional

import numpy as np

Array = np.ndarray

KINDS = ("affine", "relu_rf", "rff", "tanh_rf", "pairs", "identity")


class RegistryError(RuntimeError):
    pass


def _arr_bytes_digest(a: Any) -> str:
    from ..verify import array_digest
    return array_digest(np.ascontiguousarray(np.asarray(a)))


def _canon(v: Any) -> Any:
    """JSON-canonical form of small metadata (arrays -> digests)."""
    if isinstance(v, np.ndarray):
        return {"array_sha256": _arr_bytes_digest(v)}
    if isinstance(v, dict):
        return {str(k): _canon(v[k]) for k in sorted(v)}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v).hex()
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


# =====================================================================================================================
# Feature families
# =====================================================================================================================
@dataclasses.dataclass
class FeatureFamily:
    name: str
    kind: str
    in_dim: int
    out_dim: int
    params: dict                                   # arrays (persisted) + scalars
    version: int = 1
    input_schema: dict = dataclasses.field(default_factory=lambda: {"source": "x", "dtype": "float64",
                                                                     "encoder": "raw-x-v1"})
    support: dict = dataclasses.field(default_factory=lambda: {"type": "dense"})
    gate: Optional[dict] = None                    # {"type": "box_ramp", "lo", "hi", "margin"}
    provenance: dict = dataclasses.field(default_factory=dict)
    training_evidence: dict = dataclasses.field(default_factory=lambda: {"n": 0, "digest": None})
    dependencies: list = dataclasses.field(default_factory=list)
    context: dict = dataclasses.field(default_factory=lambda: {"scope": "global"})

    # -- identity ------------------------------------------------------------------------------------------------------
    def identity_payload(self) -> dict:
        return _canon({"kind": self.kind, "version": self.version, "in_dim": self.in_dim, "out_dim": self.out_dim,
                       "input_schema": self.input_schema, "support": self.support, "gate": self.gate,
                       "dependencies": list(self.dependencies), "params": self.params})

    @property
    def family_id(self) -> str:
        return hashlib.sha256(json.dumps(self.identity_payload(), sort_keys=True).encode()).hexdigest()[:24]

    # -- computation ---------------------------------------------------------------------------------------------------
    def _base(self, x: Array) -> Array:
        p = self.params
        if self.kind in ("affine", "identity"):
            return np.concatenate([x, np.ones((len(x), 1))], 1) if self.kind == "affine" else x.copy()
        if self.kind == "relu_rf":
            return np.maximum(0.0, x @ p["W"] + p["b"])
        if self.kind == "tanh_rf":
            return np.tanh(x @ p["W"] + p["b"])
        if self.kind == "rff":
            return np.sqrt(2.0 / p["W"].shape[1]) * np.cos(x @ p["W"] + p["b"])
        if self.kind == "pairs":
            I, J = p["I"], p["J"]
            return x[:, I] * x[:, J]
        raise RegistryError(f"unknown kind {self.kind}")

    def gate_values(self, x: Array) -> Optional[Array]:
        g = self.gate
        if g is None:
            return None
        if g["type"] == "box_ramp":
            lo, hi = np.asarray(g["lo"]), np.asarray(g["hi"])
            dist = np.maximum(np.maximum(lo[None] - x, x - hi[None]), 0.0).max(axis=1)
            return np.clip(dist / float(g["margin"]), 0.0, 1.0)
        raise RegistryError(f"unknown gate {g['type']}")

    def __call__(self, x: Array) -> Array:
        x = np.asarray(x, np.float64)
        z = self._base(x)
        gv = self.gate_values(x)
        if gv is not None:
            z = z * gv[:, None]
            z[gv == 0.0] = 0.0                      # exact +0.0 (no -0.0) on the certified region
        return z

    # -- support certificate -------------------------------------------------------------------------------------------
    def certified_zero_on(self, lo: Array, hi: Array) -> bool:
        """True iff the family is zero BY CONSTRUCTION on the box [lo, hi] (proof: gate distance is 0 there, and the
        gate multiplies the output and forces +0.0). Dense families: False."""
        if self.gate is None or self.gate["type"] != "box_ramp":
            return False
        glo, ghi = np.asarray(self.gate["lo"]), np.asarray(self.gate["hi"])
        return bool(np.all(np.asarray(lo) >= glo) and np.all(np.asarray(hi) <= ghi))

    def falsify_support(self, rng: np.random.Generator, n: int = 256) -> int:
        """Randomised check of the certificate (sampling the certified box incl. its corners): number of
        counterexamples (must be 0). Not the proof — the proof is the construction."""
        if self.support.get("type") != "zero_on_box":
            return 0
        lo, hi = np.asarray(self.support["lo"]), np.asarray(self.support["hi"])
        x = rng.uniform(lo, hi, (n, len(lo)))
        x[: min(n, 2)] = np.stack([lo, hi])[: min(n, 2)]
        return int(np.any(self(x) != 0.0, axis=1).sum())

    # -- cost ------------------------------------------------------------------------------------------------------------
    def param_bytes(self) -> int:
        return int(sum(np.asarray(v).nbytes for v in self.params.values() if isinstance(v, np.ndarray)))

    def cost(self, existing_width: int = 0, out_dim: int = 1) -> dict:
        D = self.out_dim
        flops = {"affine": 0, "identity": 0, "pairs": D}.get(self.kind, 2 * self.in_dim * D + 2 * D)
        if self.gate is not None:
            flops += 3 * self.in_dim + D
        d2 = existing_width + D
        marg = 8 * ((d2 * (d2 + 1)) // 2 - (existing_width * (existing_width + 1)) // 2 + D * out_dim * 2)
        return {"param_bytes": self.param_bytes(), "flops_per_sample": int(flops),
                "marginal_statistic_bytes": int(marg)}

    # -- persistence -----------------------------------------------------------------------------------------------------
    def record(self) -> dict:
        """Full JSON-able metadata (parameters by digest); arrays travel separately in ``arrays()``."""
        return {"family_id": self.family_id, "name": self.name, "kind": self.kind, "version": self.version,
                "in_dim": self.in_dim, "out_dim": self.out_dim, "input_schema": self.input_schema,
                "support": _canon(self.support), "gate": _canon(self.gate), "provenance": self.provenance,
                "training_evidence": self.training_evidence, "dependencies": list(self.dependencies),
                "context": self.context, "cost": self.cost(),
                "params": {k: ({"array_sha256": _arr_bytes_digest(v), "shape": list(np.asarray(v).shape),
                                "dtype": str(np.asarray(v).dtype)} if isinstance(v, np.ndarray) else v)
                           for k, v in sorted(self.params.items())}}

    def state(self) -> dict:
        def gate_state(g):
            if g is None:
                return None
            return {k: (np.asarray(v, np.float64) if k in ("lo", "hi") else v) for k, v in g.items()}
        sup = {k: (np.asarray(v, np.float64) if k in ("lo", "hi") else v) for k, v in self.support.items()}
        return {"name": self.name, "kind": self.kind, "in_dim": self.in_dim, "out_dim": self.out_dim,
                "params": dict(self.params), "version": self.version, "input_schema": dict(self.input_schema),
                "support": sup, "gate": gate_state(self.gate), "provenance": json.dumps(self.provenance),
                "training_evidence": json.dumps(self.training_evidence), "dependencies": list(self.dependencies),
                "context": json.dumps(self.context), "family_id": self.family_id}

    @staticmethod
    def from_state(s: dict) -> "FeatureFamily":
        def unarr(d):
            if d is None:
                return None
            return {k: (np.asarray(v, np.float64) if k in ("lo", "hi") else v) for k, v in d.items()}
        f = FeatureFamily(s["name"], s["kind"], int(s["in_dim"]), int(s["out_dim"]),
                          {k: (np.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in s["params"].items()},
                          int(s["version"]), dict(s["input_schema"]), unarr(s["support"]), unarr(s["gate"]),
                          json.loads(s["provenance"]), json.loads(s["training_evidence"]), list(s["dependencies"]),
                          json.loads(s["context"]))
        if f.family_id != s["family_id"]:
            raise RegistryError(f"family {s['name']}: recomputed content hash {f.family_id} != stored "
                                f"{s['family_id']} (parameters or metadata changed): refusing to load")
        return f


# ---------------------------------------------------------------------------------------------------------------------
# Family constructors (parameters drawn once, then PERSISTED)
# ---------------------------------------------------------------------------------------------------------------------
def affine_family(in_dim: int, name: str = "affine", **meta) -> FeatureFamily:
    return FeatureFamily(name, "affine", in_dim, in_dim + 1, {}, provenance=meta.get("provenance", {
        "created_by": "declared initial map", "time": time.time()}))


def random_family(kind: str, in_dim: int, width: int, scale: float, seed: int, name: Optional[str] = None,
                  gate: Optional[dict] = None, provenance: Optional[dict] = None) -> FeatureFamily:
    rng = np.random.default_rng(seed)
    if kind == "rff":
        W = rng.standard_normal((in_dim, width)) * (scale / np.sqrt(in_dim))
        b = rng.uniform(0, 2 * np.pi, width)
    elif kind in ("relu_rf", "tanh_rf"):
        W = rng.standard_normal((in_dim, width)) * (scale / np.sqrt(in_dim))
        b = rng.standard_normal(width) * 0.5 * scale
    else:
        raise ValueError(kind)
    support = {"type": "dense"}
    if gate is not None:
        support = {"type": "zero_on_box", "lo": np.asarray(gate["lo"], np.float64),
                   "hi": np.asarray(gate["hi"], np.float64)}
        gate = {"type": "box_ramp", "lo": np.asarray(gate["lo"], np.float64),
                "hi": np.asarray(gate["hi"], np.float64), "margin": float(gate["margin"])}
    return FeatureFamily(name or f"{kind}{width}@{scale:g}#{seed}" + ("+gate" if gate else ""), kind, in_dim, width,
                         {"W": W, "b": b, "scale": float(scale), "draw_seed": int(seed)}, gate=gate,
                         support=support,
                         provenance=provenance or {"created_by": "random proposal", "seed": int(seed),
                                                   "time": time.time()})


def pairs_family(in_dim: int, name: str = "pairs", gate: Optional[dict] = None) -> FeatureFamily:
    I, J = np.triu_indices(in_dim)
    support = {"type": "dense"}
    if gate is not None:
        support = {"type": "zero_on_box", "lo": np.asarray(gate["lo"], np.float64),
                   "hi": np.asarray(gate["hi"], np.float64)}
        gate = {"type": "box_ramp", "lo": np.asarray(gate["lo"], np.float64),
                "hi": np.asarray(gate["hi"], np.float64), "margin": float(gate["margin"])}
    return FeatureFamily(name, "pairs", in_dim, len(I), {"I": I.astype(np.int64), "J": J.astype(np.int64)},
                         gate=gate, support=support, provenance={"created_by": "quadratic proposal"})


# =====================================================================================================================
# Migration records
# =====================================================================================================================
@dataclasses.dataclass
class MigrationRecord:
    old_ids: list
    new_ids: list
    reason: str
    statistic_transform: str          # "exact:subblock-prune" | "exact:backfill" | "approximate:<what>"
    validation: dict                  # measured evidence that the migration preserves what it claims
    approved_by: str
    time: float = dataclasses.field(default_factory=time.time)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


# =====================================================================================================================
# Registry
# =====================================================================================================================
class FeatureRegistry:
    def __init__(self, in_dim: int, encoder: str = "raw-x-v1"):
        self.in_dim, self.encoder = int(in_dim), encoder
        self.families: list[FeatureFamily] = []      # admitted, in canonical order (append-only)
        self.retired: dict[str, dict] = {}           # family_id -> {"record", "migration"} (tombstones)
        self.migrations: list[MigrationRecord] = []
        self.log: list[dict] = []                    # admission / retirement decisions (JSON-able)

    # -- queries ---------------------------------------------------------------------------------------------------------
    def ids(self) -> list[str]:
        return [f.family_id for f in self.families]

    def get(self, fid: str) -> FeatureFamily:
        for f in self.families:
            if f.family_id == fid:
                return f
        raise KeyError(fid)

    @property
    def width(self) -> int:
        return int(sum(f.out_dim for f in self.families))

    def slices(self) -> dict[str, slice]:
        out, o = {}, 0
        for f in self.families:
            out[f.family_id] = slice(o, o + f.out_dim)
            o += f.out_dim
        return out

    def closure(self, fid: str) -> list[str]:
        """Transitive dependency closure (family ids, plus 'encoder:<name>')."""
        seen, stack = [], [fid]
        while stack:
            f = stack.pop()
            if f in seen:
                continue
            seen.append(f)
            stack.extend(self.get(f).dependencies)
        return seen + [f"encoder:{self.encoder}"]

    # -- computation -------------------------------------------------------------------------------------------------------
    def features(self, x: Array, families: Optional[list[FeatureFamily]] = None) -> Array:
        x = np.asarray(x, np.float64)
        x = x.reshape(1, -1) if x.ndim == 1 else x
        fams = self.families if families is None else families
        cache: dict[str, Array] = {}
        outs = []
        for f in fams:
            outs.append(self._eval(f, x, cache))
        return np.concatenate(outs, 1) if outs else np.zeros((len(x), 0))

    def _eval(self, f: FeatureFamily, x: Array, cache: dict) -> Array:
        if f.family_id in cache:
            return cache[f.family_id]
        if f.input_schema.get("source") == "families":
            inp = np.concatenate([self._eval(self.get(d), x, cache) for d in f.dependencies], 1)
        else:
            inp = x
        z = f(inp)
        cache[f.family_id] = z
        return z

    # -- mutation (called by admission transactions) ------------------------------------------------------------------------
    def check_admissible(self, fam: FeatureFamily) -> None:
        fid = fam.family_id
        if fid in self.retired:
            raise RegistryError(f"{fam.name} ({fid}) is tombstoned (retired); re-admission needs a migration record")
        if fid in self.ids():
            raise RegistryError(f"{fam.name} ({fid}) is already admitted")
        for d in fam.dependencies:
            if d not in self.ids():
                raise RegistryError(f"{fam.name}: dependency {d} is not admitted")
        if fam.input_schema.get("source", "x") == "x" and fam.in_dim != self.in_dim:
            raise RegistryError(f"{fam.name}: input dim {fam.in_dim} != registry input dim {self.in_dim}")

    def _append(self, fam: FeatureFamily, record: dict) -> None:
        self.check_admissible(fam)
        self.families.append(fam)
        self.log.append({"event": "admit", "family_id": fam.family_id, "name": fam.name, **record})

    def retire(self, fid: str, migration: MigrationRecord) -> int:
        """Remove a family from the active order (caller prunes the statistics with LinearEvidence.pruned) and
        tombstone its id. Returns the family's column offset. Requires an explicit migration record."""
        if fid not in migration.old_ids:
            raise RegistryError("migration record does not name this family")
        sl = self.slices()[fid]
        fam = self.get(fid)
        for f in self.families:
            if fid in f.dependencies:
                raise RegistryError(f"{f.name} depends on {fam.name}: retire dependants first")
        self.families = [f for f in self.families if f.family_id != fid]
        self.retired[fid] = {"record": fam.record(), "migration": migration.to_json()}
        self.migrations.append(migration)
        self.log.append({"event": "retire", "family_id": fid, "migration": migration.to_json()})
        return sl.start

    # -- manifest / persistence ----------------------------------------------------------------------------------------------
    def manifest(self) -> dict:
        from ..verify import tree_digest
        body = {"in_dim": self.in_dim, "encoder": self.encoder,
                "order": self.ids(), "families": [f.record() for f in self.families],
                "tombstones": sorted(self.retired), "migrations": [m.to_json() for m in self.migrations]}
        params = {f.family_id: {k: v for k, v in f.params.items() if isinstance(v, np.ndarray)}
                  for f in self.families}
        body["params_digest"] = tree_digest(params) if params else None
        body["manifest_sha256"] = hashlib.sha256(json.dumps(_canon(body), sort_keys=True).encode()).hexdigest()
        return body

    def state_dict(self) -> dict:
        return {"in_dim": self.in_dim, "encoder": self.encoder, "families": [f.state() for f in self.families],
                "retired": json.dumps(self.retired), "migrations": json.dumps([m.to_json() for m in self.migrations]),
                "log": json.dumps(self.log, default=str), "manifest_sha256": self.manifest()["manifest_sha256"]}

    @staticmethod
    def from_state_dict(sd: dict) -> "FeatureRegistry":
        r = FeatureRegistry(int(sd["in_dim"]), sd["encoder"])
        r.families = [FeatureFamily.from_state(s) for s in sd["families"]]
        r.retired = json.loads(sd["retired"])
        r.migrations = [MigrationRecord(**m) for m in json.loads(sd["migrations"])]
        r.log = json.loads(sd["log"])
        if r.manifest()["manifest_sha256"] != sd["manifest_sha256"]:
            raise RegistryError("registry manifest checksum mismatch: refusing to load")
        return r

    def save(self, path: str) -> str:
        from ..verify import save_state
        return save_state(self.state_dict(), path)

    @staticmethod
    def load(path: str) -> "FeatureRegistry":
        from ..verify import load_state
        return FeatureRegistry.from_state_dict(load_state(path, verify=True))

    def persistent_bytes(self) -> int:
        return int(sum(f.param_bytes() + 512 for f in self.families) + 512 * len(self.retired))


# =====================================================================================================================
# History summaries and archives
# =====================================================================================================================
class HistoryEnvelope:
    """Exact per-coordinate min / max over a set of historical inputs (a max/min semilattice: order-invariant,
    idempotent, mergeable bitwise). Retraction does NOT shrink it — the envelope stays a superset of the remaining
    history, so certificates derived from it stay sound."""

    def __init__(self, in_dim: int):
        self.lo = np.full(in_dim, np.inf)
        self.hi = np.full(in_dim, -np.inf)
        self.n = 0

    def update(self, x: Array) -> None:
        x = np.asarray(x, np.float64).reshape(-1, len(self.lo))
        if len(x):
            self.lo = np.minimum(self.lo, x.min(0))
            self.hi = np.maximum(self.hi, x.max(0))
            self.n += len(x)

    def merge(self, other: "HistoryEnvelope") -> "HistoryEnvelope":
        e = HistoryEnvelope(len(self.lo))
        e.lo, e.hi, e.n = np.minimum(self.lo, other.lo), np.maximum(self.hi, other.hi), self.n + other.n
        return e

    @property
    def empty(self) -> bool:
        return self.n == 0

    def state_dict(self) -> dict:
        return {"lo": self.lo.copy(), "hi": self.hi.copy(), "n": int(self.n)}

    def load_state_dict(self, sd: dict) -> None:
        self.lo, self.hi, self.n = np.array(sd["lo"]), np.array(sd["hi"]), int(sd["n"])

    def nbytes(self) -> int:
        return int(self.lo.nbytes + self.hi.nbytes + 8)


class FullArchive:
    """Append-only raw (x, y, w) archive: exact Case-2 backfill. ``complete_for(n)`` checks it holds as many rows as
    the evidence it must reconstruct."""

    exact = True

    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim, self.out_dim = in_dim, out_dim
        self.xs: list[Array] = []
        self.ys: list[Array] = []
        self.ws: list[Array] = []
        self.n = 0

    def add(self, x: Array, y: Array, w: Optional[Array] = None) -> None:
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        self.xs.append(x.copy())
        self.ys.append(np.asarray(y, np.float64).reshape(len(x), self.out_dim).copy())
        self.ws.append(np.ones(len(x)) if w is None else np.asarray(w, np.float64).reshape(len(x)).copy())
        self.n += len(x)

    def data(self) -> tuple[Array, Array, Array]:
        if not self.xs:
            return np.zeros((0, self.in_dim)), np.zeros((0, self.out_dim)), np.zeros(0)
        return np.concatenate(self.xs), np.concatenate(self.ys), np.concatenate(self.ws)

    def compact(self) -> None:
        if len(self.xs) > 1:
            X, Y, w = self.data()
            self.xs, self.ys, self.ws = [X], [Y], [w]

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.xs + self.ys + self.ws))

    def state_dict(self) -> dict:
        X, Y, w = self.data()
        return {"X": X, "Y": Y, "w": w, "n": int(self.n)}

    def load_state_dict(self, sd: dict) -> None:
        self.xs, self.ys, self.ws = [np.array(sd["X"])], [np.array(sd["Y"])], [np.array(sd["w"])]
        self.n = int(sd["n"])


class ReservoirArchive:
    """Uniform reservoir (Vitter's algorithm R) of at most ``capacity`` rows: approximate Case-2 backfill by the
    Horvitz-Thompson scaling (n_total / n_kept) — unbiased for sums over the stream, NOT exact."""

    exact = False

    def __init__(self, in_dim: int, out_dim: int, capacity: int, seed: int = 0):
        self.in_dim, self.out_dim, self.capacity = in_dim, out_dim, int(capacity)
        self.X = np.zeros((0, in_dim))
        self.Y = np.zeros((0, out_dim))
        self.n = 0
        self.rng = np.random.default_rng(seed)

    def add(self, x: Array, y: Array, w: Optional[Array] = None) -> None:
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        y = np.asarray(y, np.float64).reshape(len(x), self.out_dim)
        for i in range(len(x)):
            self.n += 1
            if len(self.X) < self.capacity:
                self.X = np.vstack([self.X, x[i:i + 1]])
                self.Y = np.vstack([self.Y, y[i:i + 1]])
            else:
                j = int(self.rng.integers(0, self.n))
                if j < self.capacity:
                    self.X[j], self.Y[j] = x[i], y[i]

    def data(self) -> tuple[Array, Array, Array]:
        scale = self.n / max(len(self.X), 1)
        return self.X, self.Y, np.full(len(self.X), scale)

    def nbytes(self) -> int:
        return int(self.X.nbytes + self.Y.nbytes + 64)

    def state_dict(self) -> dict:
        return {"X": self.X, "Y": self.Y, "n": int(self.n), "capacity": self.capacity,
                "rng": json.dumps(self.rng.bit_generator.state)}

    def load_state_dict(self, sd: dict) -> None:
        self.X, self.Y, self.n = np.array(sd["X"]), np.array(sd["Y"]), int(sd["n"])
        self.capacity = int(sd["capacity"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = json.loads(sd["rng"])


class WindowBuffer:
    """FIFO window of the most recent raw rows, plus the HistoryEnvelope of every row that has LEFT the window.
    Proof obligation for 'certified zero + partial backfill' admission: every historical row is either still in the
    window (raw, can be backfilled exactly) or inside ``evicted`` (covered by the support certificate)."""

    def __init__(self, in_dim: int, out_dim: int, capacity: int):
        self.in_dim, self.out_dim, self.capacity = in_dim, out_dim, int(capacity)
        self.X = np.zeros((0, in_dim))
        self.Y = np.zeros((0, out_dim))
        self.evicted = HistoryEnvelope(in_dim)
        self.all = HistoryEnvelope(in_dim)

    def add(self, x: Array, y: Array) -> None:
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        y = np.asarray(y, np.float64).reshape(len(x), self.out_dim)
        self.all.update(x)
        self.X = np.vstack([self.X, x])
        self.Y = np.vstack([self.Y, y])
        over = len(self.X) - self.capacity
        if over > 0:
            self.evicted.update(self.X[:over])
            self.X, self.Y = self.X[over:], self.Y[over:]

    def nbytes(self) -> int:
        return int(self.X.nbytes + self.Y.nbytes + self.evicted.nbytes() + self.all.nbytes())

    def state_dict(self) -> dict:
        return {"X": self.X, "Y": self.Y, "evicted": self.evicted.state_dict(), "all": self.all.state_dict(),
                "capacity": self.capacity}

    def load_state_dict(self, sd: dict) -> None:
        self.X, self.Y, self.capacity = np.array(sd["X"]), np.array(sd["Y"]), int(sd["capacity"])
        self.evicted.load_state_dict(sd["evicted"])
        self.all.load_state_dict(sd["all"])
