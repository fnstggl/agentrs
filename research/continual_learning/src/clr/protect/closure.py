"""Checksummed dependency-closure manifests for protected computations (DIRECTIVE Part 5 §17, §11 A; RES-F).

A protected computation f_v is only as protected as its full dependency closure C_v (§11 A). A `ClosureManifest`
records one sha256 per closure item, each item tagged with its class:

  value     arrays the read path reads (protected values, sealed banks IN FULL, query encoder, normalisation and
            running statistics, positional tables, biases, decoders, address keys, signature constants, routing
            parameters). Hashed bytes + dtype + shape, never "regenerated from a seed" (R2-PROT H2 O1 / H3 O4).
  config    every configuration value the read path or the learning operator depends on (gate rule, routing
            thresholds, projection mode, temperature, planner configuration). Canonical JSON.
  code      sha256 of every source file of the read path (OC1 of H2, never verified there).
  protocol  the evaluation protocol: dtype, fixed evaluation chunk (batch shape), padding rule.
  env       the numerical environment (clr.verify.numerical_env): library versions, numpy SIMD dispatch targets, BLAS
            kernel and thread counts, ISA flags, FTZ/DAZ.

`verify(current)` compares item by item and returns a `Verdict`:
  * level "bitwise"   — every item unchanged: the by-construction invariant (RG Thm 1) applies;
  * level "tolerance" — only env items of a class declared `downgrade` changed AND the caller's probe check passed
                        within the declared tolerance: the guarantee is explicitly downgraded, never silently kept;
  * level "refused"   — any value/config/code/protocol item changed, or an env item whose policy is `fail`, or an
                        item missing/added: the computation must fail closed.

Nothing here uses `assert` for a check (R2-PROT H2 F5b: checks vanish under `python -O`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from typing import Any, Iterable, Mapping, Optional

import numpy as np

from ..verify import array_digest, numerical_env

KINDS = ("value", "config", "code", "protocol", "env")
LEVELS = ("bitwise", "tolerance", "refused")

# env keys whose change can alter floating-point bits of a CPU computation; everything in numerical_env() is
# recorded, but these are the ones a verdict names explicitly (others are still compared).
ENV_BIT_RELEVANT = ("numpy", "scipy", "torch", "numpy_blas", "numpy_dispatch", "machine", "cpu_model",
                    "subnormals_preserved", "torch_threads", "torch_cpu_capability")


class ClosureError(RuntimeError):
    """A protected computation's closure check failed; the computation refuses to serve (fail closed)."""

    def __init__(self, verdict: "Verdict"):
        super().__init__(verdict.summary())
        self.verdict = verdict


def json_digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def value_digest(v: Any) -> str:
    """Digest of a value leaf: bytes + dtype + shape for arrays (float -0.0 vs 0.0 and NaN payloads distinguished)."""
    if isinstance(v, (np.ndarray, np.generic)) or hasattr(v, "detach"):
        return array_digest(v)
    return json_digest(v)


def env_items(env: Optional[Mapping[str, str]] = None, threadpools: bool = True) -> dict:
    env = dict(env if env is not None else numerical_env(threadpools=threadpools))
    return {f"env:{k}": str(v) for k, v in sorted(env.items())}


@dataclasses.dataclass
class Verdict:
    level: str                                   # bitwise | tolerance | refused
    changed: dict                                # item -> kind for changed items
    missing: list
    added: list
    reasons: list
    probe_check: Optional[dict] = None

    @property
    def ok_bitwise(self) -> bool:
        return self.level == "bitwise"

    @property
    def refused(self) -> bool:
        return self.level == "refused"

    def summary(self) -> str:
        s = f"closure verdict {self.level.upper()}"
        if self.changed:
            s += f"; changed {sorted(self.changed)[:12]}"
        if self.missing:
            s += f"; missing {self.missing[:6]}"
        if self.added:
            s += f"; added {self.added[:6]}"
        if self.reasons:
            s += f"; {'; '.join(self.reasons[:4])}"
        return s

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ClosureManifest:
    """item name -> {"kind", "digest", "policy"}; policy "fail" (refuse on change) or "downgrade" (env only: serve at
    tolerance level after a passing probe check)."""

    items: dict
    meta: dict = dataclasses.field(default_factory=dict)

    @staticmethod
    def build(values: Mapping[str, Any] = (), config: Mapping[str, Any] = (), code_files: Iterable[str] = (),
              protocol: Mapping[str, Any] = (), env: Optional[Mapping[str, str]] = None, include_env: bool = True,
              env_policy: str = "downgrade", meta: Optional[dict] = None) -> "ClosureManifest":
        items: dict = {}
        for k, v in dict(values).items():
            items[f"value:{k}"] = {"kind": "value", "digest": value_digest(v), "policy": "fail"}
        for k, v in dict(config).items():
            items[f"config:{k}"] = {"kind": "config", "digest": json_digest(v), "policy": "fail"}
        for p in code_files:
            items[f"code:{os.path.basename(p)}"] = {"kind": "code", "digest": file_digest(p), "policy": "fail"}
        for k, v in dict(protocol).items():
            items[f"protocol:{k}"] = {"kind": "protocol", "digest": json_digest(v), "policy": "fail"}
        if include_env:
            for k, v in env_items(env).items():
                items[k] = {"kind": "env", "digest": json_digest(v), "policy": env_policy, "value": v}
        return ClosureManifest(items, dict(meta or {}))

    def digest(self) -> str:
        """Digest of the whole manifest (excludes the human-readable env values, includes every digest)."""
        return json_digest({k: (v["kind"], v["digest"], v["policy"]) for k, v in sorted(self.items.items())})

    def kinds(self) -> dict:
        out = {k: 0 for k in KINDS}
        for v in self.items.values():
            out[v["kind"]] += 1
        return out

    def verify(self, current: "ClosureManifest", probe_check: Optional[dict] = None) -> Verdict:
        """Compare `current` (rebuilt from the live state) with self (the committed manifest).
        probe_check: {"ok": bool, ...} result of evaluating registered probes against stored references within the
        declared tolerance; required for a "tolerance" verdict, ignored otherwise."""
        changed, reasons = {}, []
        missing = sorted(set(self.items) - set(current.items))
        added = sorted(set(current.items) - set(self.items))
        for k, v in self.items.items():
            c = current.items.get(k)
            if c is not None and (c["digest"] != v["digest"] or c["kind"] != v["kind"]):
                changed[k] = v["kind"]
        # env keys appearing/disappearing (e.g. torch imported later) count as env changes, not as missing values
        env_missing = [k for k in missing if self.items[k]["kind"] == "env"]
        env_added = [k for k in added if current.items[k]["kind"] == "env"]
        hard_missing = [k for k in missing if k not in env_missing]
        hard_added = [k for k in added if k not in env_added]
        for k in env_missing + env_added:
            changed[k] = "env"
        hard = {k: kd for k, kd in changed.items() if kd != "env"}
        env_fail = {k for k, kd in changed.items() if kd == "env"
                    and (self.items.get(k) or current.items.get(k))["policy"] == "fail"}
        if hard or hard_missing or hard_added or env_fail:
            if hard:
                reasons.append("closure item(s) changed: " + ", ".join(sorted(hard)[:8]))
            if hard_missing or hard_added:
                reasons.append("closure item set changed")
            if env_fail:
                reasons.append("environment change with fail policy: " + ", ".join(sorted(env_fail)[:6]))
            return Verdict("refused", changed, hard_missing, hard_added, reasons, probe_check)
        if changed:                                        # env-only change, downgrade policy
            names = sorted(changed)
            if probe_check is None or not probe_check.get("ok", False):
                reasons.append("environment changed (" + ", ".join(names[:6]) + ") and the probe check "
                               + ("was not run" if probe_check is None else "failed"))
                return Verdict("refused", changed, [], [], reasons, probe_check)
            reasons.append("environment changed (" + ", ".join(names[:6]) + "): guarantee downgraded to tolerance")
            return Verdict("tolerance", changed, [], [], reasons, probe_check)
        return Verdict("bitwise", {}, [], [], [], probe_check)

    def to_json(self) -> dict:
        return {"items": self.items, "meta": self.meta, "digest": self.digest()}

    @staticmethod
    def from_json(d: Mapping) -> "ClosureManifest":
        m = ClosureManifest(dict(d["items"]), dict(d.get("meta", {})))
        if "digest" in d and d["digest"] != m.digest():
            v = Verdict("refused", {}, [], [], ["manifest self-digest mismatch (manifest file tampered)"])
            raise ClosureError(v)
        return m
