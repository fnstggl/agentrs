"""certgate — RES-G's certified gated features arm (E-B7 run, ``certzero``) packaged as a standalone evalx learner.

What it is (RES-G's code, reused unchanged; IMPL-B only packages it): ``clr.components.learners.ExpansionLearner``
with ``variant="certzero"``:
  * an exact float64 ridge base (Component B ``LinearEvidence`` over the registry features; equal to joint ridge on the
    current features within float64 tolerance, RES-G H-G7b);
  * task-free growth: every ``check_every`` samples a Component-A admission transaction (``AdmissionTransaction``,
    steps 1-7 of DIRECTIVE §13) over seeded random-feature candidates that are GATED to be exactly zero on the box
    of every row that has left the window (support certificate ``zero_on_box``: Case 1); rows still in the window are
    backfilled exactly from their raw values; nothing else is stored beyond the window and the probe reservoir;
  * label of every admission: ``exact:case1-certified-zero+window-backfill``.

What IMPL-B adds (no change to RES-G's decisions or numerics):
  * ``base``: "rf" (default) = the declared affine map PLUS a dense seeded ReLU random-feature family of width
    ``base_width`` present from t = 0, i.e. an exact RF-ridge base (the brief's wording; needed on E-B3, whose
    mechanisms are tanh networks); "affine" = RES-G-EB7's exact configuration (the declared initial map only).
  * time-free provenance of the base families, so two constructions with the same seed give bitwise-identical
    ``state_dict``s (RES-G's ``affine_family`` stamps ``time.time()`` into the provenance string; IDs never depended
    on it — the family_id hash excludes provenance).
  * ``resources()["persistent_bytes"]`` = the evaluator's measurement rule applied to ``state_dict()`` (RES-G's own
    breakdown is kept as ``bytes_breakdown_self``), so the self-report cannot under-report.
  * ``diagnostics(x=None)``: the admitted families with their BOX certificates ("this family is exactly 0 on this
    box"), and for given inputs the fraction inside the certified history box. A box certificate is not a
    capability certificate: it says where the NEW features are silent, not that an old capability is retained (the
    base is refit on all data and moves).
  * ``task_id`` arguments are ignored and ``end_task`` is a no-op (RES-G's learner never read them; tested).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ...components.evidence import LinearEvidence
from ...components.learners import ExpansionLearner, _seed
from ...components.registry import FeatureRegistry, affine_family, random_family
from ..crisp.util import state_nbytes

Array = np.ndarray
BASES = ("rf", "affine")


class CertGateLearner(ExpansionLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", seed: int = 0, base: str = "rf",
                 base_width: int = 256, base_kind: str = "relu_rf", base_scale: float = 1.0, **kw):
        if base not in BASES:
            raise ValueError(f"base must be one of {BASES}")
        if kw.pop("variant", "certzero") != "certzero":
            raise ValueError("certgate is the certzero variant only")
        super().__init__(in_dim, out_dim, kind, variant="certzero", seed=seed, **kw)
        self.base, self.base_width, self.base_kind, self.base_scale = base, int(base_width), base_kind, float(base_scale)
        self.name = f"certgate[{base}{self.base_width if base == 'rf' else ''}]"
        # rebuild the declared base registry with time-free provenance (same families as RES-G for base="affine")
        reg = FeatureRegistry(self.in_dim)
        reg._append(affine_family(self.in_dim, provenance={"created_by": "declared initial map (certgate base)"}),
                    {"label": "declared initial map"})
        if base == "rf":
            sd = _seed(seed, "certgate-base")
            reg._append(random_family(base_kind, self.in_dim, self.base_width, self.base_scale, sd,
                                      name=f"base-{base_kind}{self.base_width}",
                                      provenance={"created_by": "certgate base: dense RF family declared at t=0",
                                                  "seed": int(sd)}),
                        {"label": "certgate base (dense, declared at t=0; not an admission)"})
        self.reg = reg
        self.ev = LinearEvidence(self.reg.width, self.out_dim, lam=self.cfg["lam"], a0=1.0, b0=1e-4, name="shared")
        self.cfg_base = {"base": base, "base_width": self.base_width, "base_kind": base_kind,
                         "base_scale": self.base_scale}

    # the evaluator only calls end_task when the Setting declares boundaries; certgate never uses them
    def end_task(self, task_id: Optional[int] = None) -> None:
        return None

    def observe(self, x, y, task_id=None):
        return super().observe(x, y, task_id=None)

    def predict(self, x, task_id=None):
        return super().predict(x, task_id=None)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["certgate"] = dict(self.cfg_base)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        cb = sd["certgate"]
        self.base, self.base_width = cb["base"], int(cb["base_width"])
        self.base_kind, self.base_scale = cb["base_kind"], float(cb["base_scale"])
        self.cfg_base = dict(cb)

    def resources(self) -> dict:
        r = super().resources()
        r["bytes_breakdown_self"] = r.pop("bytes_breakdown")
        r["persistent_bytes_self"] = r["persistent_bytes"]
        r["persistent_bytes"] = int(state_nbytes(self.state_dict()))   # = evaluator rule on the saved state
        r["regenerable_bytes"] = 0
        r["certificates"] = self._certificates()
        r["notes"] = (f"certgate[{self.base}] = clr.components ExpansionLearner[certzero]; box certificates "
                      "(new families exactly 0 on the evicted-history box), not capability certificates")
        return r

    def _certificates(self) -> list:
        out = []
        for f in self.reg.families:
            if f.support.get("type") == "zero_on_box":
                out.append({"family": f.name, "family_id": f.family_id, "type": "box: family exactly 0 on [lo, hi]",
                            "lo": np.asarray(f.support["lo"]).tolist(), "hi": np.asarray(f.support["hi"]).tolist()})
        return out

    def diagnostics(self, x: Optional[Array] = None) -> dict:
        d = super().diagnostics()
        d["certificates"] = self._certificates()
        env = self.win.evicted
        d["evicted_history_box"] = None if env.empty else {"lo": env.lo.tolist(), "hi": env.hi.tolist(), "n": env.n}
        if x is not None:
            X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
            inside = (np.zeros(len(X), bool) if env.empty else
                      np.all((X >= env.lo[None]) & (X <= env.hi[None]), axis=1))
            d["inputs_in_evicted_history_box"] = float(inside.mean()) if len(X) else None
            d["in_box"] = inside
        return d


def build(public_spec: dict, seed: int = 0, base: str = "rf", **kw) -> CertGateLearner:
    """evalx learner factory ``clr.candidates.certgate:build`` (public_spec = {in_dim, out_dim, kind})."""
    return CertGateLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"], seed=seed,
                           base=base, **kw)
