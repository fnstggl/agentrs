"""Immutable per-parent-set feature maps for mechanism versions (RES-E, clr.mech).

phi_P(x) = [1, xs_P, rff_P(xs_P)] where xs = (x - mu) / sd is a FROZEN standardisation (estimated once from the first
rows of the stream, then never changed; stored in the state) and rff_P is an immutable random Fourier family built
with RES-G's content-hashed ``clr.components.registry.random_family`` (parameters persisted, never regenerated from a
seed at load time). Different parent sets get independent families; a version's statistics are only ever combined
with statistics of the SAME family (the family id is checked).
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..components.registry import FeatureFamily, random_family


def _pseed(base: int, P: tuple) -> int:
    h = hashlib.sha256(f"{int(base)}|{','.join(str(int(p)) for p in P)}".encode()).digest()
    return int.from_bytes(h[:4], "little")


class Standardizer:
    def __init__(self, mu=None, sd=None):
        self.mu = None if mu is None else np.asarray(mu, float)
        self.sd = None if sd is None else np.asarray(sd, float)

    @property
    def frozen(self) -> bool:
        return self.mu is not None

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd > 1e-8, sd, 1.0)

    def __call__(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd


class FeatureBank:
    """Cache of immutable feature maps keyed by parent set (tuple of input indices into an ALIGNED input vector)."""

    def __init__(self, n_rff: int = 48, ls: float = 1.0, seed: int = 0):
        self.n_rff, self.ls, self.seed = int(n_rff), float(ls), int(seed)
        self.fams: dict = {}

    def family(self, P: tuple) -> FeatureFamily | None:
        P = tuple(int(p) for p in P)
        if not P or self.n_rff == 0:
            return None
        if P not in self.fams:
            self.fams[P] = random_family("rff", len(P), self.n_rff, scale=np.sqrt(len(P)) / self.ls,
                                         seed=_pseed(self.seed, P), name=f"mech-rff{self.n_rff}|P={P}",
                                         provenance={"created_by": "clr.mech FeatureBank", "parents": list(P),
                                                     "base_seed": self.seed})
        return self.fams[P]

    def dim(self, P: tuple) -> int:
        return 1 + len(P) + (self.n_rff if P else 0)

    def __call__(self, Xs, P: tuple) -> np.ndarray:
        """Xs: standardised aligned inputs (n, d). Returns (n, dim(P))."""
        Xs = np.asarray(Xs, float)
        n = len(Xs)
        P = tuple(int(p) for p in P)
        if not P:
            return np.ones((n, 1))
        Z = Xs[:, list(P)]
        fam = self.family(P)
        parts = [np.ones((n, 1)), Z]
        if fam is not None:
            parts.append(fam(Z))
        return np.concatenate(parts, 1)

    def family_id(self, P: tuple) -> str:
        fam = self.family(tuple(P))
        return "bias-only" if fam is None else fam.family_id

    def state(self) -> dict:
        out = {"n_rff": self.n_rff, "ls": self.ls, "seed": self.seed, "fams": []}
        for P, fam in self.fams.items():
            out["fams"].append({"P": list(P), "W": fam.params["W"], "b": fam.params["b"], "id": fam.family_id})
        return out

    @staticmethod
    def from_state(d: dict) -> "FeatureBank":
        fb = FeatureBank(int(d["n_rff"]), float(d["ls"]), int(d["seed"]))
        for f in d["fams"]:
            P = tuple(int(p) for p in f["P"])
            fam = fb.family(P)
            # parameters are persisted: check that the stored arrays are the ones in use (immutability)
            if not (np.array_equal(fam.params["W"], np.asarray(f["W"])) and np.array_equal(fam.params["b"],
                                                                                         np.asarray(f["b"]))):
                fam.params["W"] = np.array(f["W"], float)
                fam.params["b"] = np.array(f["b"], float)
            if fam.family_id != str(f["id"]):
                raise RuntimeError(f"feature family {P} content hash mismatch on load")
        return fb
