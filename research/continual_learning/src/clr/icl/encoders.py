"""Fixed (frozen, seed-regenerable) nonlinear encoders feeding an ICL layer.

`clr.analytic.FeatureMap` covers generic random features of the whole input. `ProductEncoder` is a compositional
encoder for inputs of the form [x, c] (c = task descriptor / context): z = [psi(x), vec(c (x) psi(x))], with psi a
fixed FeatureMap of x only. If the target is f(x, c) = sum_m c_m g_m(x) (clr.streams.compositional_nonlinear) or
y = x W_k with c = onehot(k) (clr.streams.mechanism_regression), the target is LINEAR in z up to the approximation
error of the g_m by span(psi): tasks that are incompatible in a generic feature space become (nearly) compatible —
the "contextual representation" route to restoring Assumption 1 (directive Part 4, Q7).
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..analytic import FeatureMap


class ProductEncoder:
    kind = "product"

    def __init__(self, x_dim: int, c_dim: int, base: FeatureMap, include_base: bool = True):
        if base.in_dim != x_dim:
            raise ValueError("base FeatureMap must act on the x part only")
        self.x_dim, self.c_dim, self.base, self.include_base = x_dim, c_dim, base, include_base
        self.in_dim = x_dim + c_dim
        self.out_dim = base.dim * (c_dim + (1 if include_base else 0))
        self.W = base.W                          # for parameter accounting (fixed random weights)

    @property
    def dim(self) -> int:
        return self.out_dim

    def __call__(self, inp: np.ndarray) -> np.ndarray:
        inp = np.asarray(inp, np.float64)
        x, c = inp[:, : self.x_dim], inp[:, self.x_dim:]
        p = self.base(x)
        prod = (c[:, :, None] * p[:, None, :]).reshape(len(inp), -1)
        return np.concatenate([p, prod], axis=1) if self.include_base else prod

    def config(self) -> dict:
        return {"kind": "product", "x_dim": self.x_dim, "c_dim": self.c_dim, "base": self.base.config(),
                "include_base": self.include_base, "sha": self.content_hash()}

    def content_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.base.content_hash().encode())
        h.update(repr((self.x_dim, self.c_dim, self.include_base)).encode())
        return h.hexdigest()[:16]

    @staticmethod
    def from_config(c: dict) -> "ProductEncoder":
        enc = ProductEncoder(c["x_dim"], c["c_dim"], FeatureMap.from_config(c["base"]), c["include_base"])
        if enc.content_hash() != c["sha"]:
            raise RuntimeError("encoder regenerated with a different content hash: refusing to load")
        return enc


def encoder_from_config(c: dict):
    return ProductEncoder.from_config(c) if c.get("kind") == "product" else FeatureMap.from_config(c)


def encoder_param_count(enc) -> int:
    W = getattr(enc, "W", None)
    if W is None:
        return 0
    b = getattr(enc, "b", None)
    if b is None and hasattr(enc, "base"):
        b = enc.base.b
    return int(W.size + (b.size if b is not None else 0))
