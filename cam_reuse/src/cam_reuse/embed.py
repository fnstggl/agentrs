"""Text embeddings from Ornith, shared by every CAM Reuse learner.

The embedding function is CAM Live's (``cam_live.nn.backbone.build_backbone(...).embed``: mean-pooled hidden-state
taps of Ornith-1.5-9B at depths 0.5 / 0.75 / 1.0, standardised; exactly what ``cam_live/scripts/lc_embed.py`` uses),
so CAM Reuse and CAM Live see the same pretrained representation of every text. Embeddings are cached on disk by
sha256 of the text; a learner that runs without the backbone resident (e.g. the numerical core on its own GPU)
reads the cache and fails loudly on a text that was never embedded.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

import cam_reuse  # noqa: F401  (cam_live on sys.path)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Optional[str | Path] = None, backend=None):
        self.path = Path(path) if path else None
        self.backend = backend                 # object with .embed(list[str]) -> Tensor [n, d]
        self.cache: Dict[str, torch.Tensor] = {}
        self.meta: Dict = {}
        if self.path and self.path.exists():
            d = torch.load(self.path, map_location="cpu", weights_only=False)
            self.cache, self.meta = d["cache"], d.get("meta", {})

    @property
    def dim(self) -> int:
        return int(next(iter(self.cache.values())).numel())

    def missing(self, texts: Iterable[str]) -> List[str]:
        seen, out = set(), []
        for t in texts:
            k = sha(t)
            if k not in self.cache and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    def ensure(self, texts: Sequence[str], batch: int = 32) -> int:
        todo = self.missing(texts)
        if todo and self.backend is None:
            raise KeyError(f"{len(todo)} texts have no cached embedding and no backbone is loaded, e.g. {todo[0]!r}")
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            with torch.no_grad():
                e = self.backend.embed(chunk)
            for t, v in zip(chunk, e):
                self.cache[sha(t)] = v.detach().to("cpu", torch.float16).clone()
        return len(todo)

    def get(self, texts: Sequence[str]) -> np.ndarray:
        self.ensure(texts)
        return torch.stack([self.cache[sha(t)] for t in texts]).float().numpy()

    def save(self, path: Optional[str | Path] = None) -> None:
        p = Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        torch.save({"cache": self.cache, "meta": self.meta}, tmp)
        os.replace(tmp, p)


def ornith_backbone(device: str = "cuda", config: Optional[str] = None):
    """Build CAM Live's Ornith backbone exactly as ``lc_embed.py`` does (LoRA at zero, frozen)."""
    from cam_live.config import CamLiveConfig
    from cam_live.nn.backbone import build_backbone
    from cam_live.nn.presets import NNConfig, resolve_core
    cfg_path = config or str(cam_reuse.REPO / "cam_live" / "configs" / "lc_cycle.yaml")
    cfg = CamLiveConfig.load(os.path.abspath(cfg_path))
    cfg.device = device
    cfg.backbone.embed_cache_items = 10 ** 7
    bb = build_backbone(cfg.backbone, NNConfig.from_cfg(cfg), resolve_core(cfg.core).d_model, torch.device(device),
                        cfg.seed)
    return bb, cfg


class HashBackend:
    """Deterministic pseudo-embeddings (sha-seeded Gaussian). TESTS ONLY: carries no semantics."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        out = []
        for t in texts:
            g = torch.Generator().manual_seed(int(sha(t)[:15], 16))
            out.append(torch.randn(self.dim, generator=g))
        return torch.stack(out)


class Projection:
    """A fixed linear map of the (standardised) Ornith embedding to a small vector: PCA fitted once on an unlabelled
    text inventory (no outcomes, no rewards). It keeps ARROW's reconstruction loss in the regime its constants were
    tuned for (DreamerV3 vector observations are low-dimensional) without changing the loss."""

    def __init__(self, mean: np.ndarray, basis: np.ndarray, scale: np.ndarray):
        self.mean, self.basis, self.scale = mean.astype(np.float32), basis.astype(np.float32), scale.astype(np.float32)

    @classmethod
    def fit(cls, X: np.ndarray, k: int) -> "Projection":
        mu = X.mean(0)
        U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
        k = min(k, Vt.shape[0])
        B = Vt[:k].T
        sc = (X - mu) @ B
        return cls(mu, B, sc.std(0) + 1e-6)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) @ self.basis) / self.scale

    @property
    def k(self) -> int:
        return self.basis.shape[1]

    def state(self) -> Dict[str, np.ndarray]:
        return {"mean": self.mean, "basis": self.basis, "scale": self.scale}

    @classmethod
    def from_state(cls, d: Dict[str, np.ndarray]) -> "Projection":
        return cls(np.asarray(d["mean"]), np.asarray(d["basis"]), np.asarray(d["scale"]))
