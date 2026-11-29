"""EU replay helpers: a backbone stand-in that serves the real Qwen3-4B embeddings from the cache written by
eu_embed.py (the experiential network, encoders and heads are the real full-size modules; nothing of the language
model is loaded), store copies, context cuts, metrics."""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn


class CachedBackbone(nn.Module):
    """``embed(texts)`` from {sha256(text): fp16 [d_sem]} exactly as ``_Backbone._cached`` returns them."""

    def __init__(self, path: str, device: str = "cuda"):
        super().__init__()
        d = torch.load(path, map_location="cpu", weights_only=False)
        self._cache = d["cache"]
        meta = d["meta"]
        self.d_sem, self.n_taps, self.d_latent = int(meta["d_sem"]), int(meta["n_taps"]), int(meta["d_latent"])
        self._info = dict(meta.get("info") or {})
        self._dev = torch.device(device)
        self.name, self.revision, self.n_frozen, self.pretrained = "qwen-cache", "", 0, True
        self.misses = 0

    @property
    def device(self) -> torch.device:
        return self._dev

    def embed(self, texts: Sequence[str], *, with_grad: bool = False) -> torch.Tensor:
        from cam_live.nn.backbone import _sha
        rows = []
        for t in texts:
            e = self._cache.get(_sha(t))
            if e is None:
                self.misses += 1
                e = torch.zeros(self.d_sem, dtype=torch.float16)
            rows.append(e)
        if not rows:
            return torch.zeros(0, self.d_sem, device=self._dev)
        return torch.stack(rows, 0).to(self._dev).to(torch.float32)

    def mark_adapters_updated(self) -> None:
        pass

    def sync_caches(self) -> bool:
        return False

    def frozen_parameters(self) -> List[nn.Parameter]:
        return []

    def adapter_parameters(self) -> List[nn.Parameter]:
        return []

    def lora_parameters(self) -> List[nn.Parameter]:
        return []

    def info(self) -> Dict[str, Any]:
        return dict(self._info, cached=True)


def build(cfg: Any, cache_path: str, device: str = "cuda") -> Any:
    from cam_live.nn.model import CamLiveModel
    bb = CachedBackbone(cache_path, device)
    model = CamLiveModel(cfg, backbone=bb)
    model.exp.tokenizer.freeze_semantic_projection = True               # F1 (configured default)
    return model


def open_store(path: str) -> Any:
    from cam_live.credit.replay import SqliteExperienceStore
    work = tempfile.mkdtemp(prefix="eu_store_")
    import atexit
    atexit.register(shutil.rmtree, work, True)          # the copy lives as long as the process
    for suffix in ("", "-wal"):
        if os.path.exists(path + suffix):
            shutil.copyfile(path + suffix, os.path.join(work, "experience.sqlite" + suffix))
    if os.path.isdir(path + ".blobs"):
        shutil.copytree(path + ".blobs", os.path.join(work, "experience.sqlite.blobs"))
    return SqliteExperienceStore(os.path.join(work, "experience.sqlite"), durable=False)


class Cut:
    """The model reads only the goal / tool items + the newest ``n`` other items of every context (n=None: full)."""

    def __init__(self, model: Any, n: Optional[int]):
        self.model, self.n = model, n

    def __enter__(self) -> "Cut":
        if self.n is not None:
            orig = self.orig = self.model.tokenize
            n = self.n

            def tokenize(contexts: Any, **kw: Any) -> Any:
                out = []
                for c in contexts:
                    c = list(c)
                    fixed = [it for it in c if it.kind in ("goal", "tool")]
                    rest = [it for it in c if it.kind not in ("goal", "tool")]
                    out.append(fixed + (rest[-n:] if n > 0 else []))
                return orig(out, **kw)
            self.model.tokenize = tokenize
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.n is not None:
            self.model.tokenize = self.orig


def auc(pairs: Sequence[tuple]) -> Optional[float]:
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return None
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(pos) * len(neg))


def nll_bin(pairs: Sequence[tuple]) -> Optional[float]:
    if not pairs:
        return None
    return sum(-math.log(min(max(p if y == 1 else 1 - p, 1e-6), 1.0)) for p, y in pairs) / len(pairs)


def brier(pairs: Sequence[tuple]) -> Optional[float]:
    if not pairs:
        return None
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def boot_auc_diff(a: Sequence[float], b: Sequence[float], y: Sequence[int], n: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """Paired bootstrap of AUC(a) - AUC(b) over records."""
    import random
    rng = random.Random(seed)
    idx = list(range(len(y)))
    d0 = (auc(list(zip(a, y))) or 0.5) - (auc(list(zip(b, y))) or 0.5)
    ds = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        aa = auc([(a[i], y[i]) for i in s])
        bb = auc([(b[i], y[i]) for i in s])
        if aa is not None and bb is not None:
            ds.append(aa - bb)
    ds.sort()
    if not ds:                                   # one class only (small held-out units): no AUC, no interval
        return {"diff": float("nan"), "ci95": [float("nan"), float("nan")], "n": len(y)}
    lo, hi = ds[int(0.025 * len(ds))], ds[max(0, int(0.975 * len(ds)) - 1)]
    return {"diff": d0, "ci95": [lo, hi], "n": len(y)}


class Shuffle:
    """The model reads every context with its non-fixed items in a seeded random order (times re-sorted, so the
    sequence still looks causal): the history's content is there, its order and its pairing with time are not."""

    def __init__(self, model: Any, on: bool, seed: int = 0):
        self.model, self.on, self.seed = model, on, seed

    def __enter__(self) -> "Shuffle":
        if self.on:
            import dataclasses as _dc
            import random as _r
            import zlib
            orig = self.orig = self.model.tokenize
            seed = self.seed

            def tokenize(contexts: Any, **kw: Any) -> Any:
                out = []
                for c in contexts:
                    c = list(c)
                    fixed = [it for it in c if it.kind in ("goal", "tool")]
                    rest = [it for it in c if it.kind not in ("goal", "tool")]
                    times = sorted(it.ts for it in rest)
                    rng = _r.Random(zlib.crc32(("%d|%d|" % (seed, len(rest)) + "|".join(it.ref for it in rest[-3:])).encode()))
                    perm = list(rest)
                    rng.shuffle(perm)
                    out.append(fixed + [_dc.replace(it, ts=t) for it, t in zip(perm, times)])
                return orig(out, **kw)
            self.model.tokenize = tokenize
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.on:
            self.model.tokenize = self.orig


def load_cfg():
    """CamLiveConfig.load() plus the overrides in EU_SET ("key=value;key=value", eval.oe_runner syntax), e.g. the
    Ornith backbone: EU_SET='backbone.name=ornith-ai/Ornith-1.5-9B;backbone.loader=qwen3_5;...'."""
    import os
    from cam_live.config import CamLiveConfig
    from cam_live.eval.oe_runner import apply_overrides
    cfg = CamLiveConfig.load()
    sets = [x for x in os.environ.get("EU_SET", "").split(";") if x.strip()]
    if sets:
        apply_overrides(cfg, sets)
    return cfg
