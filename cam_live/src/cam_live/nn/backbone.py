"""cam_live.nn.backbone — the pretrained semantic backbone, its LoRA adapters and the latent bridge (spec 1.2, 1.4).

Two implementations with one interface:

* :class:`SemanticBackbone` — a Hugging Face causal LM (default ``Qwen/Qwen3-4B`` at the pinned local snapshot),
  frozen, bf16 on GPU.
* :class:`TinyBackbone` (``name="tiny"``) — a small *random* causal transformer LM with a deterministic word-hash
  tokenizer, CPU, for mathematical and gradient-path tests only. It has no pretrained knowledge and is never
  reported as the backbone.

Shared machinery (:class:`_Backbone`):

* **LoRA** (:class:`LoRALinear`) on the configured attention projections of the configured layers. The adapter
  weights are kept in float32 (a bf16 master weight would round small optimizer steps away) and cast in the forward.
* **Semantic embedding**: masked mean of the hidden states at several depths (``tap_layers``), concatenated and
  standardised per dimension with statistics of a fixed neutral calibration corpus (mid-layer LM states carry a few
  huge dimensions shared by every text). A text's embedding does not depend on the other texts of a call (fixed
  forward shapes per length bucket). Results are cached by text hash; ``with_grad=True`` returns the same values with
  a graph into the adapters; the caches are invalidated whenever the content of a tensor they depend on changes
  (checked on every call, so also after writes through ``.data``).
* **Latent bridge** (:class:`LatentBridge`): CAM's belief ``b`` is mapped to ``bridge_tokens`` virtual prefix
  tokens that every sequence position reads through cross-attention added to the residual stream of several decoder
  layers. The cross-attention output projection is zero-initialised, so the bridge is an *exact* no-op at
  initialisation yet receives gradient immediately. (Virtual tokens placed literally in the sequence cannot be an
  exact no-op: even an all-zero embedding takes softmax attention mass from the real tokens; and a text-initialised
  prefix leaked into generated strings in an earlier system.)
* ``generate`` (sampling with a KV cache, per-call generator) and ``generation_logprob`` (differentiable w.r.t. the
  adapters, the bridge and the latent), gradient checkpointing for the adapter path.
* **Two-device pipeline** (``BackboneConfig.devices``, 2026-11-30): a pretrained backbone's decoder layers from
  ``split_layer`` on (and its final norm) run on a second device, with their LoRA adapters and caches; embeddings,
  output layer, bridge, taps and every returned tensor stay on the first (``device``). Hidden states cross once per
  forward, the bridge's residual is computed on its own device and the float32 output layer on the head's. Measured
  on Ornith-1.5-9B over two RTX 3090s: logits, embeddings, generations and gradients bitwise equal to one device.

Provenance: the loading pattern and the calibration idea follow
``superlearner/cam_unified/semantic/encoder.py`` (commit 3968583); the gated cross-attention idea follows
``cam_unified/semantic/decoder_xattn.py``. Rewritten here; nothing is imported from those packages.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import inspect
import math
import os
import re
import time
import weakref
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as Fn
import torch.utils.checkpoint as torch_checkpoint
from torch import Tensor, nn

from ..config import BackboneConfig
from .core import CrossAttention, RMSNorm
from .presets import NNConfig


def serialize_autotuner_runs(cls: Any) -> bool:
    """Make ``cls.run`` (Triton's ``Autotuner.run``) exclusive per autotuner instance; returns whether it patched.

    ``Autotuner.run`` keeps the call's arguments in ``self.nargs`` from its start to its end and benchmarks a new input
    shape in between. PyTorch's autograd engine runs backward work on one thread per CUDA device, so with the backbone
    on two GPUs (``devices``) the DeltaNet layers' backward kernels (fla's ``l2norm_bwd``) ran the same autotuner from
    both device threads; one finished and set ``nargs`` to None while the other benchmarked (live run 8, 2026-12-01:
    "TypeError: 'NoneType' object is not a mapping" in ``autotuner._bench``, every few slow learning steps). A lock per
    instance: different kernels still run concurrently; the same one waits at most for a benchmark."""
    import threading
    if getattr(cls, "_cam_serialized", False):
        return False
    orig = cls.run
    guard = threading.Lock()

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        lk = self.__dict__.get("_cam_run_lock")
        if lk is None:
            with guard:
                lk = self.__dict__.setdefault("_cam_run_lock", threading.RLock())
        with lk:
            return orig(self, *args, **kwargs)
    run.__wrapped__ = orig  # type: ignore[attr-defined]
    cls.run = run
    cls._cam_serialized = True
    return True


def _serialize_triton_autotuners() -> None:
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:  # noqa: BLE001 - no Triton (CPU-only installs): nothing to serialize
        return
    serialize_autotuner_runs(Autotuner)

#: fixed, neutral calibration corpus for the per-dimension standardisation of pooled hidden states
CALIBRATION_TEXTS: Tuple[str, ...] = (
    "seconds", "milliseconds", "days", "count", "fraction", "percent", "bytes", "kilograms", "requests per second",
    "42", "-3.5", "1e9", "0", "yes", "no", "true", "false", "null",
    "The request finished without errors.", "The page did not load.", "A file was written to disk.",
    "def add(a, b):\n    return a + b\n", "import numpy as np\nprint(np.arange(3).sum())",
    "SELECT name FROM users WHERE id = 3;", "for (let i = 0; i < n; i++) { total += x[i]; }",
    '{"ok": true, "result": {"value": 1200}}', '{"error": "timeout", "after_ms": 2000}',
    "<html><body><p>Hello</p></body></html>", "<button id=\"submit\" disabled>Send</button>",
    "Traceback (most recent call last):", "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
    "HTTP 404 Not Found", "HTTP 200 OK", "permission denied", "connection reset by peer",
    "a person", "an organisation", "a document", "a repository", "a web page", "a table with three columns",
    "the temperature rose sharply during the afternoon", "the river is wider than the road",
    "seven is a prime number", "the quick brown fox jumps over the lazy dog",
    "click the element with the given reference", "type text into the field", "read the file and return its text",
    "wait for the given number of seconds", "open the address in a new tab",
    "accessibility tree: button 'Next' enabled", "link: Documentation", "heading: Settings", "input: search",
    "objective: reach the stated target within the time limit", "measurement after two days",
    "Zur Lieferung bitte bis Freitag bestaetigen.", "La bibliotheque ouvre a neuf heures.", "数据库连接失败",
    "x = 3 * y + 2", "the integral of x squared is x cubed over three", "[1, 2, 3, 5, 8, 13]",
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# float32 output layer: logits and token log-probabilities from float32 hidden states, whatever the weight dtype
# --------------------------------------------------------------------------------------------------------------------
_HEAD_CHUNK = 32768          # vocabulary rows per chunk (bounds the temporary memory of a call)


@contextlib.contextmanager
def full_precision_matmul() -> Iterator[None]:
    """float32 matmuls in true float32 (no TF32) and reduced-precision GEMM reductions off, for the duration."""
    m = torch.backends.cuda.matmul
    prev = (m.allow_tf32, m.allow_bf16_reduced_precision_reduction, m.allow_fp16_reduced_precision_reduction)
    m.allow_tf32, m.allow_bf16_reduced_precision_reduction, m.allow_fp16_reduced_precision_reduction = False, False, False
    try:
        yield
    finally:
        m.allow_tf32, m.allow_bf16_reduced_precision_reduction, m.allow_fp16_reduced_precision_reduction = prev


def _mm_t(a: Tensor, w: Tensor) -> Tensor:
    """float32 ``a [P, H] @ w [V, H]^T`` for float32 ``a``. A bf16 / fp16 weight (exact in its own dtype) is used
    as stored: ``a`` is split into two half-precision terms (16 significant bits) and each product accumulates and
    is returned in float32 (no float32 copy of the weight); otherwise a plain float32 matmul."""
    if w.dtype in (torch.bfloat16, torch.float16) and w.is_cuda:
        hi = a.to(w.dtype)
        lo = (a - hi.to(torch.float32)).to(w.dtype)
        return torch.mm(hi, w.t(), out_dtype=torch.float32) + torch.mm(lo, w.t(), out_dtype=torch.float32)
    return a @ w.to(torch.float32).t()


def _chunk_logits(h: Tensor, w: Tensor, bias: Optional[Tensor], i: int, j: int) -> Tensor:
    out = _mm_t(h, w[i:j])
    return out if bias is None else out + bias[i:j].to(torch.float32)


class _HeadLogits(torch.autograd.Function):
    """float32 logits [P, V] = h [P, H] @ W^T (+ bias); gradient w.r.t. ``h`` only (the head is frozen)."""

    @staticmethod
    def forward(ctx: Any, h: Tensor, w: Tensor, bias: Optional[Tensor]) -> Tensor:   # type: ignore[override]
        ctx.save_for_backward(w)
        with full_precision_matmul():
            return torch.cat([_chunk_logits(h, w, bias, i, i + _HEAD_CHUNK) for i in range(0, w.shape[0], _HEAD_CHUNK)], 1)

    @staticmethod
    def backward(ctx: Any, g: Tensor) -> Tuple[Optional[Tensor], None, None]:  # type: ignore[override]
        (w,) = ctx.saved_tensors
        gh = torch.zeros(g.shape[0], w.shape[1], dtype=torch.float32, device=g.device)
        with full_precision_matmul():
            for i in range(0, w.shape[0], _HEAD_CHUNK):
                gh = gh + g[:, i:i + _HEAD_CHUNK].to(torch.float32) @ w[i:i + _HEAD_CHUNK].to(torch.float32)
        return gh, None, None


class _TokenLogprob(torch.autograd.Function):
    """log softmax(h W^T + bias)[target] [P] in float32 without materialising [P, V] logits (online log-sum-exp
    over vocabulary chunks); the backward recomputes each chunk. Gradient w.r.t. ``h`` only."""

    @staticmethod
    def forward(ctx: Any, h: Tensor, w: Tensor, bias: Optional[Tensor], tgt: Tensor) -> Tensor:   # type: ignore[override]
        P = h.shape[0]
        m = torch.full((P,), -math.inf, dtype=torch.float32, device=h.device)
        ssum = torch.zeros(P, dtype=torch.float32, device=h.device)
        tl = torch.zeros(P, dtype=torch.float32, device=h.device)
        ar = torch.arange(P, device=h.device)
        with full_precision_matmul():
            for i in range(0, w.shape[0], _HEAD_CHUNK):
                lc = _chunk_logits(h, w, bias, i, i + _HEAD_CHUNK)
                mn = torch.maximum(m, lc.max(1).values)
                ssum = ssum * torch.exp(m - mn) + torch.exp(lc - mn[:, None]).sum(1)
                m = mn
                inside = (tgt >= i) & (tgt < i + lc.shape[1])
                tl = torch.where(inside, lc[ar, (tgt - i).clamp(0, lc.shape[1] - 1)], tl)
        lse = m + torch.log(ssum)
        ctx.save_for_backward(h, w, tgt, lse)
        ctx.bias = bias
        return tl - lse

    @staticmethod
    def backward(ctx: Any, g: Tensor) -> Tuple[Optional[Tensor], None, None, None]:  # type: ignore[override]
        h, w, tgt, lse = ctx.saved_tensors
        gh = torch.zeros_like(h, dtype=torch.float32)
        ar = torch.arange(h.shape[0], device=h.device)
        with full_precision_matmul():
            for i in range(0, w.shape[0], _HEAD_CHUNK):
                lc = _chunk_logits(h, w, ctx.bias, i, i + _HEAD_CHUNK)
                coef = -torch.exp(lc - lse[:, None]) * g[:, None]
                inside = (tgt >= i) & (tgt < i + lc.shape[1])
                coef[ar[inside], tgt[inside] - i] += g[inside]
                gh = gh + coef @ w[i:i + lc.shape[1]].to(torch.float32)
        return gh, None, None, None


class LoRALinear(nn.Module):
    """``base(x) + (alpha / r) * B(A(x))`` with a frozen ``base``. A is float32, uniform(-1/sqrt(in), 1/sqrt(in));
    B is float32 zeros (the adapter starts as an exact no-op)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: Optional[torch.Generator] = None):
        super().__init__()
        self.base = base
        self.rank, self.scale = int(rank), float(alpha) / float(rank)
        dev = base.weight.device
        bound = 1.0 / math.sqrt(base.in_features)
        a = (torch.rand(rank, base.in_features, generator=generator) * 2.0 - 1.0) * bound
        self.lora_A = nn.Parameter(a.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

        self._cast_key: Any = None
        self._cast: Tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    def invalidate(self) -> None:
        """Drop the cached dtype-cast adapter weights (the owning backbone calls this when the adapter content
        changed in any way, also through ``.data``, which no version counter sees)."""
        self._cast_key, self._cast = None, (None, None)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        A, B = self.lora_A, self.lora_B
        if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
            return out + self.scale * Fn.linear(Fn.linear(x, A.to(x.dtype)), B.to(x.dtype))
        # inference: reuse the dtype-cast weights until an adapter tensor changes (identity, storage and version
        # are all part of the key, so functional parameter substitution is seen too; writes that bypass the version
        # counter are caught by the backbone's content check, which calls invalidate()); skip an all-zero adapter
        key = (id(A), A.data_ptr(), A._version, id(B), B.data_ptr(), B._version, x.dtype, x.device)
        if key != self._cast_key:
            zero = not bool(B.detach().any())
            self._cast = (None, None) if zero else (A.detach().to(x.device, x.dtype), B.detach().to(x.device, x.dtype))
            self._cast_key = key
        a, b = self._cast
        if a is None:
            return out
        return out + self.scale * Fn.linear(Fn.linear(x, a), b)


class LatentBridge(nn.Module):
    """belief ``b`` [n, d_latent] -> ``n_tokens`` virtual prefix tokens [n, K, d_x], read by cross-attention from the
    residual stream of the hooked decoder layers. ``xattn[i].out`` is zero-initialised: exact no-op at init."""

    def __init__(self, d_latent: int, hidden: int, n_hooked: int, n_tokens: int, d_x: int, n_heads: int):
        super().__init__()
        self.n_tokens, self.d_x = n_tokens, d_x
        self.in_norm = RMSNorm(d_latent, affine=False)
        self.to_mem = nn.Linear(d_latent, n_tokens * d_x)
        self.pos = nn.Parameter(torch.randn(n_tokens, d_x) * 0.5)
        self.mem_norm = RMSNorm(d_x)
        self.xattn = nn.ModuleList(CrossAttention(hidden, d_x, d_x, n_heads) for _ in range(n_hooked))
        for x in self.xattn:
            nn.init.normal_(x.q.weight, std=1.0 / math.sqrt(hidden))
            nn.init.zeros_(x.out.weight)
        #: per-dimension statistics of the hooked layers' hidden states on the calibration corpus. LM hidden states
        #: carry a few huge dimensions shared by every token: queries are standardised per dimension, and the
        #: injected residual is scaled by the *typical* per-dimension spread (median), not the outlier-dominated RMS.
        self.register_buffer("h_mu", torch.zeros(n_hooked, hidden))
        self.register_buffer("h_sd", torch.ones(n_hooked, hidden))
        self.register_buffer("h_scale", torch.ones(n_hooked))

    def memory(self, latent: Tensor) -> Tensor:
        m = self.to_mem(self.in_norm(latent.to(self.pos.dtype))).view(-1, self.n_tokens, self.d_x)
        return self.mem_norm(m + self.pos)

    def delta(self, slot: int, h: Tensor, mem: Tensor) -> Tensor:
        hq = (h.to(mem.dtype) - self.h_mu[slot]) / self.h_sd[slot]
        return (self.h_scale[slot] * self.xattn[slot](hq, mem)).to(h.dtype)


# --------------------------------------------------------------------------------------------------------------------
# Pipeline placement of a pretrained LM over two devices (BackboneConfig.devices)
# --------------------------------------------------------------------------------------------------------------------
class DeferredEmbedGrad:
    """The (texts, leaf) pairs ``embed(with_grad=True)`` handed out inside ``_Backbone.deferred_embedding_grad``."""

    def __init__(self) -> None:
        self.leaves: List[Tuple[List[str], Tensor]] = []

    def mark(self) -> int:
        return len(self.leaves)

    def since(self, mark: int) -> List[Tuple[List[str], Tensor]]:
        return self.leaves[mark:]


class _DeviceMemo:
    """Copies of constant (no-grad) tensors on another device, reused while their source lives unchanged: the masks,
    position embeddings and position ids that one decoder forward passes to every layer are copied once per device,
    not once per layer (a padded long prompt's attention mask is L x L)."""

    def __init__(self) -> None:
        self._d: Dict[Tuple[int, str], Tuple[Any, int, int, Tensor]] = {}

    def to(self, t: Tensor, dev: torch.device) -> Tensor:
        if t.device == dev or t.requires_grad:
            return t.to(dev)
        key = (id(t), str(dev))
        try:
            ver = t._version
        except RuntimeError:                              # inference tensors track no version: not memoised
            return t.to(dev)
        hit = self._d.get(key)
        if hit is not None and hit[0]() is t and hit[1] == t.data_ptr() and hit[2] == ver:
            return hit[3]
        out = t.to(dev)
        try:
            ref = weakref.ref(t, lambda _r, k=key, d=self._d: d.pop(k, None))
        except TypeError:
            return out
        self._d[key] = (ref, t.data_ptr(), ver, out)
        return out


def _to_device(x: Any, dev: torch.device, memo: Optional[_DeviceMemo] = None) -> Any:
    """``x`` with every tensor in it (recursively in tuples, lists and dicts) on ``dev``; anything else - a cache
    object, flags - unchanged."""
    if isinstance(x, Tensor):
        if x.device == dev:
            return x
        return memo.to(x, dev) if memo is not None else x.to(dev)
    if isinstance(x, tuple):
        vals = [_to_device(v, dev, memo) for v in x]
        return type(x)(*vals) if hasattr(x, "_fields") else tuple(vals)        # a namedtuple keeps its type
    if isinstance(x, list):
        return [_to_device(v, dev, memo) for v in x]
    if isinstance(x, dict):
        out = {k: _to_device(v, dev, memo) for k, v in x.items()}
        if type(x) is dict:
            return out
        try:
            return type(x)(out)
        except Exception:                                                     # noqa: BLE001 - a plain dict will do
            return out
    return x


def _run_on(module: nn.Module, dev: torch.device, memo: _DeviceMemo) -> None:
    """Let ``module`` (already on ``dev``) take inputs from any device: every tensor argument is moved to ``dev`` and
    the forward runs with ``dev`` as the current CUDA device (Triton / fla kernels launch on the current device); the
    outputs stay on ``dev``. The class's own forward runs (transformers' gradient checkpointing included: its replay
    receives the moved inputs); module hooks stay outside, as nn.Module calls them."""
    inner = module.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        args, kwargs = _to_device(args, dev, memo), _to_device(kwargs, dev, memo)
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            return inner(*args, **kwargs)
    module.forward = forward                         # an instance attribute: what nn.Module.__call__ calls


def _unique_bytes(mods: Sequence[nn.Module], seen: set) -> int:
    """Bytes of the parameters and buffers of ``mods`` not in ``seen`` (ids; updated: tied weights count once)."""
    n = 0
    for m in mods:
        for t in list(m.parameters()) + list(m.buffers()):
            if id(t) not in seen:
                seen.add(id(t))
                n += t.numel() * t.element_size()
    return n


def auto_split_layer(layer_bytes: Sequence[int], first_bytes: int, last_bytes: int) -> int:
    """The first layer on the second device that makes the weight bytes of the two devices most nearly equal, at
    least one layer on each: ``first_bytes`` (embeddings, output layer) are on the first device, ``last_bytes`` (the
    final norm) on the second. Ties go to the earlier split."""
    n = len(layer_bytes)
    if n < 2:
        raise ValueError("a pipeline split needs at least two decoder layers")
    total = sum(layer_bytes)
    best, best_s, head = None, 1, 0
    for s in range(1, n):
        head += layer_bytes[s - 1]
        gap = abs((first_bytes + head) - (last_bytes + total - head))
        if best is None or gap < best:
            best, best_s = gap, s
    return best_s


def _move_except(mod: nn.Module, dev: torch.device, skip: set) -> None:
    """``mod.to(dev)`` except the submodules whose ids are in ``skip`` (placed elsewhere)."""
    if id(mod) in skip:
        return
    if not any(id(m) in skip for m in mod.modules()):
        mod.to(dev)
        return
    mod._apply(lambda t: t.to(dev), recurse=False)
    for child in mod.children():
        _move_except(child, dev, skip)


def resolve_devices(spec: Sequence[Any]) -> List[torch.device]:
    """``BackboneConfig.devices`` as devices: [] (one device, the model's), [d] or [first, second]."""
    out = []
    for d in spec:
        d = torch.device(d)
        if d.type == "cuda" and d.index is None:
            d = torch.device("cuda", torch.cuda.current_device())
        out.append(d)
    if len(out) > 2:
        raise ValueError(f"backbone.devices: at most two devices (a two-stage pipeline), got {list(spec)}")
    if len(out) == 2 and out[0] == out[1]:
        raise ValueError(f"backbone.devices names one device twice: {list(spec)}")
    return out


# --------------------------------------------------------------------------------------------------------------------
# The tiny random LM (tests only)
# --------------------------------------------------------------------------------------------------------------------
class _TinyAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.h = n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: Tensor, neg_mask: Tensor) -> Tensor:
        B, T, D = x.shape
        sp = lambda t: t.view(B, T, self.h, D // self.h).transpose(1, 2)
        att = sp(self.q_proj(x)) @ sp(self.k_proj(x)).transpose(-1, -2) / math.sqrt(D // self.h) + neg_mask
        return self.o_proj((torch.softmax(att, -1) @ sp(self.v_proj(x))).transpose(1, 2).reshape(B, T, D))


class _TinyLayer(nn.Module):
    gradient_checkpointing = False

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        self.self_attn = _TinyAttention(d, n_heads)
        self.post_attention_layernorm = RMSNorm(d)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def _block(self, h: Tensor, neg_mask: Tensor) -> Tensor:
        h = h + self.self_attn(self.input_layernorm(h), neg_mask)
        return h + self.down(Fn.silu(self.up(self.post_attention_layernorm(h))))

    def forward(self, h: Tensor, neg_mask: Tensor) -> Tensor:
        # like transformers' GradientCheckpointingLayer: forward is checkpointed, module hooks stay outside
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch_checkpoint.checkpoint(self._block, h, neg_mask, use_reentrant=False)
        return self._block(h, neg_mask)


class TinyLM(nn.Module):
    """Small bias-free pre-norm causal transformer with tied output embedding and sinusoidal positions."""

    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int = 4, seed: int = 0):
        super().__init__()
        self.vocab, self.d = vocab, d
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(_TinyLayer(d, n_heads) for _ in range(n_layers))
        self.norm = RMSNorm(d)
        g = torch.Generator().manual_seed(7919 + int(seed))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() >= 2:
                    std = 1.0 if name == "embed_tokens.weight" else 1.0 / math.sqrt(p.shape[1])
                    p.copy_(torch.randn(p.shape, generator=g) * std)

    def positions(self, attn: Tensor) -> Tensor:
        pos = (attn.long().cumsum(1) - 1).clamp_min(0).to(torch.float32).unsqueeze(-1)
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.d, 2, device=attn.device, dtype=torch.float32) / self.d))
        return torch.cat([torch.sin(pos * inv), torch.cos(pos * inv)], -1)

    def forward(self, ids: Tensor, attn: Tensor) -> Tensor:
        n, L = ids.shape
        h = self.embed_tokens(ids) + self.positions(attn)
        ar = torch.arange(L, device=ids.device)
        ok = (ar[None, :] <= ar[:, None])[None] & (attn.bool()[:, None, :] | torch.eye(L, dtype=torch.bool,
                                                                                         device=ids.device)[None])
        neg = torch.zeros(n, 1, L, L, device=ids.device).masked_fill(~ok[:, None], float("-inf"))
        for layer in self.layers:
            h = layer(h, neg)
        return self.norm(h)

    def logits(self, h: Tensor) -> Tensor:
        return Fn.linear(h, self.embed_tokens.weight) / math.sqrt(self.d)


# --------------------------------------------------------------------------------------------------------------------
# Shared backbone machinery
# --------------------------------------------------------------------------------------------------------------------
class _Backbone(nn.Module):
    name: str
    revision: str
    pretrained: bool
    hidden: int
    n_layers: int

    def __init__(self, cfg: BackboneConfig, nn_cfg: NNConfig, d_latent: int):
        super().__init__()
        # every backbone (Qwen35Backbone calls this constructor directly, not SemanticBackbone's): backward on several
        # devices runs Triton kernels from several threads (serialize_autotuner_runs)
        _serialize_triton_autotuners()
        self.cfg, self.nn_cfg, self.d_latent = cfg, nn_cfg, int(d_latent)
        self.stats: Dict[str, float] = {"cache_hits": 0, "cache_misses": 0, "embedded_texts": 0,
                                        "embedded_tokens": 0, "embed_s": 0.0, "truncated_tokens": 0,
                                        "generated_tokens": 0, "generate_s": 0.0, "load_s": 0.0,
                                        "cache_invalidations": 0, "cache_restores": 0,
                                        # adapter-gradient work (ACCEL): texts / tokens through a with-grad forward,
                                        # backward passes (VJPs) through the embedding path, log-probability tokens
                                        "grad_texts": 0, "grad_tokens": 0, "deferred_texts": 0, "vjp_passes": 0,
                                        "vjp_texts": 0, "vjp_tokens": 0, "vjp_s": 0.0, "logprob_calls": 0,
                                        "logprob_tokens": 0}
        self._cache: "OrderedDict[str, Tensor]" = OrderedDict()
        #: ACCEL: inside :meth:`deferred_embedding_grad`, ``embed(with_grad=True)`` hands out leaves (see there)
        self._deferred: Optional["DeferredEmbedGrad"] = None
        self._mem: Optional[Tensor] = None
        self._capture: Optional[Dict[int, Tensor]] = None
        #: MM Stage 2: rotary position offset of the sequence being decoded after a multimodal prefill (None = text)
        self._pos_delta: Optional[int] = None
        self.adapter_version = 0
        #: the two-device pipeline (``BackboneConfig.devices``): devices, split layer, weight bytes per device; None
        #: on one device
        self.shard: Optional[Dict[str, Any]] = None

    # The two backbones implement: _lm_module, _layer_list, _encode, _decode, _forward_hidden (final hidden
    # states; layer hooks fire), _step (one cached decoding step -> last-position logits) and _logits.

    # ---- construction ------------------------------------------------------------------------------------------------
    def _finish_init(self, seed: int = 0) -> None:
        cfg, nn_cfg = self.cfg, self.nn_cfg
        lm = self._lm_module()
        for p in lm.parameters():
            p.requires_grad_(False)
        lm.eval()
        self.n_frozen = sum(p.numel() for p in lm.parameters())
        layers = self._layer_list()
        # LoRA
        if cfg.lora_layers == "all":
            lora_ids = list(range(self.n_layers))
        else:
            a, b = cfg.lora_layers.split(":")
            lora_ids = list(range(self.n_layers))[int(a) if a else None: int(b) if b else None]
        g = torch.Generator().manual_seed(104729 + int(seed))
        self.lora_modules: List[LoRALinear] = []
        if cfg.lora_rank > 0:
            for i in lora_ids:
                for target in cfg.lora_targets:
                    parent = layers[i].self_attn
                    base = getattr(parent, target, None)
                    if not isinstance(base, nn.Linear):
                        raise ValueError(f"LoRA target {target!r} is not a linear projection of the attention block")
                    wrapped = LoRALinear(base, cfg.lora_rank, cfg.lora_alpha, g)
                    setattr(parent, target, wrapped)
                    self.lora_modules.append(wrapped)
        self._lora_params: List[nn.Parameter] = [p for m in self.lora_modules for p in (m.lora_A, m.lora_B)]
        self._adapter_snapshot: Optional[Tuple[Tensor, ...]] = None
        # taps and bridge
        self.tap_ids = [max(0, min(self.n_layers - 1, int(round(f * self.n_layers)) - 1)) for f in cfg.tap_layers]
        self.n_taps = len(self.tap_ids)
        self.d_sem = self.n_taps * self.hidden
        n_hook = max(1, min(nn_cfg.bridge_layers, self.n_layers))
        self.bridge_ids = sorted({int(round(x)) for x in torch.linspace(0, self.n_layers - 1, n_hook).tolist()})
        d_x = max(nn_cfg.bridge_heads, min(nn_cfg.bridge_dim, self.hidden) // nn_cfg.bridge_heads * nn_cfg.bridge_heads)
        with torch.random.fork_rng(devices=[]):                 # deterministic init, global RNG untouched
            torch.manual_seed(15_485_863 + int(seed))
            bridge = LatentBridge(self.d_latent, self.hidden, len(self.bridge_ids), max(1, cfg.bridge_tokens), d_x,
                                  nn_cfg.bridge_heads)
        self.bridge = bridge.to(self.device)
        self._bridge_slot = {i: s for s, i in enumerate(self.bridge_ids)}
        for i in sorted(set(self.tap_ids) | set(self.bridge_ids)):
            layers[i].register_forward_hook(functools.partial(self._layer_hook, i))
        if cfg.grad_checkpoint:
            self._enable_checkpointing()
        self.register_buffer("cal_mu", torch.zeros(self.d_sem, device=self.device))
        self.register_buffer("cal_sd", torch.ones(self.d_sem, device=self.device))
        self._calibrate()

    def _enable_checkpointing(self) -> None:
        for layer in self._layer_list():
            layer.gradient_checkpointing = True

    @property
    def device(self) -> torch.device:
        return next(self._lm_module().parameters()).device

    @property
    def devices(self) -> List[torch.device]:
        """Every device the decoder runs on: ``[device]``, or the pipeline's first and second device (read from
        where the weights are, so it follows an offload to host memory)."""
        out = [self.device]
        if self.shard is not None:
            d = next(self._layer_list()[-1].parameters()).device
            if d != out[0]:
                out.append(d)
        return out

    def _synchronize(self) -> None:
        """Wait for every device of the backbone (timings)."""
        for d in self.devices:
            if d.type == "cuda":
                torch.cuda.synchronize(d)

    def train(self, mode: bool = True) -> "_Backbone":
        super().train(mode)
        self._lm_module().eval()         # the frozen LM leaves eval mode only transiently, for checkpointing
        return self

    # ---- parameters ----------------------------------------------------------------------------------------------------
    def adapter_parameters(self) -> List[nn.Parameter]:
        return list(self._lora_params) + list(self.bridge.parameters())

    def lora_parameters(self) -> List[nn.Parameter]:
        return list(self._lora_params)

    def frozen_parameters(self) -> List[nn.Parameter]:
        own = {id(p) for p in self._lora_params}
        return [p for p in self._lm_module().parameters() if id(p) not in own]

    def _cache_inputs(self) -> List[Tensor]:
        """Every tensor the caches depend on: LoRA weights (embedding cache and the inference-path cast cache) and
        the calibration statistics the cached embeddings are standardised with."""
        cal = [self.cal_mu, self.cal_sd] if hasattr(self, "cal_mu") else []
        return list(self._lora_params) + cal

    def _adapter_content(self) -> Tuple[Tensor, ...]:
        """The cache inputs' content: one float32 vector per device they live on (two with a pipeline split; no
        copy between devices)."""
        with torch.no_grad():
            by: Dict[torch.device, List[Tensor]] = {}
            for t in self._cache_inputs():
                by.setdefault(t.device, []).append(t.detach().reshape(-1).to(torch.float32))
            return tuple(torch.cat(v) for v in by.values())

    def sync_caches(self) -> bool:
        """Invalidate the caches if any tensor they depend on changed since the last check — by content, so an
        optimizer step, an in-place op, ``load_state_dict`` and a write through ``.data`` (which bumps no version
        counter) are all seen. Runs at the start of every embedding / generation / log-probability call (one
        concatenation and comparison of the ~12 M adapter numbers, ~1 ms on the GPU). Returns True if it
        invalidated."""
        cur = self._adapter_content()
        snap = self._adapter_snapshot
        if snap is not None and len(snap) == len(cur) and all(
                a.shape == b.shape and a.device == b.device and torch.equal(a, b) for a, b in zip(snap, cur)):
            return False
        self._invalidate()
        self._adapter_snapshot = cur
        return True

    def _invalidate(self) -> None:
        # a new dict rather than clear(): a snapshot taken by cache_state() keeps the entries it refers to
        self._cache = OrderedDict()
        for m in self.lora_modules:
            m.invalidate()
        self.adapter_version += 1
        self.stats["cache_invalidations"] += 1

    def mark_adapters_updated(self) -> None:
        """Drop every cache that depends on the adapters (embeddings and the LoRA inference casts). Not required for
        correctness — every call checks the adapter content itself (:meth:`sync_caches`) — but cheap."""
        self._invalidate()
        self._adapter_snapshot = self._adapter_content()

    def cache_state(self) -> Dict[str, Any]:
        """A handle on the current embedding cache and the adapter content it was computed from (ACCEL). After an
        adapter step that is undone exactly (the slow guard's revert), :meth:`restore_cache_state` brings the entries
        back instead of re-embedding every text with the restored weights. No copy: :meth:`_invalidate` replaces the
        dict rather than clearing it."""
        self.sync_caches()
        return {"cache": self._cache, "snapshot": self._adapter_snapshot}

    def restore_cache_state(self, state: Optional[Dict[str, Any]]) -> bool:
        """Reinstate a :meth:`cache_state` handle iff every tensor the cache depends on (LoRA weights, calibration
        statistics) is bitwise what it was when the handle was taken - the cached embeddings are then exactly what
        recomputing them would give (each is a function of its text and those tensors alone, :meth:`_pooled`).
        Otherwise the caches are invalidated as usual. Returns True when restored."""
        snap = None if state is None else state.get("snapshot")
        cur = self._adapter_content()
        same = snap is not None and len(snap) == len(cur) and all(
            a.shape == b.shape and a.device == b.device and torch.equal(a, b) for a, b in zip(snap, cur))
        self._invalidate()                         # LoRA inference casts are rebuilt in any case (cheap)
        self._adapter_snapshot = cur
        if same:
            self._cache = state["cache"]
            self.stats["cache_restores"] += 1
        return same

    # ---- deferred adapter gradients of the embedding path (ACCEL) ----------------------------------------------------------
    @contextlib.contextmanager
    def deferred_embedding_grad(self) -> Iterator["DeferredEmbedGrad"]:
        """Inside this block ``embed(texts, with_grad=True)`` returns the canonical embeddings (the same values as
        outside it) as fresh leaf tensors that require grad, and records (texts, leaf). A caller takes the gradient of
        each loss w.r.t. those leaves (a backward through the small experiential network only) and then calls
        :meth:`embedding_vjp` once for all losses: each unique text runs one forward with gradient, and each loss one
        backward over the unique texts, instead of a forward per encoding call and a backward through the backbone
        per loss and per micro-batch. The adapter gradient is the same vector-Jacobian product (linearity of the
        VJP in the cotangent); only bf16 rounding differs, as it already does between two with-grad calls whose
        texts are padded together differently (:meth:`_pooled_dynamic`)."""
        if self._deferred is not None:
            yield self._deferred
            return
        d = DeferredEmbedGrad()
        self._deferred = d
        try:
            yield d
        finally:
            self._deferred = None

    def embedding_vjp(self, cotangents: Dict[str, Sequence[Tuple[Sequence[str], Tensor]]],
                      params: Sequence[Tensor]) -> Dict[str, List[Optional[Tensor]]]:
        """{name: [(texts, cotangent [n, d_sem])...]} -> {name: gradient w.r.t. ``params``} of
        sum <embed(texts, with_grad=True), cotangent> over the pairs (rows of one text are summed first). Texts are
        deduplicated across every pair and name, batched by length as :meth:`_pooled_dynamic` does, and each length
        group runs one forward with gradient and one backward per name with a non-zero cotangent there. A name whose
        cotangents are all exactly zero (a loss connected to the embeddings with zero gradient) gets zeros on the
        parameters the others reached - as the per-loss backward it replaces gave."""
        t0 = time.time()
        params = list(params)
        uniq: "OrderedDict[str, int]" = OrderedDict()
        for pairs in cotangents.values():
            for texts, _ in pairs:
                for t in texts:
                    uniq.setdefault(t, len(uniq))
        out: Dict[str, List[Optional[Tensor]]] = {k: [None] * len(params) for k in cotangents}
        if not uniq:
            return out
        dev = self.device
        U: Dict[str, Tensor] = {}
        for name, pairs in cotangents.items():
            acc = None
            for texts, cot in pairs:
                if cot is None:
                    continue
                if acc is None:
                    acc = torch.zeros(len(uniq), self.d_sem, dtype=torch.float32, device=dev)
                idx = torch.tensor([uniq[t] for t in texts], dtype=torch.long, device=dev)
                acc.index_add_(0, idx, cot.detach().to(dev, torch.float32))
            if acc is not None:
                U[name] = acc
        texts = list(uniq)
        rows = [self._text_ids(t, self.cfg.max_text_tokens) for t in texts]
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        reached: List[bool] = [False] * len(params)
        zero_names = [k for k, u in U.items() if not bool(u.any())]
        # every name zero: one of them still runs (its exact zeros fix which parameters the path reaches)
        live = [k for k in U if k not in zero_names] or zero_names[:1]
        zero_names = [k for k in zero_names if k not in live]
        i = 0
        while i < len(order) and live:
            L = len(rows[order[i]])
            budget = int(getattr(self.cfg, "vjp_batch_tokens", 0) or self.nn_cfg.embed_grad_batch_tokens)
            grp = order[i: i + max(1, budget // max(L, 1))]
            i += len(grp)
            gi = torch.tensor(grp, dtype=torch.long, device=dev)
            names = [k for k in live if bool(U[k].index_select(0, gi).any()) or k not in U or not bool(U[k].any())]
            if not names:
                continue
            ids, attn = self._pad([rows[j] for j in grp])
            prev, self._capture = self._capture, {}
            try:
                with torch.enable_grad():
                    self._hidden(ids, attn)
                    cap = self._capture
                    m = attn.to(torch.float32).unsqueeze(-1)
                    g = self._standardise(torch.cat([(cap[t].to(torch.float32) * m).sum(1) / m.sum(1)
                                                     for t in self.tap_ids], -1))
            finally:
                self._capture = prev
            self.stats["vjp_texts"] += len(grp)
            self.stats["vjp_tokens"] += int(attn.sum())
            for n_i, name in enumerate(names):
                gs = torch.autograd.grad(g, params, grad_outputs=U[name].index_select(0, gi).to(g.dtype),
                                         retain_graph=n_i < len(names) - 1, allow_unused=True)
                self.stats["vjp_passes"] += 1
                acc = out[name]
                for j, x in enumerate(gs):
                    if x is not None:
                        reached[j] = True
                        acc[j] = x if acc[j] is None else acc[j] + x
            del g, cap
        for name in zero_names:
            out[name] = [torch.zeros_like(p) if reached[j] else None for j, p in enumerate(params)]
        self.stats["vjp_s"] += time.time() - t0
        return out

    # ---- hooks ----------------------------------------------------------------------------------------------------------
    def _layer_hook(self, idx: int, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        # with a pipeline split ``h`` may be on the second device: the bridge computes on its own device (its
        # parameters and the latent memory) and its residual returns to h's; taps are pooled on the first device.
        # On one device every ``.to`` below is the identity.
        h = output[0] if isinstance(output, tuple) else output
        changed = False
        if self._mem is not None and idx in self._bridge_slot:
            mem = self._mem
            h = h + self.bridge.delta(self._bridge_slot[idx], h.to(mem.device), mem).to(h.device)
            changed = True
        if self._capture is not None:
            self._capture[idx] = h.to(self.device)
        if not changed:
            return None
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    @contextlib.contextmanager
    def _bridged(self, mem: Optional[Tensor]) -> Iterator[None]:
        prev, self._mem = self._mem, mem
        try:
            yield
        finally:
            self._mem = prev

    def _hidden(self, ids: Tensor, attn: Tensor) -> Tensor:
        """Final hidden states [n, L, H]; with gradients enabled the layers run under gradient checkpointing."""
        ckpt = bool(self.cfg.grad_checkpoint) and torch.is_grad_enabled()
        lm = self._lm_module()
        if ckpt:
            lm.train()
        try:
            return self._forward_hidden(ids, attn)
        finally:
            if ckpt:
                lm.eval()

    # ---- tokenisation ---------------------------------------------------------------------------------------------------
    def _text_ids(self, text: str, limit: int) -> List[int]:
        ids = self._encode(text) if text else []
        if not ids:
            ids = [self.pad_id]
        if len(ids) > limit:                       # keep the head and the tail; the cut is counted, never silent
            self.stats["truncated_tokens"] += len(ids) - limit
            tail = limit // 4
            ids = ids[: limit - tail] + (ids[-tail:] if tail else [])
        return ids

    def _prompt_ids(self, prompt: str) -> List[int]:
        ids = self._encode(prompt) if prompt else []
        if not ids:
            ids = [self.pad_id]
        limit = self.nn_cfg.max_prompt_tokens
        if len(ids) > limit:                       # a prompt keeps its end (the part generation continues from)
            self.stats["truncated_tokens"] += len(ids) - limit
            ids = ids[-limit:]
        return ids

    def _pad(self, rows: Sequence[Sequence[int]], left: bool = False, length: Optional[int] = None
             ) -> Tuple[Tensor, Tensor]:
        L = max(len(r) for r in rows) if length is None else int(length)
        ids = torch.full((len(rows), L), self.pad_id, dtype=torch.long)
        attn = torch.zeros(len(rows), L, dtype=torch.long)
        for i, r in enumerate(rows):
            sl = slice(L - len(r), L) if left else slice(0, len(r))
            ids[i, sl] = torch.tensor(list(r), dtype=torch.long)
            attn[i, sl] = 1
        if getattr(self.cfg, "embed_pipeline_overlap", False) and self.device.type == "cuda":
            # ACCEL: pinned, non-blocking copies - the host does not wait for the device to drain before the next batch
            return (ids.pin_memory().to(self.device, non_blocking=True),
                    attn.pin_memory().to(self.device, non_blocking=True))
        return ids.to(self.device), attn.to(self.device)

    # ---- semantic embedding ---------------------------------------------------------------------------------------------
    @staticmethod
    def embed_bucket(n_tokens: int) -> int:
        """Padded length of a text of ``n_tokens`` tokens in the embedding forward (multiples of 8 up to 64, of 16
        up to 128, of 32 up to 256, then of 64)."""
        q = 8 if n_tokens <= 64 else 16 if n_tokens <= 128 else 32 if n_tokens <= 256 else 64
        return max(q, -(-int(n_tokens) // q) * q)

    def embed_rows(self, bucket: int) -> int:
        """Rows of every embedding forward for texts of one bucket length (fixed, whatever the call contains)."""
        return max(1, min(32, int(self.nn_cfg.embed_batch_tokens) // int(bucket)))

    def _pooled(self, rows: Sequence[Sequence[int]], captures: Optional[List[Any]] = None) -> Tensor:
        """Raw (unstandardised) float32 [n, d_sem]: masked mean of the tapped layers' states, taps concatenated.
        ``captures`` (calibration only) receives (hooked layers' hidden states, mask of real tokens) of every batch.

        Batch-composition invariant (bit-exact): a text is always run in a forward of the same shape —
        ``embed_rows(b)`` rows of ``b + 1`` positions, ``b = embed_bucket(len)``, the last position always padding
        (so the same attention kernel runs whether or not the other texts are shorter), the rows a call does not fill
        repeating its first text — so its embedding never depends on which other texts share the call (with
        batch-dependent shapes the bf16 kernels change their reduction order: ~1 % relative, and the cache kept
        whichever version came first)."""
        overlap = bool(getattr(self.cfg, "embed_pipeline_overlap", False))
        n_tok = 0 if not overlap else None          # overlap: tokens counted from the rows, no per-batch device sync
        groups: "OrderedDict[int, List[int]]" = OrderedDict()
        for i in sorted(range(len(rows)), key=lambda i: -len(rows[i])):
            groups.setdefault(self.embed_bucket(len(rows[i])), []).append(i)
        out: List[Optional[Tensor]] = [None] * len(rows)
        for Lb, idxs in groups.items():
            nb = self.embed_rows(Lb)
            for s in range(0, len(idxs), nb):
                grp = idxs[s: s + nb]
                batch = [rows[j] for j in grp] + [rows[grp[0]]] * (nb - len(grp))
                # one column more than the bucket, always padding: the attention mask is never all ones, so the LM
                # never switches to its mask-free causal kernel for some calls and not others
                ids, attn = self._pad(batch, length=Lb + 1)
                prev, self._capture = self._capture, {}
                try:
                    self._hidden(ids, attn)
                    cap = self._capture
                finally:
                    self._capture = prev
                m = attn.to(torch.float32).unsqueeze(-1)
                pooled = torch.cat([(cap[t].to(torch.float32) * m).sum(1) / m.sum(1) for t in self.tap_ids], -1)
                real = attn[: len(grp)]
                if captures is not None:
                    captures.append(({k: v[: len(grp)] for k, v in cap.items()}, real))
                for r, j in enumerate(grp):
                    out[j] = pooled[r]
                if overlap:
                    self.stats["embedded_tokens"] += sum(len(rows[j]) for j in grp)
                else:
                    self.stats["embedded_tokens"] += int(real.sum())
        return torch.stack(out, 0)    # type: ignore[arg-type]

    @torch.no_grad()
    def _calibrate(self) -> None:
        rows = [self._text_ids(t, self.cfg.max_text_tokens) for t in CALIBRATION_TEXTS]
        toks: Dict[int, List[Tensor]] = {i: [] for i in self.bridge_ids}
        raws = []
        for s in range(0, len(rows), 16):
            caps: List[Any] = []
            raws.append(self._pooled(rows[s: s + 16], caps))
            for cap, attn in caps:
                for i in self.bridge_ids:
                    toks[i].append(cap[i].to(torch.float32)[attn.bool()])        # real tokens only, [n_tok, H]
        raw = torch.cat(raws, 0)
        sd = raw.std(0)
        self.cal_mu.copy_(raw.mean(0))
        self.cal_sd.copy_(sd.clamp_min(max(1e-4, 0.05 * float(sd.median()))))
        for slot, i in enumerate(self.bridge_ids):
            h = torch.cat(toks[i], 0)
            hsd = h.std(0)
            typical = float(hsd.median())
            self.bridge.h_mu[slot].copy_(h.mean(0))
            self.bridge.h_sd[slot].copy_(hsd.clamp_min(max(1e-6, 0.05 * typical)))
            self.bridge.h_scale[slot] = typical
        self.stats["embedded_tokens"] = 0

    def _standardise(self, raw: Tensor) -> Tensor:
        """Per-dimension standardisation with the calibration statistics, winsorised at +-20 so one extreme
        dimension of an unusual text cannot dominate the tokenizer's per-tap normalisation."""
        return ((raw - self.cal_mu) / self.cal_sd).clamp(-20.0, 20.0)

    def embed(self, texts: Sequence[str], *, with_grad: bool = False) -> Tensor:
        """[n, d_sem] float32 standardised multi-depth embeddings, a function of each text alone (not of the other
        texts in the call, see :meth:`_pooled`), cached by text hash (stored as float16).

        ``with_grad=True`` adds a graph into the adapters: the value is still the canonical (cached) embedding,
        bit-exact, and the gradient is that of a forward over the call's texts alone (dynamic padding, no filler
        rows: ``value = canonical + (g - g.detach())``). The two forwards differ only by bf16 rounding; the gradient
        is checked by finite differences on the float32 backbone (tests/nn/test_gpu_qwen_fp32.py)."""
        texts = list(texts)
        if not texts:
            return torch.zeros(0, self.d_sem, device=self.device)
        t0 = time.time()
        self.sync_caches()
        canon = self._cached(texts)
        if with_grad and not torch.is_grad_enabled() and getattr(self.cfg, "embed_grad_only_in_grad_mode", False):
            with_grad = False                    # the caller computes without gradients: the value alone is used
            self.stats["grad_skipped_texts"] = self.stats.get("grad_skipped_texts", 0) + len(texts)
        if with_grad and self._deferred is not None:     # ACCEL: same value; the adapter gradient comes from
            leaf = canon.detach().requires_grad_(True)    # embedding_vjp over the recorded leaves
            self._deferred.leaves.append((list(texts), leaf))
            self.stats["deferred_texts"] += len(texts)
            self.stats["embed_s"] += time.time() - t0
            return leaf
        if with_grad:
            uniq = list(dict.fromkeys(texts))
            rows = [self._text_ids(t, self.cfg.max_text_tokens) for t in uniq]
            self.stats["grad_texts"] += len(uniq)
            self.stats["grad_tokens"] += sum(len(r) for r in rows)
            with torch.enable_grad():
                g = self._standardise(self._pooled_dynamic(rows))
            pos = {t: i for i, t in enumerate(uniq)}
            g = g.index_select(0, torch.tensor([pos[t] for t in texts], device=self.device))
            canon = canon + (g - g.detach())
        self.stats["embed_s"] += time.time() - t0
        return canon

    def _cached(self, texts: Sequence[str]) -> Tensor:
        """Canonical embeddings [n, d_sem] float32 (detached) from the cache, computing and caching the missing ones."""
        keys = [_sha(t) for t in texts]
        todo: "OrderedDict[str, str]" = OrderedDict()
        for k, t in zip(keys, texts):
            if k in self._cache:
                self._cache.move_to_end(k)
                self.stats["cache_hits"] += 1
            elif k not in todo:
                todo[k] = t
        fresh: Dict[str, Tensor] = {}
        if todo:
            self.stats["cache_misses"] += len(todo)
            with torch.no_grad():
                emb = self._standardise(self._pooled([self._text_ids(t, self.cfg.max_text_tokens)
                                                      for t in todo.values()]))
            emb = emb.to(torch.float16).cpu()
            for k, e in zip(todo, emb):
                fresh[k] = e
                if self.cfg.embed_cache_items > 0:
                    self._cache[k] = e
            while len(self._cache) > self.cfg.embed_cache_items:
                self._cache.popitem(last=False)
            self.stats["embedded_texts"] += len(todo)
        if getattr(self.cfg, "embed_cache_dedup", False) and len(keys) > 1:
            uk = list(dict.fromkeys(keys))
            if len(uk) < len(keys):              # each distinct text once over the bus, expanded on the device
                pos = {k: i for i, k in enumerate(uk)}
                u = torch.stack([fresh[k] if k in fresh else self._cache[k] for k in uk], 0)
                idx = torch.tensor([pos[k] for k in keys], dtype=torch.long)
                return u.to(self.device).index_select(0, idx.to(self.device)).to(torch.float32)
        out = torch.stack([fresh[k] if k in fresh else self._cache[k] for k in keys], 0)
        return out.to(self.device).to(torch.float32)     # convert on the device (a CPU fp16 -> fp32 cast is slow)

    def _pooled_dynamic(self, rows: Sequence[Sequence[int]]) -> Tensor:
        """Like :meth:`_pooled` but batched by length with padding to each group's longest text and no filler rows
        (the shapes depend on the call): used only for the gradient of ``embed(with_grad=True)``."""
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        outs: List[Tensor] = []
        i = 0
        while i < len(order):
            L = len(rows[order[i]])
            grp = order[i: i + max(1, int(self.nn_cfg.embed_grad_batch_tokens) // max(L, 1))]
            ids, attn = self._pad([rows[j] for j in grp])
            prev, self._capture = self._capture, {}
            try:
                self._hidden(ids, attn)
                cap = self._capture
            finally:
                self._capture = prev
            m = attn.to(torch.float32).unsqueeze(-1)
            outs.append(torch.cat([(cap[t].to(torch.float32) * m).sum(1) / m.sum(1) for t in self.tap_ids], -1))
            i += len(grp)
        inv = torch.empty(len(order), dtype=torch.long, device=self.device)
        inv[torch.tensor(order, device=self.device)] = torch.arange(len(order), device=self.device)
        return torch.cat(outs, 0).index_select(0, inv)

    # ---- generation -------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: Sequence[str], *, latent: Optional[Tensor] = None, max_new_tokens: int = 256,
                 temperature: float = 0.8, num_return_sequences: int = 1, seed: Optional[int] = None,
                 top_p: float = 1.0) -> List[List[str]]:
        """Sample continuations; ``latent`` [n, d_latent] conditions them through the bridge. ``temperature <= 0`` is
        greedy. With ``seed`` the samples are reproducible and the global RNG is untouched."""
        prompts = list(prompts)
        self.sync_caches()
        r = max(1, int(num_return_sequences))
        rows = [self._prompt_ids(p) for p in prompts for _ in range(r)]
        mem = None
        if latent is not None:
            if latent.shape[0] != len(prompts):
                raise ValueError("latent must have one row per prompt")
            mem = self.bridge.memory(latent.to(self.device)).repeat_interleave(r, 0)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
        t0 = time.time()
        texts: List[str] = []
        bs = max(1, self.nn_cfg.gen_batch)
        for s in range(0, len(rows), bs):
            texts += self._generate_rows(rows[s: s + bs], None if mem is None else mem[s: s + bs], max_new_tokens,
                                         temperature, top_p, gen)
        self.stats["generate_s"] += time.time() - t0
        return [texts[i * r: (i + 1) * r] for i in range(len(prompts))]

    def generate_think_act(self, prompt: str, *, latent: Optional[Tensor] = None, n: int = 1, think_tokens: int = 512,
                           act_tokens: int = 384, temperature: float = 0.7, top_p: float = 1.0,
                           seed: Optional[int] = None, think_end: str = "</think>", close: str = "\n</think>\n\n",
                           group: int = 0, images: Optional[Sequence[Any]] = None
                           ) -> Tuple[List[str], List[str], List[bool], Dict[str, Any]]:
        """``n`` independent samples of [reasoning, then answer] after ONE prefill of ``prompt`` (decision latency,
        2026-11-30). The prompt is prefilled once with the latent bridge; its complete generation state - the
        full-attention keys / values and the DeltaNet conv and recurrent states of the hybrid layers - is branched
        into rows (``Cache.reorder_cache``, the beam-search mechanism: each row is exactly the state a separate
        prefill would give) and the rows are decoded together, ``group`` rows at a time (0 = all; on CUDA out of
        memory a group is retried with half as many rows, down to one). A row's reasoning ends at its own
        ``think_end`` token, or after ``think_tokens`` tokens with ``close`` forced (as the two-call path closes an
        unfinished one); the row then continues from that state into its answer (``act_tokens`` at most) - nothing is
        prefilled again. Every row keeps the latent conditioning on every step. Returns (reasoning texts as
        generated, with ``think_end`` when finished; answers; finished flags; timing / token stats).

        MM Stage 2 (decision-time sight): ``images`` (the current screenshot) are seen natively when the backbone has
        a vision path and ``backbone.vision`` and ``backbone.vision_decide`` are on (:meth:`_vision_prompt_inputs`):
        the image enters the prompt's last user turn as the checkpoint's own image tokens, the ONE prefill runs the
        full multimodal model (vision tower, merger, deepstack, 3-D rotary positions), and every decode step continues
        with the matching rotary offset; the latent bridge conditions every step as before. Otherwise ``images`` is
        ignored (``stats["sight"]`` says which)."""
        import copy
        n = max(1, int(n))
        self.sync_caches()
        vis = None
        if images:
            mk = getattr(self, "_vision_prompt_inputs", None)
            vis = mk(prompt, list(images)[0]) if callable(mk) and getattr(self.cfg, "vision", False) \
                and getattr(self.cfg, "vision_decide", False) else None
        ids = vis["input_ids"][0].tolist() if vis is not None else self._prompt_ids(prompt)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
        mem1 = None if latent is None else self.bridge.memory(latent.reshape(1, -1).to(self.device))
        end_id = self._encode(think_end)
        end_id = end_id[0] if len(end_id) == 1 else None
        close_ids = self._encode(close)
        eos = torch.tensor(sorted(self.eos_ids), device=self.device)
        stats: Dict[str, Any] = {"prompt_tokens": len(ids), "rows": n,
                                 "sight": ({"image_tokens": int(vis["_image_tokens"])} if vis is not None
                                           else ("ignored" if images else None))}
        t0 = time.time()
        think: List[List[int]] = [[] for _ in range(n)]
        act: List[List[int]] = [[] for _ in range(n)]
        finished = [False] * n
        steps_total = 0

        def decode(rows: List[int], cache: Any, logits: Tensor) -> int:
            m = len(rows)
            attn = torch.ones(m, len(ids), dtype=torch.long, device=self.device)
            mem = None if mem1 is None else mem1.repeat_interleave(m, 0)
            phase = ["think"] * m
            count = [0] * m
            forced: List[List[int]] = [[] for _ in range(m)]
            th: List[List[int]] = [[] for _ in range(m)]
            ac: List[List[int]] = [[] for _ in range(m)]
            fin = [False] * m
            steps = 0
            with self._bridged(mem):
                while True:
                    if temperature <= 0:
                        nxt = logits.argmax(-1)
                    else:
                        probs = torch.softmax(logits / temperature, -1)
                        if top_p < 1.0:
                            sp, si = probs.sort(-1, descending=True)
                            keep = (sp.cumsum(-1) - sp) < top_p
                            probs = torch.zeros_like(probs).scatter(-1, si, sp * keep)
                        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                    is_eos = torch.isin(nxt, eos).tolist()
                    toks = nxt.tolist()
                    for i in range(m):
                        if phase[i] == "done":
                            toks[i] = self.pad_id
                            continue
                        if forced[i]:              # closing an unfinished reasoning: the forced tokens, in order
                            toks[i] = forced[i].pop(0)
                            if not forced[i]:
                                phase[i], count[i] = "act", 0
                            continue
                        if phase[i] == "think":
                            th[i].append(toks[i])
                            if end_id is not None and toks[i] == end_id:
                                fin[i] = True
                                phase[i], count[i] = "act", 0
                                continue
                            count[i] += 1
                            if count[i] >= int(think_tokens):
                                forced[i] = list(close_ids)
                            continue
                        if is_eos[i]:
                            phase[i] = "done"
                            continue
                        ac[i].append(toks[i])
                        count[i] += 1
                        if count[i] >= int(act_tokens):
                            phase[i] = "done"
                    if all(ph == "done" for ph in phase):
                        break
                    cur = torch.tensor(toks, dtype=torch.long, device=self.device).unsqueeze(1)
                    attn = torch.cat([attn, torch.ones(m, 1, dtype=attn.dtype, device=self.device)], 1)
                    logits, cache = self._step(cur, attn, cache)
                    steps += 1
            for j, r in enumerate(rows):
                think[r], act[r], finished[r] = th[j], ac[j], fin[j]
            return steps

        def decode_device(rows: List[int], cache: Any, logits: Tensor) -> int:
            """``decode`` with the rows' control state on the device (ACCEL, ``embed``-independent operational option
            ``decode_sync_free``): the same sampling calls on the same logits in the same order, the same tokens fed
            to the model, the same recorded reasoning / answer tokens - without reading every sampled token back to
            the host, so the host queues the next step while the device works. Completion is read every
            ``decode_sync_every`` steps; steps run after every row is done are discarded (the generator is the
            call's own, so later calls are unaffected)."""
            m = len(rows)
            dev = self.device
            every = max(1, int(getattr(self.cfg, "decode_sync_every", 16) or 16))
            attn = torch.ones(m, len(ids), dtype=torch.long, device=dev)
            mem = None if mem1 is None else mem1.repeat_interleave(m, 0)
            close_t = torch.tensor(close_ids if close_ids else [self.pad_id], dtype=torch.long, device=dev)
            n_close = len(close_ids)
            cap = int(think_tokens) + n_close + int(act_tokens) + every + 4
            samp = torch.full((m, cap), self.pad_id, dtype=torch.long, device=dev)
            kind = torch.zeros(m, cap, dtype=torch.int8, device=dev)       # 1 reasoning token, 2 answer token
            phase = torch.zeros(m, dtype=torch.long, device=dev)           # 0 think, 1 act, 2 done
            count = torch.zeros(m, dtype=torch.long, device=dev)
            fpos = torch.full((m,), -1, dtype=torch.long, device=dev)      # position in the forced close, -1 none
            fin = torch.zeros(m, dtype=torch.bool, device=dev)
            done_at = torch.full((), -1, dtype=torch.long, device=dev)     # first step after which every row is done
            s_t = torch.zeros((), dtype=torch.long, device=dev)            # the step index, kept on the device
            pad = torch.full((m,), self.pad_id, dtype=torch.long, device=dev)
            end_t = None if end_id is None else torch.tensor(int(end_id), device=dev)
            # the random stream: its state after each step's draw (host-side seed / offset, no device sync), so the
            # steps run past the last real one give their draws back - later row groups of this call share it
            rng = gen if gen is not None else (torch.cuda.default_generators[dev.index or 0] if dev.type == "cuda"
                                               else torch.default_generator)
            states: List[Any] = []
            s = 0
            with self._bridged(mem):
                while True:
                    if temperature <= 0:
                        nxt = logits.argmax(-1)
                    else:
                        probs = torch.softmax(logits / temperature, -1)
                        if top_p < 1.0:
                            sp, si = probs.sort(-1, descending=True)
                            keep = (sp.cumsum(-1) - sp) < top_p
                            probs = torch.zeros_like(probs).scatter(-1, si, sp * keep)
                        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                        states.append(rng.get_state())
                    is_eos = torch.isin(nxt, eos)
                    done = phase == 2
                    forced = (fpos >= 0) & ~done
                    thinking = (phase == 0) & ~forced & ~done
                    acting = (phase == 1) & ~forced & ~done
                    tok = torch.where(done, pad, nxt)
                    tok = torch.where(forced, close_t[fpos.clamp(min=0, max=max(0, n_close - 1))], tok)
                    if s < cap:
                        samp[:, s] = nxt
                        kind[:, s] = torch.where(thinking, 1, torch.where(acting & ~is_eos, 2, 0)).to(torch.int8)
                    # forced close: one token per step; the last one ends the reasoning
                    nf = torch.where(forced, fpos + 1, fpos)
                    end_forced = forced & (nf >= n_close)
                    nf = torch.where(end_forced, torch.full_like(nf, -1), nf)
                    # reasoning: its own end token, or the budget (the close is forced from the next step)
                    hit_end = thinking & (nxt == end_t) if end_t is not None else torch.zeros_like(thinking)
                    inc = thinking & ~hit_end
                    count = torch.where(inc, count + 1, count)
                    reach = inc & (count >= int(think_tokens))
                    nf = torch.where(reach, torch.zeros_like(nf), nf)
                    fin = fin | hit_end
                    to_act = hit_end | end_forced
                    phase = torch.where(to_act, torch.ones_like(phase), phase)
                    count = torch.where(to_act, torch.zeros_like(count), count)
                    # answer: end of sequence, or the budget
                    count = torch.where(acting & ~is_eos, count + 1, count)
                    stop = (acting & is_eos) | (acting & ~is_eos & (count >= int(act_tokens)))
                    phase = torch.where(stop, torch.full_like(phase, 2), phase)
                    fpos = nf
                    all_done = (phase == 2).all()
                    done_at = torch.where((done_at < 0) & all_done, s_t, done_at)
                    s_t = s_t + 1
                    s += 1
                    if s % every == 0 and bool((done_at >= 0).item()):
                        break
                    if s >= cap + every:                    # cannot happen with the budgets above; bounded anyway
                        break
                    cur = tok.unsqueeze(1)
                    attn = torch.cat([attn, torch.ones(m, 1, dtype=attn.dtype, device=dev)], 1)
                    logits, cache = self._step(cur, attn, cache)
            S = int(done_at.item()) if int(done_at.item()) >= 0 else s - 1
            if states and S + 1 < len(states):
                rng.set_state(states[S])                    # as if the loop had stopped after step S
            n = min(S + 1, cap)
            samp_h, kind_h, fin_h = samp[:, :n].tolist(), kind[:, :n].tolist(), fin.tolist()
            for j, r in enumerate(rows):
                think[r] = [t for t, k in zip(samp_h[j], kind_h[j]) if k == 1]
                act[r] = [t for t, k in zip(samp_h[j], kind_h[j]) if k == 2]
                finished[r] = bool(fin_h[j])
            return S

        with torch.no_grad():
          try:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            if vis is not None:                                                    # MM: the one prefill, seen
                with self._bridged(mem1):
                    logits1, prefix, self._pos_delta = self._vision_prefill(vis)
            else:
                with self._bridged(mem1):
                    logits1, prefix = self._step(x, torch.ones_like(x), None)      # the one prefill
            self._synchronize()
            stats["prefill_s"] = round(time.time() - t0, 3)
            t1 = time.time()
            g = n if int(group) <= 0 else max(1, min(n, int(group)))
            todo = list(range(n))
            groups_used: List[int] = []
            while todo:
                rows = todo[:g]
                last = len(rows) == len(todo)
                try:
                    cache = prefix if last else copy.deepcopy(prefix)
                    if len(rows) > 1:
                        cache.reorder_cache(torch.zeros(len(rows), dtype=torch.long, device=self.device))
                    dec_fn = decode_device if (getattr(self.cfg, "decode_sync_free", False) and close_ids) else decode
                    steps_total += dec_fn(rows, cache, logits1.expand(len(rows), -1).clone())
                    del cache
                    groups_used.append(len(rows))
                    todo = todo[len(rows):]
                except torch.OutOfMemoryError:
                    if len(rows) == 1 or last:
                        raise                      # nothing smaller to try (or the prefix itself was consumed)
                    cache = None
                    torch.cuda.empty_cache()
                    g = max(1, len(rows) // 2)
                    self.stats["branched_oom_retries"] = self.stats.get("branched_oom_retries", 0) + 1
            del prefix
          finally:
            self._pos_delta = None                 # MM: the rotary offset belongs to this call's sequence only
        self._synchronize()
        dec = time.time() - t1
        gen_toks = sum(len(t) for t in think) + sum(len(a) for a in act)
        self.stats["generated_tokens"] += gen_toks
        self.stats["generate_s"] += time.time() - t0
        stats.update(decode_s=round(dec, 3), decode_steps=steps_total, groups=groups_used, generated_tokens=gen_toks,
                     tokens_per_s=round(gen_toks / max(dec, 1e-6), 1), think_tokens=[len(t) for t in think],
                     act_tokens=[len(a) for a in act])
        return [self._decode(t) for t in think], [self._decode(a) for a in act], finished, stats

    def _generate_rows(self, rows: Sequence[Sequence[int]], mem: Optional[Tensor], max_new: int, temperature: float,
                       top_p: float, gen: Optional[torch.Generator]) -> List[str]:
        ids, attn = self._pad(rows, left=True)
        n = ids.shape[0]
        eos = torch.tensor(sorted(self.eos_ids), device=self.device)
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        new: List[Tensor] = []
        cache, cur = None, ids
        with self._bridged(mem):
            for _ in range(int(max_new)):
                logits, cache = self._step(cur, attn, cache)
                if temperature <= 0:
                    nxt = logits.argmax(-1)
                else:
                    probs = torch.softmax(logits / temperature, -1)
                    if top_p < 1.0:
                        sp, si = probs.sort(-1, descending=True)
                        keep = (sp.cumsum(-1) - sp) < top_p
                        probs = torch.zeros_like(probs).scatter(-1, si, sp * keep)
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
                new.append(nxt)
                done = done | torch.isin(nxt, eos)
                attn = torch.cat([attn, torch.ones(n, 1, dtype=attn.dtype, device=self.device)], 1)
                cur = nxt.unsqueeze(1)
                if bool(done.all()):
                    break
        out = torch.stack(new, 1).tolist() if new else [[] for _ in range(n)]
        texts = []
        for row in out:
            cut = next((j for j, t in enumerate(row) if t in self.eos_ids), len(row))
            self.stats["generated_tokens"] += cut
            texts.append(self._decode(row[:cut]))
        return texts

    def generation_logprob(self, prompts: Sequence[str], completions: Sequence[str], *,
                           latent: Optional[Tensor] = None, append_eos: bool = False) -> Tensor:
        """[n] float32: sum of log p(completion token | prompt, earlier completion tokens[, latent]). The output
        layer runs in float32 on float32 final hidden states (a bf16 head quantises logits of size 16-64 to
        multiples of 1/8-1/4: errors of 0.1-0.3 nats per token). Differentiable w.r.t. the LoRA adapters, the
        bridge and ``latent``; frozen weights get no gradient."""
        prompts, completions = list(prompts), list(completions)
        if len(prompts) != len(completions):
            raise ValueError("one completion per prompt")
        self.sync_caches()
        P = [self._prompt_ids(p) for p in prompts]
        C = [(self._encode(c) if c else []) + ([self.eos_id] if append_eos else []) for c in completions]
        ids, attn = self._pad([p + c for p, c in zip(P, C)])
        self.stats["logprob_calls"] += 1
        self.stats["logprob_tokens"] += int(attn.sum())
        mem = None
        if latent is not None:
            if latent.shape[0] != len(prompts):
                raise ValueError("latent must have one row per prompt")
            mem = self.bridge.memory(latent.to(self.device))
        with self._bridged(mem):
            h = self._hidden(ids, attn)
        row = torch.tensor([i for i, c in enumerate(C) for _ in c], dtype=torch.long, device=self.device)
        pos = torch.tensor([len(P[i]) - 1 + j for i, c in enumerate(C) for j in range(len(c))], dtype=torch.long,
                           device=self.device)
        tgt = torch.tensor([t for c in C for t in c], dtype=torch.long, device=self.device)
        out = torch.zeros(len(prompts), dtype=torch.float32, device=self.device)
        if tgt.numel() == 0:
            return out + 0.0 * h.to(torch.float32).sum()
        return out.index_add(0, row, self._token_logprob(h[row, pos], tgt))

    def next_token_logits(self, prompts: Sequence[str], *, latent: Optional[Tensor] = None) -> Tensor:
        """[n, vocab] float32 logits of the token following each prompt (used to verify the bridge no-op exactly)."""
        self.sync_caches()
        P = [self._prompt_ids(p) for p in prompts]
        ids, attn = self._pad(P)
        mem = None if latent is None else self.bridge.memory(latent.to(self.device))
        with self._bridged(mem):
            h = self._hidden(ids, attn)
        last = torch.tensor([len(p) - 1 for p in P], device=self.device)
        return self._logits(h[torch.arange(len(P), device=self.device), last]).to(torch.float32)

    def _token_logprob(self, h: Tensor, tgt: Tensor) -> Tensor:
        """[P] float32 log p(tgt | hidden state h [P, H])."""
        return torch.log_softmax(self._logits(h).to(torch.float32), -1).gather(1, tgt[:, None]).squeeze(1)

    def chat_prompt(self, user: str, system: str = "", thinking: bool = False) -> str:
        """Wrap a request in the backbone's chat format, ending where the assistant's answer starts."""
        return (f"{system}\n" if system else "") + f"{user}\n"

    def info(self) -> Dict[str, Any]:
        return {"name": self.name, "revision": self.revision, "pretrained": self.pretrained, "hidden": self.hidden,
                "n_layers": self.n_layers, "vocab": self.vocab, "d_sem": self.d_sem, "tap_layer_ids": list(self.tap_ids),
                "max_text_tokens": int(self.cfg.max_text_tokens), "max_prompt_tokens": int(self.nn_cfg.max_prompt_tokens),
                "lora": {"rank": self.cfg.lora_rank, "alpha": self.cfg.lora_alpha,
                         "targets": list(self.cfg.lora_targets), "layers": self.cfg.lora_layers,
                         "modules": len(self.lora_modules)},
                "bridge": {"tokens": self.bridge.n_tokens, "dim": self.bridge.d_x, "layer_ids": list(self.bridge_ids)},
                "dtype": str(next(self._lm_module().parameters()).dtype).replace("torch.", "")}


class TinyBackbone(_Backbone):
    """``name="tiny"``: random causal LM + word-hash tokenizer. For CPU tests of mathematics and plumbing only."""

    _PIECE = re.compile(r"[A-Za-z_]+|\d|[^\sA-Za-z_\d]")

    def __init__(self, cfg: BackboneConfig, nn_cfg: Optional[NNConfig] = None, d_latent: int = 64,
                 device: Optional[str] = None, seed: int = 0):
        super().__init__(cfg, nn_cfg or NNConfig(), d_latent)
        if len(tuple(cfg.devices)) > 1:
            raise ValueError("backbone.devices: the tiny test backbone runs on one device")
        self.name, self.revision, self.pretrained = "tiny", "", False
        self.hidden, self.n_layers = int(cfg.tiny_d), int(cfg.tiny_layers)
        self.vocab = int(cfg.tiny_vocab)
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
        self.eos_ids = {self.eos_id}
        self._pieces: Dict[int, str] = {}
        self.seed = int(seed)
        self.lm = TinyLM(self.vocab, self.hidden, self.n_layers, seed=seed).to(torch.device(device or "cpu"))
        self._finish_init(seed)

    def _lm_module(self) -> nn.Module:
        return self.lm

    def _layer_list(self) -> List[nn.Module]:
        return list(self.lm.layers)

    def _encode(self, text: str) -> List[int]:
        ids = []
        for piece in self._PIECE.findall(text):
            i = 3 + int.from_bytes(hashlib.blake2b(piece.encode("utf-8", "surrogatepass"), digest_size=8).digest(),
                                   "little") % (self.vocab - 3)
            self._pieces.setdefault(i, piece)
            ids.append(i)
        return ids

    def _decode(self, ids: Sequence[int]) -> str:
        return " ".join(self._pieces.get(int(i), f"<{int(i)}>") for i in ids if int(i) > 2)

    def info(self) -> Dict[str, Any]:
        # the frozen random LM is a function of the seed: part of the identity of this backbone
        return {**super().info(), "tiny": {"d": self.hidden, "layers": self.n_layers, "vocab": self.vocab,
                                           "seed": self.seed}}

    def _forward_hidden(self, ids: Tensor, attn: Tensor) -> Tensor:
        return self.lm(ids, attn)

    def _step(self, ids: Tensor, attn: Tensor, cache: Any) -> Tuple[Tensor, Any]:
        full = ids if cache is None else torch.cat([cache, ids], 1)        # no KV cache: recompute (tiny model)
        return self.lm.logits(self.lm(full, attn)[:, -1]).to(torch.float32), full

    def _logits(self, h: Tensor) -> Tensor:
        return self.lm.logits(h)


class SemanticBackbone(_Backbone):
    """A Hugging Face causal LM (frozen) with LoRA adapters and the latent bridge. Default: Qwen/Qwen3-4B at the
    pinned local snapshot, bf16 on CUDA (float32 on CPU)."""

    def __init__(self, cfg: BackboneConfig, nn_cfg: Optional[NNConfig] = None, d_latent: int = 768,
                 device: Optional[str] = None, seed: int = 0):
        super().__init__(cfg, nn_cfg or NNConfig(), d_latent)
        hf_home = os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        if cfg.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        devs = resolve_devices(cfg.devices)
        dev = devs[0] if devs else torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = getattr(torch, cfg.dtype) if dev.type == "cuda" else torch.float32
        kw: Dict[str, Any] = {"local_files_only": cfg.local_files_only, "cache_dir": os.path.join(hf_home, "hub")}
        if cfg.revision:
            kw["revision"] = cfg.revision
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(cfg.name, **kw)
        try:
            lm = AutoModelForCausalLM.from_pretrained(cfg.name, dtype=dtype, **kw)
        except TypeError:                                        # transformers < 4.56 names the argument torch_dtype
            lm = AutoModelForCausalLM.from_pretrained(cfg.name, torch_dtype=dtype, **kw)
        if len(devs) > 1:
            self.lm = lm.eval()
            self._shard(devs)
        else:
            self.lm = lm.to(dev).eval()
        self.name, self.pretrained = cfg.name, True
        self.revision = cfg.revision or str(getattr(lm.config, "_commit_hash", "") or "")
        self.hidden, self.n_layers = int(lm.config.hidden_size), int(lm.config.num_hidden_layers)
        self.vocab = int(lm.config.vocab_size)
        self.pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        eos = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos_ids = {int(i) for i in eos if i is not None}
        self.eos_id = int(self.tok.eos_token_id)
        params = inspect.signature(self.lm.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        # float32 output layer: the final RMSNorm is recomputed in float32 from its (bf16) input, and the head runs
        # in float32 on that (see _HeadLogits / _TokenLogprob); the norm's input is captured by a hook
        self._final_norm = self.lm.model.norm
        self._pre_norm: Optional[Dict[str, Tensor]] = None
        self._final_norm.register_forward_hook(self._norm_hook)
        self._finish_init(seed)
        self._check_final_norm()
        self.stats["load_s"] = time.time() - t0

    def _norm_hook(self, _module: nn.Module, inputs: Any, _output: Any) -> None:
        if self._pre_norm is not None:
            self._pre_norm["x"] = inputs[0]

    def _norm32(self, x: Tensor) -> Tensor:
        """float32 final norm of the decoder's last hidden states, on the first device (with a pipeline split the
        bf16 input comes from the second: it is moved first, exactly, and normalised there)."""
        norm = self._final_norm
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        x = x.to(self.device).to(torch.float32)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm.weight.to(x.device, torch.float32)

    def _decoder(self) -> nn.Module:
        """The decoder stack (``embed_tokens``, ``layers``, ``norm``)."""
        return self.lm.model

    def _shard(self, devs: Sequence[torch.device], keep_host: Sequence[nn.Module] = ()) -> None:
        """Place the loaded (host-resident) LM as a two-stage pipeline (``BackboneConfig.devices``): decoder layers
        ``[split:]`` and the final norm on ``devs[1]``, everything else - embeddings, rotary tables, layers before the
        split, the output layer - on ``devs[0]`` (``keep_host`` modules stay where they are). The second stage's
        modules accept inputs from any device (:func:`_run_on`): the decoder's own loop hands the hidden states over
        at the split, and every layer receives the masks / position embeddings computed on the first device. Split
        layer: ``split_layer``, or 0 = about half of the weight bytes on each device."""
        dec = self._decoder()
        layers = list(dec.layers)
        first, second = devs
        host = {id(t) for m in keep_host for t in list(m.parameters()) + list(m.buffers())}
        total = _unique_bytes([self.lm], set(host))
        lb = [_unique_bytes([layer], set()) for layer in layers]
        nb = _unique_bytes([dec.norm], set())
        split = int(self.cfg.split_layer) or auto_split_layer(lb, total - sum(lb) - nb, nb)
        if not 0 < split < len(layers):
            raise ValueError(f"backbone.split_layer {split} is not inside the {len(layers)} decoder layers")
        memo = _DeviceMemo()
        stage2 = layers[split:] + [dec.norm]
        for m in stage2:
            m.to(second)
            _run_on(m, second, memo)
        _move_except(self.lm, first, {id(m) for m in stage2} | {id(m) for m in keep_host})
        b2 = sum(lb[split:]) + nb
        self.shard = {"devices": [str(first), str(second)], "split_layer": split, "auto": not int(self.cfg.split_layer),
                      "weight_bytes": {str(first): total - b2, str(second): b2}}

    @torch.no_grad()
    def _check_final_norm(self) -> None:
        """The float32 recomputation must be the module's own function (it is the plain Qwen RMSNorm)."""
        x = torch.randn(4, self.hidden, device=self.device, generator=torch.Generator(self.device).manual_seed(0))
        x = (x * 3.0).to(next(self.lm.parameters()).dtype)
        ref = self._final_norm(x).to(self.device, torch.float32)
        rel = float((self._norm32(x) - ref).norm() / ref.norm())
        if not rel < 1e-2:
            raise RuntimeError(f"final norm of {self.name} is not a plain RMSNorm (relative difference {rel:.3g})")

    def _run(self, **kw: Any) -> Tuple[Tensor, Any]:
        """Decoder forward -> (float32 final hidden states, model output)."""
        prev, self._pre_norm = self._pre_norm, {}
        try:
            out = self.lm.model(**kw)
            x = self._pre_norm["x"]
        finally:
            self._pre_norm = prev
        return self._norm32(x), out

    def _head(self) -> Tuple[Tensor, Optional[Tensor]]:
        head = self.lm.lm_head
        return head.weight, getattr(head, "bias", None)

    def _lm_module(self) -> nn.Module:
        return self.lm

    def _layer_list(self) -> List[nn.Module]:
        return list(self.lm.model.layers)

    def _enable_checkpointing(self) -> None:
        fn = functools.partial(torch_checkpoint.checkpoint, use_reentrant=False)
        try:
            self.lm._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=fn)
        except (AttributeError, TypeError):
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _encode(self, text: str) -> List[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def _decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def _forward_hidden(self, ids: Tensor, attn: Tensor) -> Tensor:
        return self._run(input_ids=ids, attention_mask=attn, use_cache=False)[0]

    def _step(self, ids: Tensor, attn: Tensor, cache: Any) -> Tuple[Tensor, Any]:
        h, out = self._run(input_ids=ids, attention_mask=attn, use_cache=True, **{self._cache_kw: cache})
        new_cache = getattr(out, "cache", None)
        if new_cache is None:
            new_cache = getattr(out, "past_key_values", None)
        return self._logits(h[:, -1]), new_cache

    def _logits(self, h: Tensor) -> Tensor:
        """float32 logits [..., V] of float32 (or bf16) hidden states [..., H], computed on the output layer's
        device and returned on the first device."""
        w, bias = self._head()
        flat = h.reshape(-1, h.shape[-1]).to(w.device, torch.float32)
        return _HeadLogits.apply(flat, w, bias).reshape(*h.shape[:-1], w.shape[0]).to(self.device)

    def _token_logprob(self, h: Tensor, tgt: Tensor) -> Tensor:
        w, bias = self._head()
        return _TokenLogprob.apply(h.to(w.device, torch.float32), w, bias, tgt.to(w.device)).to(self.device)

    def chat_prompt(self, user: str, system: str = "", thinking: bool = False) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class Qwen35Backbone(SemanticBackbone):
    """BB / Workstream A (``backbone.loader = "qwen3_5"``): a hybrid Gated-DeltaNet / softmax-attention checkpoint of
    the qwen3_5 family (e.g. ornith-ai/Ornith-1.5-9B, an image-text-to-text model) used through its text path
    ``model.language_model`` with the same interface as :class:`SemanticBackbone` (frozen weights, LoRA, latent
    bridge, multi-depth taps, float32 output layer). Differences, all from the checkpoint's own structure:

    * layers come in two types (``config.text_config.layer_types``): LoRA wraps ``lora_targets`` of the softmax-
      attention layers (``self_attn``) and ``lora_targets_linear`` of the DeltaNet layers (``linear_attn``);
    * the final norm is zero-centred (``x / rms(x) * (1 + w)``), recomputed in float32 accordingly;
    * the cache is the model's own hybrid cache (key / value for attention layers, conv / recurrent states for
      DeltaNet layers); generation always asks for it (the checkpoint's config may disable it: Ornith-1.5-9B does).

    The vision tower is loaded with the checkpoint and parked on the host; with ``backbone.vision`` on,
    :meth:`embed_visual` wakes it on demand (MM, cam_live/docs/multimodal.md), otherwise it is never used. Qwen3-4B (``loader = "causal_lm"``) is not
    affected by anything here."""

    def __init__(self, cfg: BackboneConfig, nn_cfg: Optional[NNConfig] = None, d_latent: int = 768,
                 device: Optional[str] = None, seed: int = 0):
        _Backbone.__init__(self, cfg, nn_cfg or NNConfig(), d_latent)
        hf_home = os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        if cfg.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        devs = resolve_devices(cfg.devices)
        dev = devs[0] if devs else torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = getattr(torch, cfg.dtype) if dev.type == "cuda" else torch.float32
        kw: Dict[str, Any] = {"local_files_only": cfg.local_files_only, "cache_dir": os.path.join(hf_home, "hub")}
        if cfg.revision:
            kw["revision"] = cfg.revision
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(cfg.name, **kw)
        lm = Qwen3_5ForConditionalGeneration.from_pretrained(cfg.name, dtype=dtype, **kw)
        vis = getattr(lm.model, "visual", None)
        if len(devs) > 1:                                  # two-device pipeline; the vision tower stays on the host
            self.lm = lm.eval()
            self.text = self.lm.model.language_model
            self._shard(devs, keep_host=[vis] if vis is not None else [])
        else:
            self.lm = lm.to(dev).eval()
            self.text = self.lm.model.language_model
            if vis is not None and dev.type == "cuda":     # CAM uses the text path only (``_run``: self.text); the
                vis.to("cpu")                              # vision tower (0.9 GB) is never executed: host memory
                torch.cuda.empty_cache()
        tcfg = getattr(lm.config, "text_config", lm.config)
        self.name, self.pretrained = cfg.name, True
        self.revision = cfg.revision or str(getattr(lm.config, "_commit_hash", "") or "")
        self.hidden, self.n_layers = int(tcfg.hidden_size), int(tcfg.num_hidden_layers)
        self.layer_types = list(getattr(tcfg, "layer_types", ["full_attention"] * self.n_layers))
        self.vocab = int(tcfg.vocab_size)
        self.pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        eos = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos_ids = {int(i) for i in eos if i is not None}
        self.eos_id = int(self.tok.eos_token_id)
        params = inspect.signature(self.text.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self._final_norm = self.text.norm
        self._pre_norm: Optional[Dict[str, Tensor]] = None
        self._final_norm.register_forward_hook(self._norm_hook)
        rank, self.cfg = cfg.lora_rank, dataclasses.replace(cfg, lora_rank=0)   # LoRA per layer type, below
        self._finish_init(seed)
        self.cfg = cfg
        self._install_lora(rank, seed)
        self._check_final_norm()
        self.stats["load_s"] = time.time() - t0

    def _install_lora(self, rank: int, seed: int) -> None:
        cfg = self.cfg
        if rank <= 0:
            return
        layers = self._layer_list()
        if cfg.lora_layers == "all":
            ids = list(range(self.n_layers))
        else:
            a, b = cfg.lora_layers.split(":")
            ids = list(range(self.n_layers))[int(a) if a else None: int(b) if b else None]
        g = torch.Generator().manual_seed(104729 + int(seed))
        for i in ids:
            if self.layer_types[i] == "linear_attention":
                parent, targets = layers[i].linear_attn, tuple(cfg.lora_targets_linear)
            else:
                parent, targets = layers[i].self_attn, tuple(cfg.lora_targets)
            for target in targets:
                base = getattr(parent, target, None)
                if not isinstance(base, nn.Linear):
                    raise ValueError(f"LoRA target {target!r} is not a linear projection of layer {i} "
                                     f"({self.layer_types[i]})")
                wrapped = LoRALinear(base, rank, cfg.lora_alpha, g).to(base.weight.device)   # its layer's device
                setattr(parent, target, wrapped)
                self.lora_modules.append(wrapped)
        self._lora_params = [p for m in self.lora_modules for p in (m.lora_A, m.lora_B)]
        self._adapter_snapshot = None

    def _norm32(self, x: Tensor) -> Tensor:
        norm = self._final_norm
        eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
        x = x.to(self.device).to(torch.float32)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + norm.weight.to(x.device, torch.float32))

    def _decoder(self) -> nn.Module:
        return self.text

    def _run(self, **kw: Any) -> Tuple[Tensor, Any]:
        prev, self._pre_norm = self._pre_norm, {}
        try:
            out = self.text(**kw)
            x = self._pre_norm["x"]
        finally:
            self._pre_norm = prev
        return self._norm32(x), out

    def _layer_list(self) -> List[nn.Module]:
        return list(self.text.layers)

    def _step(self, ids: Tensor, attn: Tensor, cache: Any) -> Tuple[Tensor, Any]:
        """One cached step. MM Stage 2: after a multimodal prefill (``_pos_delta`` set) the text tokens continue at
        the checkpoint's 3-D rotary positions (``cache length + i + rope delta`` on all three axes), exactly what the
        model's own multimodal generation uses; otherwise the text path's default positions."""
        if self._pos_delta is None or cache is None:
            return super()._step(ids, attn, cache)
        past, L = int(cache.get_seq_length()), int(ids.shape[1])
        pos = (torch.arange(past, past + L, device=self.device) + int(self._pos_delta)).view(1, 1, L)
        h, out = self._run(input_ids=ids, attention_mask=attn, use_cache=True,
                           position_ids=pos.expand(3, ids.shape[0], L), **{self._cache_kw: cache})
        new_cache = getattr(out, "cache", None)
        if new_cache is None:
            new_cache = getattr(out, "past_key_values", None)
        return self._logits(h[:, -1]), new_cache

    def _vision_prompt_inputs(self, prompt: str, image: Any) -> Optional[Dict[str, Any]]:
        """MM Stage 2: processor inputs of a chat-formatted ``prompt`` with ``image`` placed at the start of its last
        user turn as the checkpoint's own image block; None when the image cannot be read or the prompt would not
        fit the prompt window with it (generation then proceeds text-only, counted)."""
        try:
            _, pil = self._vision_image(image)
        except Exception:  # noqa: BLE001 - an unreadable image: decide without it
            self.stats["sight_unreadable"] = self.stats.get("sight_unreadable", 0) + 1
            return None
        cfg = getattr(self.lm, "config", None)
        tid = lambda k, d: int(getattr(cfg, k, d))  # noqa: E731
        vs, ve, ip = self.tok.convert_ids_to_tokens([tid("vision_start_token_id", 248053),
                                                     tid("vision_end_token_id", 248054), self._image_token_id()])
        tag = "<|im_start|>user\n"
        i = prompt.rfind(tag)
        block = f"{vs}{ip}{ve}"
        text = (prompt[:i + len(tag)] + block + prompt[i + len(tag):]) if i >= 0 else block + prompt
        inputs = self._vision_processor()(text=[text], images=[pil], return_tensors="pt")
        n_img = int((inputs["input_ids"] == self._image_token_id()).sum())
        if int(inputs["input_ids"].shape[1]) > int(self.nn_cfg.max_prompt_tokens):
            self.stats["sight_too_long"] = self.stats.get("sight_too_long", 0) + 1
            return None
        out = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        out["_image_tokens"] = n_img
        return out

    def _vision_prefill(self, vis: Dict[str, Any]) -> Tuple[Tensor, Any, int]:
        """MM Stage 2: the one prefill of a multimodal prompt through the full model (vision tower woken for it and
        parked after; the latent bridge, when set, acts through the layer hooks as on text) -> (last-position logits,
        generation cache, rotary offset for the decode steps)."""
        kw = {k: v for k, v in vis.items() if not k.startswith("_")}
        prev, self._pre_norm = self._pre_norm, {}
        try:
            with self._vision_awake():
                out = self.lm.model(**kw, use_cache=True)
            x = self._pre_norm["x"]
        finally:
            self._pre_norm = prev
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        rd = getattr(self.lm.model, "rope_deltas", None)
        delta = int(rd.reshape(-1)[0]) if rd is not None else 0
        self.lm.model.rope_deltas = None           # no state carried into a later call
        self.stats["sight_prefills"] = self.stats.get("sight_prefills", 0) + 1
        self.stats["sight_image_tokens"] = self.stats.get("sight_image_tokens", 0) + int(vis.get("_image_tokens", 0))
        return self._logits(self._norm32(x)[:, -1]), cache, delta

    @property
    def device(self) -> torch.device:                     # the text model's device (the vision tower stays on host)
        return next(self.text.parameters()).device

    def visual_tower(self, device: Optional[Any] = None) -> Optional[nn.Module]:
        """Ornith's pretrained vision tower with its complete weights (kept in host memory while CAM's perception is
        text-only). ``device`` moves it there first - on-demand GPU use for visual observations (a screenshot, an
        image) whose features are meant to enter the experiential latent; ``visual_tower("cpu")`` returns it to host
        memory. The GPU cycle's offload / restore puts every tensor back on the device it came from."""
        vis = getattr(self.lm.model, "visual", None)
        if vis is not None and device is not None:
            vis.to(device)
        return vis

    def _vision_snapshot(self) -> str:
        """Local snapshot dir of ``cfg.name`` (offline-safe: the processor is resolved by path, not hub id)."""
        import glob
        hub = os.path.join(os.environ.get("HF_HOME", "/workspace/.hf_home"), "hub")
        cands = [p for p in glob.glob(os.path.join(hub, "models--" + self.cfg.name.replace("/", "--"),
                                                    "snapshots", "*")) if os.path.exists(os.path.join(p, "config.json"))]
        if self.cfg.revision:
            for p in cands:
                if os.path.basename(p) == self.cfg.revision:
                    return p
        return sorted(cands)[-1] if cands else self.cfg.name

    def _vision_processor(self):
        """Ornith's own multimodal processor (Qwen3VLProcessor), built lazily and cached."""
        proc = getattr(self, "_processor", None)
        if proc is None:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(self._vision_snapshot(),
                                                 local_files_only=self.cfg.local_files_only)
            self._processor = proc
        return proc

    def _vision_image(self, im: Any) -> Tuple[str, Any]:
        """(cache key, RGB PIL image bounded to ``vision_max_pixels``) of an image given as a file path, encoded bytes
        (PNG / JPEG ...) or a PIL image. The key is the SHA-256 of the encoded bytes (a PIL image: of its mode, size
        and pixels) plus the pixel bound, so the same picture is embedded once per adapter state."""
        import io as _io
        from PIL import Image
        if isinstance(im, (str, os.PathLike)):
            with open(im, "rb") as f:
                im = f.read()
        if isinstance(im, (bytes, bytearray, memoryview)):
            raw = bytes(im)
            sha = hashlib.sha256(raw).hexdigest()
            with Image.open(_io.BytesIO(raw)) as src:
                pil = src.convert("RGB")
        else:
            pil = im
            h = hashlib.sha256(f"{pil.mode}:{pil.size[0]}x{pil.size[1]}:".encode())
            h.update(pil.tobytes())
            sha = h.hexdigest()
            pil = pil.convert("RGB")
        cap = int(getattr(self.cfg, "vision_max_pixels", 0) or 0)
        w, hgt = pil.size
        if cap > 0 and w * hgt > cap:                    # deterministic downscale, aspect kept
            r = math.sqrt(cap / float(w * hgt))
            pil = pil.resize((max(1, int(w * r)), max(1, int(hgt * r))), Image.BICUBIC)
        return f"img:{sha}:{cap}", pil

    def _vision_inputs(self, pil: Any, text: str = "") -> Dict[str, Tensor]:
        """Processor inputs (on the text device) of one image in Ornith's own chat template, optionally followed by
        ``text`` in the same user turn."""
        proc = self._vision_processor()
        content: List[Dict[str, Any]] = [{"type": "image", "image": pil}]
        if text:
            content.append({"type": "text", "text": text})
        msg = [{"role": "user", "content": content}]
        tmpl = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        inputs = proc(text=[tmpl], images=[pil], return_tensors="pt")
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

    def _image_token_id(self) -> int:
        cfg = getattr(self.lm, "config", None)
        return int(getattr(cfg, "image_token_id",
                           getattr(getattr(cfg, "text_config", object()), "image_token_id", -1)))

    @contextlib.contextmanager
    def _vision_awake(self) -> Iterator[None]:
        """The vision tower on the text device for the duration; back on the host afterwards (also on error)."""
        dev = self.device
        self.visual_tower(dev)
        try:
            yield
        finally:
            self.visual_tower("cpu")
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    def embed_visual(self, images: Sequence[Any], *, with_grad: bool = False) -> Tensor:
        """[n, d_sem] float32 standardised multi-depth embeddings of images, in the SAME content space as
        :meth:`embed` for text (MM / native multimodal cognition, cam_live/docs/multimodal.md). ``images``: file
        paths, encoded image bytes or PIL images.

        The checkpoint's own vision tower (parked on the host by ``__init__``) is woken to the text device for the
        call and returned to the host afterwards. Each image runs alone through Ornith's native image -> merger ->
        text path (in its chat template), and is read out with the text path's own layer hooks (:meth:`_layer_hook`:
        the same multi-depth taps, latent bridge inactive) as the masked mean over the image's token positions, then
        standardised with the same calibration statistics. A forward of one image has a shape fixed by that image, so
        its embedding is a function of the image alone. Embeddings are cached (float16, host) in the text cache under
        an image key, so adapter updates invalidate them exactly like text embeddings.

        Image embeddings are always detached: the vision tower is frozen and image items enter the experiential
        model as fixed content (``with_grad`` is accepted for interface symmetry and counted in
        ``stats["grad_skipped_images"]``)."""
        if not getattr(self.cfg, "vision", False):
            raise RuntimeError("backbone.vision is off: the vision tower stays parked and the text-only pipeline is "
                               "bit-identical (recoverable baseline). Set backbone.vision=true to enable the native "
                               "visual path (cam_live/docs/multimodal.md).")
        imgs = list(images)
        if not imgs:
            return torch.zeros(0, self.d_sem, device=self.device)
        t0 = time.time()
        st = self.stats
        if with_grad:
            st["grad_skipped_images"] = st.get("grad_skipped_images", 0) + len(imgs)
        self.sync_caches()
        keyed = [self._vision_image(im) for im in imgs]
        todo: "OrderedDict[str, Any]" = OrderedDict()
        for k, pil in keyed:
            if k in self._cache:
                self._cache.move_to_end(k)
                st["image_cache_hits"] = st.get("image_cache_hits", 0) + 1
            elif k not in todo:
                todo[k] = pil
        fresh: Dict[str, Tensor] = {}
        if todo:
            img_tok = self._image_token_id()
            with self._vision_awake(), self._bridged(None), torch.no_grad():
                for k, pil in todo.items():
                    inputs = self._vision_inputs(pil)
                    prev, self._capture = self._capture, {}
                    try:
                        self.lm.model(**inputs, use_cache=False)
                        cap = self._capture
                    finally:
                        self._capture = prev
                    m = inputs["input_ids"] == img_tok                       # [1, L]
                    if not bool(m.any()):                                    # no placeholder resolved: whole sequence
                        m = torch.ones_like(m, dtype=torch.bool)
                    mm = m.to(torch.float32).unsqueeze(-1)
                    raw = torch.cat([(cap[t].to(torch.float32) * mm).sum(1) / mm.sum(1) for t in self.tap_ids], -1)
                    e = self._standardise(raw)[0].to(torch.float16).cpu()
                    fresh[k] = e
                    if self.cfg.embed_cache_items > 0:
                        self._cache[k] = e
                    st["embedded_images"] = st.get("embedded_images", 0) + 1
                    st["image_tokens"] = st.get("image_tokens", 0) + int(m.sum())
                    del cap
            while len(self._cache) > self.cfg.embed_cache_items:
                self._cache.popitem(last=False)
        out = torch.stack([fresh[k] if k in fresh else self._cache[k] for k, _ in keyed], 0)
        st["embed_visual_s"] = st.get("embed_visual_s", 0.0) + time.time() - t0
        return out.to(self.device).to(torch.float32)

    def info(self) -> Dict[str, Any]:
        out = super().info()
        out.update(loader="qwen3_5", layer_types={t: self.layer_types.count(t) for t in sorted(set(self.layer_types))},
                   tap_layer_types=[self.layer_types[i] for i in self.tap_ids],
                   lora_targets_linear=list(self.cfg.lora_targets_linear))
        return out


def build_backbone(cfg: BackboneConfig, nn_cfg: Optional[NNConfig] = None, d_latent: int = 768,
                   device: Optional[str] = None, seed: int = 0) -> _Backbone:
    if cfg.name == "tiny":
        return TinyBackbone(cfg, nn_cfg, d_latent, device, seed)
    if getattr(cfg, "loader", "causal_lm") == "qwen3_5":
        return Qwen35Backbone(cfg, nn_cfg, d_latent, device, seed)
    return SemanticBackbone(cfg, nn_cfg, d_latent, device, seed)
