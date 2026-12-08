"""Helpers of the CAM adapter: exact aten-level FLOP counting, an adapter-owned RNG context and a deterministic
checkpoint codec (msgpack with sorted keys; save -> load -> save is byte-identical)."""
from __future__ import annotations

import contextlib

import msgpack
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry


def _sdpa_cpu(query, key, value, *a, **k) -> int:
    """aten._scaled_dot_product_flash_attention_for_cpu: Q K^T and P V, q [B, h, Lq, dk], k / v [B, h, Lk, d]."""
    b, h, lq, dk = query.shape
    lk, dv = key.shape[-2], value.shape[-1]
    return 2 * b * h * lq * lk * dk + 2 * b * h * lq * lk * dv


def _sdpa_cpu_backward(grad_out, query, key, value, *a, **k) -> int:
    return 2 * _sdpa_cpu(query, key, value)                   # dS = dO V^T, dV = P^T dO, dQ = dS K, dK = dS^T Q


def _encoder_layer_fwd(src, embed_dim, num_heads, qkv_weight, qkv_bias, proj_weight, proj_bias, *a, **k) -> int:
    """aten._transformer_encoder_layer_fwd (nn.TransformerEncoderLayer's inference fast path; dense src [B, L, d]):
    fused QKV, attention (full L x L, padding masked), output projection, two FFN matmuls."""
    b, length, d = src.shape
    ffn_w1 = a[7] if len(a) > 7 else k["ffn_weight_1"]       # positional after norm_bias_2
    dff = ffn_w1.shape[0]
    return 2 * b * length * d * (3 * d) + 4 * b * length * length * d + 2 * b * length * d * d + 4 * b * length * d * dff


_EXTRA = {torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: _sdpa_cpu,
          torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward: _sdpa_cpu_backward,
          torch.ops.aten._transformer_encoder_layer_fwd: _encoder_layer_fwd}


class FlopCounter(TorchDispatchMode):
    """Counts the FLOPs of every matmul / convolution / attention aten op executed inside the context (forward and
    backward), using torch's own per-op formulas (torch.utils.flop_counter.flop_registry) plus the CPU attention and
    encoder-layer fast-path kernels that registry lacks (_EXTRA). Unlike torch.utils.flop_counter.FlopCounterMode it
    does no module tracking, so it also works under no_grad. Ops handled here are not decomposed further (the mode is
    off inside a handled op), so nothing is counted twice."""

    def __init__(self):
        super().__init__()
        self.flops = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        pkt = func._overloadpacket
        if pkt in flop_registry:
            self.flops += int(flop_registry[pkt](*args, **kwargs, out_val=out))
        elif pkt in _EXTRA:
            self.flops += int(_EXTRA[pkt](*args, **kwargs))
        return out


@contextlib.contextmanager
def counting(enabled: bool = True):
    fc = FlopCounter()
    if not enabled:
        yield fc
        return
    with fc:
        yield fc


class OwnRNG:
    """The adapter's own torch / numpy global-RNG streams. sl samples from torch's global generator
    (torch.distributions, torch.bernoulli) and permutes minibatches with numpy's global RNG; `with rng:` swaps the
    adapter's streams in and restores the caller's afterwards, so the adapter is reproducible and checkpointable
    without disturbing anything else in the process."""

    def __init__(self, seed: int):
        g = torch.Generator()
        g.manual_seed(int(seed))
        self.torch_state = g.get_state()
        self.np_state = np.random.RandomState(int(seed) % (2 ** 32)).get_state()

    def __enter__(self):
        self._saved = (torch.get_rng_state(), np.random.get_state())
        torch.set_rng_state(self.torch_state)
        np.random.set_state(self.np_state)
        return self

    def __exit__(self, *exc):
        self.torch_state = torch.get_rng_state()
        self.np_state = np.random.get_state()
        torch.set_rng_state(self._saved[0])
        np.random.set_state(self._saved[1])
        self._saved = None
        return False

    def to_tree(self) -> dict:
        name, keys, pos, has_gauss, cached = self.np_state
        return {"torch": self.torch_state.clone(), "np_name": str(name), "np_keys": np.asarray(keys),
                "np_pos": int(pos), "np_has_gauss": int(has_gauss), "np_cached": float(cached)}

    def from_tree(self, t: dict) -> None:
        self.torch_state = t["torch"].clone()
        self.np_state = (t["np_name"], np.asarray(t["np_keys"], np.uint32), int(t["np_pos"]),
                         int(t["np_has_gauss"]), float(t["np_cached"]))


# ---------------------------------------------------------------------------------------------- checkpoint codec
_T, _A, _TUP = "__torch__", "__ndarray__", "__tuple__"


def _enc(x):
    if isinstance(x, torch.Tensor):
        a = x.detach().cpu().contiguous()
        return {_T: str(a.dtype).replace("torch.", ""), "shape": list(a.shape), "data": a.numpy().tobytes()}
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return {_A: a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}
    if isinstance(x, dict):
        keys = list(x)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError(f"checkpoint dict keys must be str: {keys[:4]}")
        return {k: _enc(x[k]) for k in sorted(keys)}
    if isinstance(x, tuple):
        return {_TUP: [_enc(v) for v in x]}
    if isinstance(x, list):
        return [_enc(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    if x is None or isinstance(x, (str, bytes)):
        return x
    raise TypeError(f"cannot checkpoint {type(x).__name__}")


_TORCH_DT = {"float32": torch.float32, "float64": torch.float64, "int64": torch.int64, "int32": torch.int32,
             "bool": torch.bool, "uint8": torch.uint8, "float16": torch.float16, "int16": torch.int16}


def _dec(x):
    if isinstance(x, dict):
        if _T in x:
            dt = _TORCH_DT[x[_T]]
            npdt = torch.empty((), dtype=dt).numpy().dtype
            a = np.frombuffer(x["data"], dtype=npdt).reshape(x["shape"]).copy()
            return torch.from_numpy(a)
        if _A in x:
            return np.frombuffer(x["data"], dtype=np.dtype(x[_A])).reshape(x["shape"]).copy()
        if _TUP in x:
            return tuple(_dec(v) for v in x[_TUP])
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_dec(v) for v in x]
    return x


def pack(tree) -> bytes:
    return msgpack.packb(_enc(tree), use_bin_type=True)


def unpack(data: bytes):
    return _dec(msgpack.unpackb(data, raw=False, strict_map_key=True))
