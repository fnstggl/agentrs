"""Pickle-free message framing between the evaluator and the learner process (PROTOCOL §2).

Why not pickle / multiprocessing: unpickling data produced by the learner process would let a learner execute code
inside the evaluator process (and read sealed seeds, targets, scores). Every message is therefore a JSON tree plus raw
numeric array buffers; decoding never executes anything and accepts only numeric / bool numpy dtypes.

Frame: b"CLRX" | uint64-LE header length | header (UTF-8 JSON) | concatenated array bytes.
Floats are carried as exact hex strings (bit-exact round trip, NaN/inf allowed).
"""
from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

import numpy as np

MAGIC = b"CLRX"
MAX_FRAME = 4 << 30                        # refuse frames above 4 GiB (memory-exhaustion guard)
_ALLOWED_KINDS = set("biufc")              # bool, int, uint, float, complex — never object / void / str


class CodecError(RuntimeError):
    pass


def _enc(o: Any, bufs: list[bytes], off: list[int]) -> Any:
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if not isinstance(k, str):
                raise CodecError(f"message keys must be str, got {type(k).__name__}")
            out[k] = _enc(v, bufs, off)
        return {"d": out}
    if isinstance(o, (list, tuple)):
        return {"l": [_enc(v, bufs, off) for v in o]}
    if isinstance(o, np.ndarray):
        if o.dtype.kind not in _ALLOWED_KINDS:
            raise CodecError(f"array dtype {o.dtype} not allowed on the wire")
        a = np.ascontiguousarray(o)
        b = a.tobytes()
        node = {"a": [a.dtype.str, list(a.shape), off[0], len(b)]}
        bufs.append(b)
        off[0] += len(b)
        return node
    if isinstance(o, np.generic):
        return _enc(o.item(), bufs, off)
    if isinstance(o, bool):
        return {"b": o}
    if isinstance(o, int):
        return {"i": str(o)}
    if isinstance(o, float):
        return {"f": o.hex()}
    if isinstance(o, str):
        return {"s": o}
    if o is None:
        return {"n": 1}
    raise CodecError(f"type {type(o).__name__} cannot be sent (allowed: dict/list/ndarray/scalars/str/None)")


def encode(msg: Any) -> bytes:
    bufs: list[bytes] = []
    tree = _enc(msg, bufs, [0])
    head = json.dumps(tree, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<Q", len(head)) + head + b"".join(bufs)


def _dec(n: Any, payload: memoryview) -> Any:
    if not isinstance(n, dict) or len(n) != 1:
        raise CodecError("malformed node")
    (t, v), = n.items()
    if t == "d":
        return {str(k): _dec(x, payload) for k, x in v.items()}
    if t == "l":
        return [_dec(x, payload) for x in v]
    if t == "a":
        dt_s, shape, off, nb = v
        dt = np.dtype(dt_s)
        if dt.kind not in _ALLOWED_KINDS or dt.hasobject:
            raise CodecError(f"array dtype {dt_s} not allowed")
        shape = tuple(int(s) for s in shape)
        if any(s < 0 for s in shape) or int(np.prod(shape, dtype=np.int64)) * dt.itemsize != nb:
            raise CodecError("array size mismatch")
        if off < 0 or off + nb > len(payload):
            raise CodecError("array out of bounds")
        return np.frombuffer(payload[off:off + nb], dtype=dt).reshape(shape).copy()
    if t == "b":
        return bool(v)
    if t == "i":
        return int(v)
    if t == "f":
        return float.fromhex(v)
    if t == "s":
        return str(v)
    if t == "n":
        return None
    raise CodecError(f"unknown node type {t!r}")


def decode(frame: bytes) -> Any:
    if frame[:4] != MAGIC:
        raise CodecError("bad magic")
    (hl,) = struct.unpack("<Q", frame[4:12])
    head = frame[12:12 + hl]
    payload = memoryview(frame)[12 + hl:]
    return _dec(json.loads(head.decode()), payload)


def _read_exact(f: BinaryIO, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = f.read(n - got)
        if not b:
            raise EOFError("stream closed")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def write_msg(f: BinaryIO, msg: Any) -> None:
    data = encode(msg)
    f.write(struct.pack("<Q", len(data)))
    f.write(data)
    f.flush()


def read_msg(f: BinaryIO) -> Any:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    if n > MAX_FRAME:
        raise CodecError(f"frame of {n} bytes exceeds the limit")
    return decode(_read_exact(f, n))
