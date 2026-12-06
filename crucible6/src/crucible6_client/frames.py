"""C6F1 frames: a JSON header plus raw little-endian arrays (ISOLATION_DESIGN.md section 4; D6-13). Never pickle.

    frame   = MAGIC (4 bytes, b"C6F1") | header length (u32 little-endian) | header | payload
    header  = canonical UTF-8 JSON object: {"op": str, ..., "arrays": [{"name", "dtype", "shape", "nbytes"}, ...]}
    payload = the arrays' bytes, little-endian, C order, concatenated in header order

The decoder executes nothing: it parses bounded JSON (no NaN/Infinity, nesting depth <= MAX_DEPTH, no duplicate
keys, header <= MAX_HEADER bytes), accepts only allow-listed numeric dtypes (no object, string or structured
dtypes), checks every array's shape against its byte count and the whole frame against the caller's bound, and
builds arrays with ``numpy.frombuffer`` on a private copy. A violation raises `FrameError`; `FrameError.fatal` says
whether the stream is still in step (a well-delimited frame with a bad header or array: the reader may answer and
continue) or not (bad magic, oversized or truncated frame: the reader must close the channel).

This module is part of the client package `crucible6_client`, the only Crucible code a learner process can import;
the simulator, the evaluator and the launcher use the same module.
"""
from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = b"C6F1"
MAX_HEADER = 64 * 1024
MAX_DEPTH = 16
MAX_DIMS = 6
MAX_ARRAYS = 4096
DTYPES = ("|b1", "|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8", "<f4", "<f8")


class FrameError(ValueError):
    def __init__(self, msg: str, fatal: bool = False):
        super().__init__(msg)
        self.fatal = bool(fatal)


def _reject_constant(c):
    raise FrameError(f"non-finite number {c} in a header")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise FrameError(f"duplicate key {k!r} in a header")
        out[k] = v
    return out


def _depth(x, d=0):
    if d > MAX_DEPTH:
        raise FrameError(f"header nested deeper than {MAX_DEPTH}")
    if isinstance(x, dict):
        for v in x.values():
            _depth(v, d + 1)
    elif isinstance(x, list):
        for v in x:
            _depth(v, d + 1)


def _dtype_str(a: np.ndarray) -> str:
    s = a.dtype.str
    if s not in DTYPES:
        raise FrameError(f"dtype {s} is not allowed on the wire")
    return s


def encode(header: dict, arrays: dict | None = None) -> bytes:
    """One frame. `arrays` maps names to arrays (converted to little-endian C order)."""
    h = dict(header)
    descs, chunks = [], []
    for name, arr in (arrays or {}).items():
        a = np.asarray(arr)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        a = np.asarray(a, order="C")                 # (ascontiguousarray would turn a 0-d array into 1-d)
        descs.append({"name": str(name), "dtype": _dtype_str(a), "shape": [int(n) for n in a.shape],
                      "nbytes": int(a.nbytes)})
        chunks.append(a.tobytes())
    h["arrays"] = descs
    hb = json.dumps(h, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode()
    if len(hb) > MAX_HEADER:
        raise FrameError(f"header of {len(hb)} bytes exceeds {MAX_HEADER}")
    return MAGIC + struct.pack("<I", len(hb)) + hb + b"".join(chunks)


def _read_exact(sock, n: int) -> bytes:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise FrameError("the channel closed inside a frame" if got else "the channel closed", fatal=True)
        got += k
    return bytes(buf)


def parse_header(hb: bytes) -> dict:
    try:
        h = json.loads(hb.decode("utf-8"), parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except FrameError:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as e:
        raise FrameError(f"header is not JSON: {type(e).__name__}")
    if not isinstance(h, dict) or not isinstance(h.get("op"), str):
        raise FrameError("a header is a JSON object with a string 'op'")
    _depth(h)
    descs = h.get("arrays", [])
    if not isinstance(descs, list) or len(descs) > MAX_ARRAYS:
        raise FrameError("'arrays' must be a list of descriptors")
    for d in descs:
        if not (isinstance(d, dict) and set(d) == {"name", "dtype", "shape", "nbytes"}
                and isinstance(d["name"], str) and isinstance(d["dtype"], str) and isinstance(d["shape"], list)
                and isinstance(d["nbytes"], int) and not isinstance(d["nbytes"], bool) and d["nbytes"] >= 0):
            raise FrameError("malformed array descriptor")
        if d["dtype"] not in DTYPES:
            raise FrameError(f"dtype {d['dtype']!r} is not allowed on the wire")
        sh = d["shape"]
        if len(sh) > MAX_DIMS or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in sh):
            raise FrameError("malformed array shape")
    return h


def recv(sock, max_frame: int) -> tuple[dict, dict]:
    """Read one frame from a stream socket: (header, {name: array}). Raises FrameError."""
    pre = _read_exact(sock, 8)
    if pre[:4] != MAGIC:
        raise FrameError("bad frame magic", fatal=True)
    hlen = struct.unpack("<I", pre[4:])[0]
    if hlen > MAX_HEADER or 8 + hlen > max_frame:
        raise FrameError(f"header length {hlen} exceeds the bound", fatal=True)
    hb = _read_exact(sock, hlen)
    try:
        h = parse_header(hb)
    except FrameError as e:
        raise FrameError(str(e), fatal=True)        # the payload length is unknown: the stream is out of step
    descs = h.get("arrays", [])
    total = sum(d["nbytes"] for d in descs)
    if 8 + hlen + total > max_frame:
        raise FrameError(f"frame of {8 + hlen + total} bytes exceeds the bound {max_frame}", fatal=True)
    payload = _read_exact(sock, total) if total else b""
    arrays, off = {}, 0
    bad = None
    for d in descs:
        dt = np.dtype(d["dtype"])
        n = int(np.prod(d["shape"], dtype=np.int64)) if d["shape"] else 1
        if n * dt.itemsize != d["nbytes"]:
            bad = bad or f"array {d['name']!r}: shape {d['shape']} does not match {d['nbytes']} bytes"
        elif d["name"] in arrays:
            bad = bad or f"duplicate array {d['name']!r}"
        else:
            arrays[d["name"]] = np.frombuffer(bytearray(payload[off:off + d["nbytes"]]),
                                              dtype=dt).reshape(tuple(d["shape"]))
        off += d["nbytes"]
    if bad:
        raise FrameError(bad)                       # the whole frame was consumed: the stream is still in step
    return h, arrays


def send(sock, header: dict, arrays: dict | None = None) -> int:
    data = encode(header, arrays)
    sock.sendall(data)
    return len(data)
