"""The message protocol between an evaluator and its separate LEARNER PROCESS (D6-106 O2 ruling; PHASE3_PREREG_DRAFT
section 6.2). Standard library and numpy only; imported by both sides.

During D3 verification and frozen evaluation, learner code (CAM's vendored code, the policy step of every fused arm)
runs in a separate process (`learners.remote_host`). Everything that crosses the boundary is a FRAME:

    MAGIC (4 bytes) | header length (uint32 LE) | header (JSON, UTF-8) | payload (raw array and blob bytes, in order)

The header names the op, its scalar ARGS (JSON: int, bool, str, None, and two declared JSON objects of `init`), its
ARRAYS (name, numpy dtype, shape, byte count; numbers and booleans only) and its BLOBS (name, byte count; only the
checkpoint bytes of `load`). There is no pickle, no path and no free-form object: a frame either matches SCHEMA
exactly or it is refused (ProtocolViolation) by the sender AND by the receiver.

What may reach a learner (evaluator -> learner frames):
* array fields: env.experience.LEARNER_BATCH_KEYS (grid, vec, first, action, reward, terminated, truncated, valid)
  plus `key`, the fused arm's per-tick action-sampling subkey (uint32[2], an opaque PRNG output; the in-process engine
  hands the policy the same subkey);
* the checkpoint bytes (`load`), the public world configuration the learner was trained with and the arm's own
  constructor spec (`init`; both JSON, checked to be the learner's own inputs);
* control scalars (slot ids, seeds of the learner's own initialisation, actor counts).
Never: world parameters or states, mechanism records, detector outputs, set ids, key labels, verdicts or paths.

What returns (learner -> evaluator): actions (and the fused policy's logp / value: its own outputs, LEARNER_BATCH_KEYS),
sha256 digests, small status scalars and, for `make_initial`, the learner's own initial checkpoint bytes (so that no
learner code runs in the evaluator even to regenerate an initial checkpoint).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct

import numpy as np

PROTOCOL = "crucible6.learner-process/v1"
MAGIC = b"C6LP"
MAX_HEADER = 1 << 20
MAX_ARRAY_BYTES = 1 << 30
MAX_BLOB_BYTES = 4 << 30

# keys a learner batch may carry (env.experience.LEARNER_BATCH_KEYS; duplicated here so that this module stays
# importable without the environment package; tests/test_o2_learner_process.py checks the two are identical)
LEARNER_BATCH_KEYS = frozenset({"grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid",
                                "init_hidden", "last_value", "last_grid", "last_vec", "utter", "terminated",
                                "truncated"})
SAMPLING_KEY = "key"            # the only array name outside LEARNER_BATCH_KEYS an evaluator may send
NUMERIC_KINDS = frozenset("biuf")

# op -> (args: {name: type spec}, arrays: {name: (dtype kinds, required)}, blobs: {name; "name?" = optional})
# type spec: "int", "bool", "str", "json", "int|none"
_TO_LEARNER = {
    "init": ({"protocol": "str", "config_json": "str", "arm_spec": "json", "jax_x64": "bool",
              "landlock": "bool"}, {}, ()),
    "load": ({"slot": "int", "seed": "int", "kind": "str", "sha256": "str"}, {}, ("checkpoint?",)),
    "unload": ({"slot": "int"}, {}, ()),
    "drop": ({"sha256": "str"}, {}, ()),
    "make_initial": ({"seed": "int"}, {}, ()),
    "fused_begin": ({"slot": "int", "n": "int"}, {}, ()),
    "fused_step": ({"slot": "int"}, {"grid": ("f", True), "vec": ("f", True), "first": ("b", True),
                                     "key": ("u", True)}, ()),
    "reset_episode_state": ({"slot": "int"}, {}, ()),
    "reset_trial_state": ({"slot": "int"}, {}, ()),
    "act": ({"slot": "int"}, {"grid": ("f", True), "vec": ("f", True)}, ()),
    "observe": ({"slot": "int", "replaced": "bool"},
                {"grid": ("f", True), "vec": ("f", True), "reward": ("f", True), "terminated": ("b", True),
                 "truncated": ("b", True), "valid": ("b", True), "action": ("iu", False)}, ()),
    "knowledge_sha256": ({"slot": "int"}, {}, ()),
    "stats": ({}, {}, ()),
    "close": ({}, {}, ()),
}
_FROM_LEARNER = {
    "ok": ({"slot": "int|none", "sha256": "str|none", "knowledge_sha256": "str|none", "kind": "str|none",
            "pid": "int|none", "protocol": "str|none", "core": "str|none", "action_kind": "str|none",
            "landlock_abi": "int|none", "n": "int|none", "stats": "json|none"},
           {"action": ("iu", False), "logp": ("f", False), "value": ("f", False),
            "communication_symbols": ("iu", False)}, ("checkpoint?",)),
    "error": ({"type": "str", "message": "str"}, {}, ()),
}
SCHEMA = {"to_learner": _TO_LEARNER, "from_learner": _FROM_LEARNER}


class ProtocolViolation(ValueError):
    """A frame outside the declared schema (refused before it is sent, and again when it is received)."""


class RemoteError(RuntimeError):
    """The learner process raised; `type_name` is the remote exception's class name."""

    def __init__(self, type_name: str, message: str):
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name


def allowed_array_names(direction: str) -> frozenset:
    return frozenset(n for _, arrays, _ in SCHEMA[direction].values() for n in arrays)


def _check_arg(op: str, name: str, spec: str, v) -> None:
    ok = False
    for s in spec.split("|"):
        if s == "none" and v is None:
            ok = True
        elif s == "int" and isinstance(v, int) and not isinstance(v, bool):
            ok = True
        elif s == "bool" and isinstance(v, bool):
            ok = True
        elif s == "str" and isinstance(v, str):
            ok = True
        elif s == "json" and isinstance(v, (dict, list)):
            ok = True
    if not ok:
        raise ProtocolViolation(f"{op}: argument {name!r} has type {type(v).__name__}, declared {spec}")


def validate(direction: str, header: dict) -> None:
    """Raise ProtocolViolation unless `header` matches SCHEMA[direction] exactly."""
    table = SCHEMA[direction]
    op = header.get("op")
    if op not in table:
        raise ProtocolViolation(f"undeclared op {op!r} ({direction})")
    if set(header) - {"op", "args", "arrays", "blobs"}:
        raise ProtocolViolation(f"{op}: undeclared header keys {sorted(set(header) - {'op', 'args', 'arrays', 'blobs'})}")
    a_spec, arr_spec, blob_spec = table[op]
    args = header.get("args", {})
    if not isinstance(args, dict):
        raise ProtocolViolation(f"{op}: args must be an object")
    extra = set(args) - set(a_spec)
    if extra:
        raise ProtocolViolation(f"{op}: undeclared arguments {sorted(extra)}")
    if direction == "to_learner":
        missing = set(a_spec) - set(args)
        if missing:
            raise ProtocolViolation(f"{op}: missing arguments {sorted(missing)}")
    for k, v in args.items():
        _check_arg(op, k, a_spec[k], v)
    seen = set()
    for a in header.get("arrays", []):
        name = a.get("name")
        if name not in arr_spec:
            raise ProtocolViolation(f"{op}: undeclared array {name!r}")
        if name in seen:
            raise ProtocolViolation(f"{op}: array {name!r} twice")
        seen.add(name)
        dt = np.dtype(a.get("dtype"))
        if dt.kind not in NUMERIC_KINDS or dt.kind not in arr_spec[name][0] or dt.hasobject:
            raise ProtocolViolation(f"{op}: array {name!r} dtype {dt} not in kinds {arr_spec[name][0]!r}")
        shape = a.get("shape")
        if not isinstance(shape, list) or not all(isinstance(x, int) and x >= 0 for x in shape):
            raise ProtocolViolation(f"{op}: array {name!r} has a bad shape")
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if a.get("nbytes") != n or n > MAX_ARRAY_BYTES:
            raise ProtocolViolation(f"{op}: array {name!r} byte count")
    required = {k for k, (_, req) in arr_spec.items() if req}
    if direction == "to_learner" and required - seen:
        raise ProtocolViolation(f"{op}: missing arrays {sorted(required - seen)}")
    bnames = [b.get("name") for b in header.get("blobs", [])]
    declared = {b.rstrip("?") for b in blob_spec}
    required = {b for b in blob_spec if not b.endswith("?")}
    if len(bnames) != len(set(bnames)) or set(bnames) - declared or (
            direction == "to_learner" and required - set(bnames)):
        raise ProtocolViolation(f"{op}: blobs {bnames} != declared {list(blob_spec)}")
    for b in header.get("blobs", []):
        if not isinstance(b.get("nbytes"), int) or not 0 <= b["nbytes"] <= MAX_BLOB_BYTES:
            raise ProtocolViolation(f"{op}: blob {b.get('name')!r} byte count")


# ------------------------------------------------------------------------------------------------ framing
def _write_all(fd: int, data) -> None:
    mv = memoryview(data).cast("B")
    while len(mv):
        n = os.write(fd, mv)
        mv = mv[n:]


def _read_exact(fd: int, n: int) -> bytearray:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = os.readv(fd, [mv[got:]])
        if k == 0:
            raise EOFError("learner-process channel closed")
        got += k
    return buf


def encode(op: str, args: dict | None = None, arrays: dict | None = None, blobs: dict | None = None):
    """(header dict, list of payload buffers). Arrays are sent C-contiguous with their own dtype (never cast)."""
    hdr = {"op": op, "args": dict(args or {}), "arrays": [], "blobs": []}
    bufs = []
    for name, a in (arrays or {}).items():
        a = np.ascontiguousarray(np.asarray(a))
        hdr["arrays"].append({"name": name, "dtype": a.dtype.str, "shape": [int(x) for x in a.shape],
                              "nbytes": int(a.nbytes)})
        bufs.append(a)
    for name, b in (blobs or {}).items():
        b = bytes(b)
        hdr["blobs"].append({"name": name, "nbytes": len(b)})
        bufs.append(b)
    return hdr, bufs


def send(fd: int, direction: str, op: str, args=None, arrays=None, blobs=None, audit=None) -> dict:
    hdr, bufs = encode(op, args, arrays, blobs)
    validate(direction, hdr)
    raw = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode()
    if len(raw) > MAX_HEADER:
        raise ProtocolViolation(f"{op}: header too large")
    if audit is not None:
        audit(direction, hdr, bufs)
    _write_all(fd, MAGIC + struct.pack("<I", len(raw)) + raw)
    for b in bufs:
        if len(memoryview(b).cast("B")):
            _write_all(fd, b)
    return hdr


def recv(fd: int, direction: str, audit=None):
    """(op, args, arrays {name: ndarray}, blobs {name: bytes}); validated against SCHEMA[direction]."""
    head = _read_exact(fd, 8)
    if bytes(head[:4]) != MAGIC:
        raise ProtocolViolation("bad frame magic")
    (n,) = struct.unpack("<I", bytes(head[4:]))
    if n > MAX_HEADER:
        raise ProtocolViolation("header too large")
    hdr = json.loads(bytes(_read_exact(fd, n)).decode())
    if not isinstance(hdr, dict):
        raise ProtocolViolation("header is not an object")
    validate(direction, hdr)
    arrays, blobs, bufs = {}, {}, []
    for a in hdr.get("arrays", []):
        data = _read_exact(fd, a["nbytes"])
        arr = np.frombuffer(data, dtype=np.dtype(a["dtype"])).reshape(a["shape"]) if a["nbytes"] else \
            np.zeros(a["shape"], np.dtype(a["dtype"]))
        arrays[a["name"]] = arr
        bufs.append(arr)
    for b in hdr.get("blobs", []):
        blobs[b["name"]] = bytes(_read_exact(fd, b["nbytes"]))
        bufs.append(blobs[b["name"]])
    if audit is not None:
        audit(direction, hdr, bufs)
    return hdr["op"], hdr.get("args", {}), arrays, blobs


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def schema_sha256() -> str:
    """sha256 of the declared schema (recorded with every transport block)."""
    norm = {d: {op: [sorted(a.items()), sorted((k, list(v)) for k, v in arr.items()), list(bl)]
                for op, (a, arr, bl) in t.items()} for d, t in SCHEMA.items()}
    return hashlib.sha256(json.dumps([PROTOCOL, norm], sort_keys=True).encode()).hexdigest()
