"""Canonical serialisation and hashing of world states and params (INTERFACE_CONTRACTS section 4).

Format "C6S1" (all header integers little-endian):

    b"C6S1"                     magic
    u32  schema_version         1 / 2 / 3 / 4 for v1 / v2 / v3 / v4 worlds (crucible6.config.schema_version(cfg))
    u32  n_fields
    per field, in schema order:
      u16 len(name)  name (ascii)
      u8  len(dtype) dtype name (numpy ``dtype.name``, e.g. "int32")
      u8  ndim       ndim x u64 dims
      u64 nbytes     raw array bytes, little-endian, C order

The byte string is a pure function of (schema version, field names/dtypes/shapes in schema order, values): no
pickle, no timestamps, no host-dependent padding. ``state_hash`` is the sha256 hex of ``serialize(state,
schema.state_fields(cfg))`` and is identical across processes, machines and backends for equal integer states.
v2 worlds (cfg.m2 set) serialise every v2 field (schema.state_fields appends them) under header version 2
(INTERFACE_CONTRACTS_v2 section 0); v1 bytes and hashes are unchanged.
Deserialisation refuses unknown schema versions, unknown dtypes, truncated or trailing bytes, and (when a schema
is given) any field name/dtype/shape mismatch.
"""
from __future__ import annotations

import functools
import hashlib
import struct
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..config import (SCHEMA_VERSION, SCHEMA_VERSION_V2, SCHEMA_VERSION_V3, SCHEMA_VERSION_V4, WorldConfig,
                      schema_version)
from .. import schema as _schema

MAGIC = b"C6S1"
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION,)          # what a generic (world-less) deserialize accepts
WORLD_SCHEMA_VERSIONS = (SCHEMA_VERSION, SCHEMA_VERSION_V2, SCHEMA_VERSION_V3, SCHEMA_VERSION_V4)   # per-world headers (config.schema_version(cfg))
ALLOWED_DTYPES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                  "float32", "float64")
_MAX_NDIM = 32

Schema = Sequence[tuple[str, str, tuple]]


class CanonError(ValueError):
    """A state/params dict does not match its schema, or a blob is not a valid C6S1 serialisation."""


def _check_schema(schema: Schema) -> None:
    seen = set()
    for entry in schema:
        name, dtype, shape = entry
        if name in seen:
            raise CanonError(f"duplicate field {name!r} in schema")
        seen.add(name)
        if dtype not in ALLOWED_DTYPES:
            raise CanonError(f"field {name!r}: dtype {dtype!r} not allowed")
        if not name.isascii() or not name or len(name) > 0xFFFF:
            raise CanonError(f"field name {name!r} must be non-empty ascii")


def _as_field(name: str, value, dtype: str, shape: tuple, want: np.dtype) -> np.ndarray:
    """Exact-dtype, exact-shape view of ``value``. Python ints (not numpy values) are accepted for 0-d fields and
    converted if representable; numpy/jax arrays must already have the schema dtype (a wrong dtype is a backend
    bug that hashing must not hide)."""
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, (bool, int)) and not isinstance(value, np.generic) and shape == ():
        if want.kind in "iu":
            info = np.iinfo(want)
            if not (info.min <= int(value) <= info.max):
                raise CanonError(f"field {name!r}: value {value} out of range for {dtype}")
        return np.asarray(value, dtype=want)
    else:
        arr = np.asarray(value)
    if arr.dtype != want and arr.dtype.name != dtype:
        raise CanonError(f"field {name!r}: dtype {arr.dtype.name} != schema {dtype}")
    if arr.shape != shape:
        raise CanonError(f"field {name!r}: shape {tuple(arr.shape)} != schema {tuple(shape)}")
    return arr


_LE_NATIVE = np.little_endian


def _le_bytes(arr: np.ndarray, want: np.dtype):
    """Little-endian C-order buffer of ``arr`` (zero-copy when it already is one)."""
    if arr.size == 0:
        return b""
    if not (_LE_NATIVE and arr.dtype == want and arr.flags.c_contiguous):
        arr = np.ascontiguousarray(arr, dtype=want.newbyteorder("<"))
    return arr


@functools.lru_cache(maxsize=256)
def _compile(schema: tuple, version: int = SCHEMA_VERSION) -> tuple:
    """Per-schema constants: the file header and, per field, (name, dtype name, shape, numpy dtype, header)."""
    _check_schema(schema)
    out = []
    for name, dtype, shape in schema:
        want = np.dtype(dtype)
        nb, db = name.encode("ascii"), dtype.encode("ascii")
        head = struct.pack("<H", len(nb)) + nb + struct.pack("<B", len(db)) + db
        head += struct.pack("<B", len(shape)) + b"".join(struct.pack("<Q", int(d)) for d in shape)
        head += struct.pack("<Q", int(np.prod(shape, dtype=np.int64)) * want.itemsize)
        out.append((name, dtype, shape, want, head))
    names = frozenset(n for n, _, _ in schema)
    if version not in WORLD_SCHEMA_VERSIONS:
        raise CanonError(f"unsupported schema version {version}")
    return MAGIC + struct.pack("<II", version, len(schema)), tuple(out), names


def _freeze(schema: Schema) -> tuple:
    if isinstance(schema, tuple):
        try:
            hash(schema)
            return schema
        except TypeError:
            pass
    return tuple((n, d, tuple(int(x) for x in s)) for n, d, s in schema)


def iter_pieces(fields: Mapping[str, object], schema: Schema, version: int = SCHEMA_VERSION) -> Iterator[bytes]:
    """The serialisation as a sequence of buffers (``b"".join`` of them is ``serialize``)."""
    header, comp, names = _compile(_freeze(schema), version)
    if len(fields) != len(names) or not names.issuperset(fields):
        extra = set(fields) - names
        missing = [c[0] for c in comp if c[0] not in fields]
        raise CanonError(f"field mismatch: missing={missing} unexpected={sorted(extra)}")
    pieces = [header]
    for name, dtype, shape, want, head in comp:
        if name not in fields:
            raise CanonError(f"field mismatch: missing=[{name!r}]")
        arr = _as_field(name, fields[name], dtype, shape, want)
        pieces.append(head)
        pieces.append(_le_bytes(arr, want))
    return iter(pieces)


def serialize(fields: Mapping[str, object], schema: Schema, version: int = SCHEMA_VERSION) -> bytes:
    return b"".join(iter_pieces(fields, schema, version))


def digest(fields: Mapping[str, object], schema: Schema, version: int = SCHEMA_VERSION) -> str:
    """sha256 hex of ``serialize(fields, schema, version)``."""
    return hashlib.sha256(b"".join(iter_pieces(fields, schema, version))).hexdigest()


def digest_bytes(fields: Mapping[str, object], schema: Schema, version: int = SCHEMA_VERSION) -> bytes:
    return hashlib.sha256(b"".join(iter_pieces(fields, schema, version))).digest()


def deserialize(blob: bytes, schema: Schema | None = None, version: int | None = None) -> dict[str, np.ndarray]:
    """Parse a C6S1 byte string into a dict of fresh, writable, native-endian arrays (in serialised order).

    With ``schema``, the blob must contain exactly the schema's fields, in order, with equal dtypes and shapes.
    With ``version`` (the world-specific helpers pass ``schema_version(cfg)``), the header must carry exactly that
    version; without it only SUPPORTED_SCHEMA_VERSIONS are accepted."""
    mv = memoryview(blob)
    if len(mv) < 12 or bytes(mv[:4]) != MAGIC:
        raise CanonError("not a C6S1 blob (bad magic)")
    expected, (version, n_fields) = version, struct.unpack_from("<II", mv, 4)
    if expected is None and version not in SUPPORTED_SCHEMA_VERSIONS:
        raise CanonError(f"unsupported schema version {version} (supported: {SUPPORTED_SCHEMA_VERSIONS})")
    if expected is not None and version != expected:
        raise CanonError(f"schema version {version} != expected {expected} for this world")
    if schema is not None:
        schema = [(n, d, tuple(s)) for n, d, s in schema]
        _check_schema(schema)
        if n_fields != len(schema):
            raise CanonError(f"field count {n_fields} != schema {len(schema)}")
    off = 12
    out: dict[str, np.ndarray] = {}

    def take(n: int) -> memoryview:
        nonlocal off
        if off + n > len(mv):
            raise CanonError("truncated C6S1 blob")
        piece = mv[off:off + n]
        off += n
        return piece

    for i in range(n_fields):
        (ln,) = struct.unpack("<H", take(2))
        try:
            name = bytes(take(ln)).decode("ascii")
            (ld,) = struct.unpack("<B", take(1))
            dtype = bytes(take(ld)).decode("ascii")
        except UnicodeDecodeError as e:
            raise CanonError(f"non-ascii field header at field {i}") from e
        if dtype not in ALLOWED_DTYPES:
            raise CanonError(f"field {name!r}: dtype {dtype!r} not allowed")
        (ndim,) = struct.unpack("<B", take(1))
        if ndim > _MAX_NDIM:
            raise CanonError(f"field {name!r}: ndim {ndim} too large")
        shape = tuple(struct.unpack("<Q", take(8))[0] for _ in range(ndim))
        (nbytes,) = struct.unpack("<Q", take(8))
        dt = np.dtype(dtype)
        if nbytes != int(np.prod(shape, dtype=np.int64)) * dt.itemsize:
            raise CanonError(f"field {name!r}: nbytes {nbytes} inconsistent with {dtype}{list(shape)}")
        if name in out:
            raise CanonError(f"duplicate field {name!r} in blob")
        if schema is not None:
            sn, sd, ss = schema[i]
            if (name, dtype, shape) != (sn, sd, ss):
                raise CanonError(f"field {i}: blob has ({name}, {dtype}, {list(shape)}), schema expects "
                                 f"({sn}, {sd}, {list(ss)})")
        raw = take(nbytes)
        arr = np.frombuffer(raw, dtype=dt.newbyteorder("<"), count=int(np.prod(shape, dtype=np.int64)))
        out[name] = arr.astype(dt, copy=True).reshape(shape)
    if off != len(mv):
        raise CanonError(f"{len(mv) - off} trailing bytes after C6S1 blob")
    return out


def header_version(blob: bytes) -> int:
    if len(blob) < 8 or bytes(blob[:4]) != MAGIC:
        raise CanonError("not a C6S1 blob (bad magic)")
    return struct.unpack_from("<I", blob, 4)[0]


# ------------------------------------------------------------------ world-specific schemas and hashes
@functools.lru_cache(maxsize=64)
def _state_schema_cached(cfg: WorldConfig) -> tuple:
    return tuple((n, d, tuple(s)) for n, d, s in _schema.state_fields(cfg))


def state_schema(cfg: WorldConfig) -> tuple:
    return _state_schema_cached(cfg)


def params_schema(cfg: WorldConfig, params: Mapping[str, object] | None = None, *, n_reactions: int | None = None,
                  n_sources: int | None = None) -> list[tuple[str, str, tuple]]:
    """Param schema; the drawn reaction count R and source count S are read from the params' own shapes (R may be
    below the budget when fewer atom-conserving candidates exist, so it is not a function of cfg alone)."""
    if n_reactions is None:
        if params is None:
            raise CanonError("params_schema needs params or n_reactions")
        n_reactions = int(np.shape(params["rx_reactants"])[0])
    if n_sources is None:
        n_sources = int(np.shape(params["src_species"])[0]) if params is not None else int(cfg.n_sources)
    return _schema.param_fields(cfg, n_reactions, n_sources)


def serialize_state(state: Mapping[str, object], cfg: WorldConfig) -> bytes:
    return serialize(state, state_schema(cfg), schema_version(cfg))


def deserialize_state(blob: bytes, cfg: WorldConfig) -> dict[str, np.ndarray]:
    return deserialize(blob, state_schema(cfg), schema_version(cfg))


def serialize_params(params: Mapping[str, object], cfg: WorldConfig) -> bytes:
    return serialize(params, params_schema(cfg, params), schema_version(cfg))


def deserialize_params(blob: bytes, cfg: WorldConfig) -> dict[str, np.ndarray]:
    """Params blobs carry R and S in their shapes; read them from the blob, then check against the schema."""
    raw = deserialize(blob, version=schema_version(cfg))
    if "rx_reactants" not in raw or "src_species" not in raw:
        raise CanonError("params blob lacks rx_reactants/src_species")
    return deserialize(blob, params_schema(cfg, raw), schema_version(cfg))


def state_hash(state: Mapping[str, object], cfg: WorldConfig) -> str:
    """sha256 hex of serialize(state, schema.state_fields(cfg)) (header version = schema_version(cfg))."""
    return digest(state, state_schema(cfg), schema_version(cfg))


def state_digest(state: Mapping[str, object], cfg: WorldConfig) -> bytes:
    """The raw 32-byte form of ``state_hash`` (what trace level 3 stores per tick)."""
    return digest_bytes(state, state_schema(cfg), schema_version(cfg))


def params_hash(params: Mapping[str, object], cfg: WorldConfig) -> str:
    return digest(params, params_schema(cfg, params), schema_version(cfg))


def layout(schema: Iterable[tuple[str, str, tuple]]) -> list[list]:
    """JSON-able [name, dtype, shape] list (recorded in run manifests)."""
    return [[n, d, list(s)] for n, d, s in schema]


__all__ = ["MAGIC", "SUPPORTED_SCHEMA_VERSIONS", "WORLD_SCHEMA_VERSIONS", "CanonError", "serialize", "deserialize", "digest",
           "state_hash", "state_digest", "params_hash", "state_schema", "params_schema", "serialize_state",
           "deserialize_state", "serialize_params", "deserialize_params", "header_version", "layout"]
