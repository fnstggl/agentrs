"""kernel.canon: C6S1 canonical serialisation, schema checks, hash stability (INTERFACE_CONTRACTS section 4)."""
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import SCHEMA_VERSION, WorldConfig
from crucible6.kernel import canon
from crucible6.kernel.canon import CanonError
from crucible6.kernel.testing import dummy_world, small_config

SRC = Path(__file__).resolve().parents[1] / "src"


def _all_types_schema():
    sch = []
    for i, dt in enumerate(canon.ALLOWED_DTYPES):
        for j, shape in enumerate([(), (5,), (2, 3, 4), (0,), (3, 0, 2)]):
            sch.append((f"f_{dt}_{j}", dt, shape))
    return sch


def _fill(sch, seed=0):
    r = np.random.default_rng(seed)
    out = {}
    for name, dt, shape in sch:
        d = np.dtype(dt)
        if d.kind == "b":
            v = r.integers(0, 2, size=shape).astype(bool)
        elif d.kind in "iu":
            info = np.iinfo(d)
            v = r.integers(info.min, info.max, size=shape, dtype=d, endpoint=True)
        else:
            v = r.standard_normal(size=shape).astype(d)
        out[name] = v
    return out


def test_round_trip_every_dtype_and_shape():
    sch = _all_types_schema()
    f = _fill(sch)
    blob = canon.serialize(f, sch)
    g = canon.deserialize(blob, sch)
    assert list(g) == [n for n, _, _ in sch]
    for name, dt, shape in sch:
        assert g[name].dtype == np.dtype(dt) and g[name].shape == shape
        assert g[name].tobytes() == f[name].tobytes()
        assert g[name].flags.writeable and g[name].flags.c_contiguous
    # self-describing parse (no schema) gives the same fields
    h = canon.deserialize(blob)
    assert all(np.array_equal(h[k], g[k]) for k in g)
    # extreme integer values survive
    sch2 = [("lo", "int64", (2,)), ("hi", "uint64", (1,)), ("i32", "int32", (2,))]
    f2 = {"lo": np.array([np.iinfo(np.int64).min, -1], np.int64), "hi": np.array([2**64 - 1], np.uint64),
          "i32": np.array([np.iinfo(np.int32).min, np.iinfo(np.int32).max], np.int32)}
    g2 = canon.deserialize(canon.serialize(f2, sch2), sch2)
    assert all(np.array_equal(g2[k], f2[k]) for k in f2)


def test_state_and_params_round_trip_with_world_schema():
    cfg = small_config()
    params, state = dummy_world(cfg, 11)
    s2 = canon.deserialize_state(canon.serialize_state(state, cfg), cfg)
    p2 = canon.deserialize_params(canon.serialize_params(params, cfg), cfg)
    for d1, d2 in ((state, s2), (params, p2)):
        assert list(d2) == list(d1)
        for k in d1:
            assert d2[k].dtype == d1[k].dtype and np.array_equal(d2[k], d1[k])
    assert canon.state_hash(s2, cfg) == canon.state_hash(state, cfg)
    assert canon.params_hash(p2, cfg) == canon.params_hash(params, cfg)
    assert canon.state_hash(state, cfg) == hashlib.sha256(canon.serialize_state(state, cfg)).hexdigest()
    assert canon.state_digest(state, cfg).hex() == canon.state_hash(state, cfg)
    # params with fewer drawn reactions than the budget: R is read from the params
    p3, _ = dummy_world(cfg, 11, n_reactions=2)
    assert canon.deserialize_params(canon.serialize_params(p3, cfg), cfg)["rx_reactants"].shape[0] == 2


def test_header_layout_is_as_specified():
    sch = [("tick", "int64", ()), ("g", "int32", (2, 3))]
    f = {"tick": np.int64(7), "g": np.arange(6, dtype=np.int32).reshape(2, 3)}
    b = canon.serialize(f, sch)
    exp = b"C6S1" + struct.pack("<II", SCHEMA_VERSION, 2)
    exp += struct.pack("<H", 4) + b"tick" + struct.pack("<B", 5) + b"int64" + struct.pack("<B", 0)
    exp += struct.pack("<Q", 8) + struct.pack("<q", 7)
    exp += struct.pack("<H", 1) + b"g" + struct.pack("<B", 5) + b"int32" + struct.pack("<B", 2)
    exp += struct.pack("<QQ", 2, 3) + struct.pack("<Q", 24) + struct.pack("<6i", *range(6))
    assert b == exp


def test_representation_independence():
    """Byte order, memory layout and Python-int scalars do not change the canonical bytes."""
    sch = [("tick", "int64", ()), ("g", "int32", (3, 4))]
    g = np.arange(12, dtype=np.int32).reshape(3, 4) - 5
    base = canon.serialize({"tick": np.asarray(3, np.int64), "g": g}, sch)
    big = g.astype(">i4")
    assert big.dtype.name == "int32"
    fort = np.asfortranarray(g)
    strided = np.arange(24, dtype=np.int32).reshape(3, 8)[:, ::2] * 0 + g
    for gg in (big, fort, strided):
        assert canon.serialize({"tick": 3, "g": gg}, sch) == base


@pytest.mark.parametrize("mutate,msg", [
    (lambda f, s: f.pop("g"), "missing"),
    (lambda f, s: f.__setitem__("extra", np.zeros(1, np.int32)), "unexpected"),
    (lambda f, s: f.__setitem__("g", f["g"].astype(np.int64)), "dtype"),
    (lambda f, s: f.__setitem__("g", f["g"].reshape(4, 3)), "shape"),
    (lambda f, s: f.__setitem__("tick", 2**63), "range"),
    (lambda f, s: f.__setitem__("tick", np.int32(5)), "dtype"),
])
def test_serialize_refuses_field_mismatch(mutate, msg):
    sch = [("tick", "int64", ()), ("g", "int32", (3, 4))]
    f = {"tick": np.int64(1), "g": np.zeros((3, 4), np.int32)}
    mutate(f, sch)
    with pytest.raises(CanonError, match=msg):
        canon.serialize(f, sch)


def test_deserialize_refuses_bad_blobs():
    sch = [("tick", "int64", ()), ("g", "int32", (3, 4))]
    f = {"tick": np.int64(1), "g": np.ones((3, 4), np.int32)}
    b = canon.serialize(f, sch)
    with pytest.raises(CanonError, match="magic"):
        canon.deserialize(b"C6S2" + b[4:], sch)
    bad_ver = b[:4] + struct.pack("<I", SCHEMA_VERSION + 1) + b[8:]
    with pytest.raises(CanonError, match="schema version"):
        canon.deserialize(bad_ver, sch)
    with pytest.raises(CanonError, match="truncated"):
        canon.deserialize(b[:-1], sch)
    with pytest.raises(CanonError, match="trailing"):
        canon.deserialize(b + b"\0", sch)
    with pytest.raises(CanonError, match="field count"):
        canon.deserialize(b, sch[:1])
    with pytest.raises(CanonError, match="schema expects"):
        canon.deserialize(b, [("tick", "int64", ()), ("g", "int32", (4, 3))])
    with pytest.raises(CanonError, match="schema expects"):
        canon.deserialize(b, [("tick", "int64", ()), ("h", "int32", (3, 4))])
    with pytest.raises(CanonError, match="schema expects"):
        canon.deserialize(b, [("tick", "int64", ()), ("g", "uint32", (3, 4))])
    # a state blob of one config is refused by another config's schema
    c1, c2 = small_config(), small_config(width=9)
    _, s = dummy_world(c1, 1)
    with pytest.raises(CanonError):
        canon.deserialize_state(canon.serialize_state(s, c1), c2)


GOLDEN_CFG = dict(height=4, width=5, n_agents=2)


def _golden_state():
    cfg = WorldConfig(**GOLDEN_CFG)
    st = {}
    for i, (n, dt, shape) in enumerate(schema.state_fields(cfg)):
        size = int(np.prod(shape, dtype=np.int64))
        st[n] = ((np.arange(size, dtype=np.int64) * (i + 3) - 7) % 1000).astype(dt).reshape(shape)
    return cfg, st


# Pinned value: any change to the C6S1 format, the state schema or the field order changes it (and must come with
# a schema version bump and a DECISION_LOG entry).
GOLDEN_STATE_HASH = "2d9dd766b7fa53d4b3e224b94ec529fd8b58fb1366cb1c9bb8f1d8ab39496e02"


def test_golden_state_hash():
    cfg, st = _golden_state()
    assert canon.state_hash(st, cfg) == GOLDEN_STATE_HASH


def test_hash_stable_across_processes():
    cfg = small_config()
    params, state = dummy_world(cfg, 1234)
    code = ("from crucible6.kernel import canon\nfrom crucible6.kernel.testing import dummy_world, small_config\n"
            "cfg = small_config(); p, s = dummy_world(cfg, 1234)\n"
            "print(canon.state_hash(s, cfg)); print(canon.params_hash(p, cfg))\n")
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONHASHSEED="random")
    outs = set()
    for _ in range(2):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr
        outs.add(tuple(r.stdout.split()))
    assert outs == {(canon.state_hash(state, cfg), canon.params_hash(params, cfg))}
