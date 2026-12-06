"""Canonical serialisation of v2 worlds (INTERFACE_CONTRACTS section 4 + INTERFACE_CONTRACTS_v2 section 0): every v2
state field and param is serialised and hashed, under header version 2; v1 worlds keep version 1 and their bytes."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.kernel import canon

V2 = WorldConfig(height=12, width=12, n_agents=4, m2=M2Config())
V1 = dataclasses.replace(V2, m2=None)


def _v2_state():
    p = gen.generate(V2, 3)
    s = gen.initial_state(V2, p, 3)
    s["cell_bond"][2, 2, 0] = 3
    s["cell_excite"][4, 4] = -1
    s["cell_mark"][5, 5] = 2
    return p, s


def test_v2_state_hash_covers_every_v2_field():
    p, s = _v2_state()
    assert [n for n, _, _ in canon.state_schema(V2)] == [n for n, _, _ in schema.state_fields(V2)]
    assert {"cell_bond", "cell_excite", "cell_mark"} <= {n for n, _, _ in canon.state_schema(V2)}
    h = canon.state_hash(s, V2)
    for field, idx, val in (("cell_bond", (2, 2, 0), 2), ("cell_bond", (7, 7, 1), 1), ("cell_excite", (4, 4), 1),
                            ("cell_mark", (5, 5), 3)):
        t = {k: v.copy() for k, v in s.items()}
        t[field][idx] = val
        assert canon.state_hash(t, V2) != h, field
    with pytest.raises(canon.CanonError):                         # a v2 state missing its v2 fields
        canon.state_hash({k: v for k, v in s.items() if k != "cell_mark"}, V2)


def test_v2_roundtrip_and_header_version():
    p, s = _v2_state()
    blob = canon.serialize_state(s, V2)
    assert canon.header_version(blob) == 2
    back = canon.deserialize_state(blob, V2)
    assert list(back) == list(s) and all(np.array_equal(back[k], s[k]) for k in s)
    with pytest.raises(canon.CanonError):
        canon.deserialize_state(blob, V1)                         # wrong world version / schema
    pb = canon.serialize_params(p, V2)
    assert canon.header_version(pb) == 2
    pback = canon.deserialize_params(pb, V2)
    assert all(np.array_equal(pback[k], p[k]) for k in p) and set(schema.V2_PARAMS) <= set(pback)
    q = dict(p, ex_refractory=np.int32(int(p["ex_refractory"]) % 3 + 1))
    assert canon.params_hash(q, V2) != canon.params_hash(p, V2)


def test_v1_worlds_keep_version_1_bytes():
    p = gen.generate(V1, 3)
    s = gen.initial_state(V1, p, 3)
    blob = canon.serialize_state(s, V1)
    assert canon.header_version(blob) == 1
    assert blob == canon.serialize(s, schema.state_fields(V1))   # the generic (version 1) serialisation
    assert canon.state_hash(s, V1) == canon.digest(s, schema.state_fields(V1))
    with pytest.raises(canon.CanonError):
        canon.deserialize_state(blob, V2)


def test_v2_hashes_track_a_v2_rollout():
    p, s = _v2_state()
    r = np.random.default_rng(1)
    seen = {canon.state_hash(s, V2)}
    for _ in range(20):
        s, _ = ref.step(V2, p, s, r.integers(0, schema.n_actions(V2), V2.n_agents).astype(np.int32))
        b = canon.serialize_state(s, V2)
        assert canon.state_hash(canon.deserialize_state(b, V2), V2) == canon.state_hash(s, V2)
        seen.add(canon.state_hash(s, V2))
    assert len(seen) == 21
