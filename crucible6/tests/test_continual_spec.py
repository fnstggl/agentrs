"""Stream specifications (docs/CONTINUAL_PROTOCOL.md 1-2): Williams-design counterbalancing (every capability once per
position per square, ordered adjacent pairs balanced), replicate orders, world blocks disjoint across roles,
capabilities and replicates, the declared capability catalogue, serialisation."""
import itertools

import pytest

from crucible6.continual import spec as S


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_williams_design_is_balanced(n):
    items = [f"c{i}" for i in range(n)]
    orders = S.williams_orders(items)
    assert len(orders) == (n if n % 2 == 0 else 2 * n)
    bal = S.design_balance(orders)
    per_pos = len(orders) // n
    for it in items:
        assert bal["position_counts"][it] == [per_pos] * n                   # once per position per square
    pairs = bal["adjacent_pairs"]
    expect = 1 if n % 2 == 0 else 2
    for a, b in itertools.permutations(items, 2):
        assert pairs.get((a, b), 0) == expect                             # first-order carry-over balanced
    for o in orders:
        assert sorted(o) == sorted(items)


def test_williams_rejects_duplicates_and_handles_empty():
    with pytest.raises(ValueError):
        S.williams_orders(["a", "a"])
    assert S.williams_orders([]) == []


def test_make_streams_cycles_the_design_and_keeps_fixed_orders():
    caps = ["A-intake", "A-ignition", "A-mixing"]
    specs = S.make_streams("e", caps, n_replicates=7, budget=1000)
    orders = S.williams_orders(caps)
    assert [s.order for s in specs] == [tuple(orders[r % 6]) for r in range(7)]
    comp = S.make_streams("e", ["C-fuel", "C-heat", "C-mixheat"], 2, 1000, design="fixed")
    assert all(s.order == ("C-fuel", "C-heat", "C-mixheat") for s in comp)
    rev = S.make_streams("e", ["C-fuel", "C-heat"], 1, 1000, design="reversed")
    assert rev[0].order == ("C-heat", "C-fuel")


def test_capability_catalogue():
    a = S.capability("A-mixing")
    assert (a.letter, a.mtype, a.metric, a.d3_applicable) == ("A", "mixing", "caused", True)
    c = S.capability("C-mixheat")
    assert (c.letter, c.metric, c.d3_applicable) == ("C", "chain_success", False)
    assert a.reward_aligned("intake") is False and S.capability("A-intake").reward_aligned("intake") is True
    assert c.reward_aligned("intake") is True
    for bad in ("D-design", "B-position", "A-unknown"):
        with pytest.raises(ValueError):
            S.capability(bad)
    d = S.difficulty("A-intake")
    assert d is not None and 0 < d["q_per_world_episode"] < 1
    dc = S.difficulty("C-heat")
    assert dc is not None and dc["q_per_world_episode"] < 0.01


def test_stream_spec_targets_resolution_and_validation():
    s = S.StreamSpec("e", 0, ("A-intake", "A-thermal"), budget=100_000)
    assert s.targets() == [1_000, 3_000, 10_000, 30_000, 100_000] and s.resolution() == 1_000
    assert s.stream_id == "e-r0" and s.evaluated == ("A-intake", "A-thermal")
    with pytest.raises(ValueError):
        S.StreamSpec("e", 0, ("A-intake", "A-intake"), budget=10)
    with pytest.raises(ValueError):
        S.StreamSpec("e", 0, (), budget=10)
    with pytest.raises(ValueError):
        S.StreamSpec("e", 0, ("A-intake",), budget=0)


def test_stream_spec_round_trip_and_hash():
    s = S.StreamSpec("e", 3, ("A-intake", "C-heat"), budget=5000, n_ret_worlds=16, capabilities=("A-mixing",))
    d = s.to_dict()
    s2 = S.StreamSpec.from_dict(d)
    assert s2 == s and s2.sha256() == s.sha256()
    assert S.StreamSpec("e", 3, ("A-intake", "C-heat"), budget=5001).sha256() != s.sha256()


def test_world_blocks_are_disjoint_across_roles_capabilities_and_replicates():
    specs = S.make_streams("e-disjoint", ["A-intake", "A-mixing", "C-fuel"], n_replicates=2, budget=1000,
                           n_train_worlds=40, n_acq_worlds=20, n_ret_worlds=20, n_novel_worlds=8)
    blocks = {}
    for sp in specs:
        for cid in sp.order:
            for role in ("train", "acq", "ret", "novel"):
                blocks[(sp.replicate, cid, role)] = set(sp.seeds(cid, role))
    keys = list(blocks)
    for i, j in itertools.combinations(range(len(keys)), 2):
        a, b = keys[i], keys[j]
        if a[1] != b[1]:
            continue                       # different families draw from different hash inputs and worlds
        assert not blocks[a] & blocks[b], (a, b)
    # and never the development blocks of other workstreams (tag dev/v1)
    from crucible6.gen.disc.common import dev_seeds
    dev = set(dev_seeds("A-intake", 4000, "val")) | set(dev_seeds("A-intake", 4000, "train"))
    for sp in specs:
        assert not set(sp.seeds("A-intake", "acq")) & dev and not set(sp.seeds("A-intake", "train")) & dev


def test_seed_blocks_are_deterministic():
    s = S.StreamSpec("e", 1, ("A-intake",), budget=10)
    assert s.seeds("A-intake", "acq") == s.seeds("A-intake", "acq")
    assert s.seeds("A-intake", "novel") == []                            # n_novel_worlds = 0 by default
