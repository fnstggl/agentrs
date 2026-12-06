"""Condition generator (contract v2.1 section 4): determinism, independence, degeneracy handling, complexity that
grows with the budget, and nontrivial dynamics on realistic field values from simulated worlds."""
from collections import Counter

import numpy as np
import pytest

from crucible6 import gen, law, ref
from crucible6.config import WorldConfig
from crucible6.law import lang
from crucible6.law.generator import REASONS, check_tree, probe_bank
from crucible6.law.lang import (ADD, AND, CONST, EQ, LT, MAX, MIN, NOT, READ, SHR, node)

K = 6
CFG = WorldConfig()
HEAT = lang.field_index("heat", K)
EXC = lang.field_index("excite", K)
BANK = probe_bank(K).astype(np.int64)
LADDER = [("D3_S5", law.LawBudget(depth_max=3, size_max=5)), ("default_D4_S8", law.LawBudget()),
          ("D6_S16", law.LawBudget(depth_max=6, size_max=16)), ("D8_S32", law.LawBudget(depth_max=8, size_max=32))]


def test_generation_is_deterministic_and_independent_per_reaction():
    a = law.generate(CFG, 12345, 8)
    assert (a == law.generate(CFG, 12345, 8)).all()
    assert (law.generate(CFG, 12345, 3) == a[:3]).all()          # condition r ignores n_reactions
    assert (law.generate(CFG, 12345, 12)[:8] == a).all()
    assert not (law.generate(CFG, 12346, 8) == a).all()
    seeds = [law.generate(CFG, s, 8).tobytes() for s in range(50)]
    assert len(set(seeds)) == 50
    rows = {r.tobytes() for s in range(50) for r in law.generate(CFG, s, 8)}
    assert len(rows) >= 390                                        # distinct conditions across 400 draws
    # the probe bank is a fixed function of (K, bond_max, refractory) and read-only
    assert (probe_bank(K) == probe_bank(K)).all() and not probe_bank(K).flags.writeable
    assert probe_bank(K).shape == (lang.n_fields(K), 2048)


def test_degenerate_expressions_are_rejected_with_their_reason():
    b = law.LawBudget()
    h, e = node(READ, HEAT), node(READ, EXC)
    m0 = node(READ, lang.field_index("matter", K, 0))
    cases = {
        "const_subtree": node(LT, 0, h, node(ADD, 0, node(CONST, 3), node(CONST, 4))),
        "double_negation": node(NOT, 0, node(NOT, 0, node(LT, 0, h, node(CONST, 200)))),
        "constant_node": node(LT, 0, e, node(CONST, 7)),                         # excite <= 1 < 7 everywhere
        "passthrough": node(LT, 0, node(MIN, 0, h, node(CONST, 100_000)), node(CONST, 200)),
        "trivial_root": node(LT, 0, h, node(CONST, int(np.quantile(BANK[HEAT], 0.01)) + 1)),   # ~1% true
        # max(heat >> 4, matter[0]) < 20: matter[0] <= 12 < 20, so it changes the max but never the root
        "irrelevant": node(LT, 0, node(MAX, 0, node(SHR, 4, h), m0), node(CONST, 20)),
    }
    for why, t in cases.items():
        assert check_tree(t, BANK, b) == why, (why, lang.pretty_tree(t, K))
    ok = node(AND, 0, node(LT, 0, node(CONST, 150), h), node(EQ, 0, m0, node(CONST, 0)))
    assert check_tree(ok, BANK, b) is None


def test_rejection_rates_are_recorded_and_accepted_conditions_pass_every_check():
    for name, budget in LADDER[:3]:
        reasons = Counter()
        att = rej = fb = 0
        for s in range(60):
            bc, info = law.generate_with_info(CFG, 70_000 + s, 8, budget)
            reasons.update(info["rejections"])
            att += info["attempts"]; rej += info["rejected"]; fb += info["fallbacks"]
            assert info["rejection_rate"] == pytest.approx(info["rejected"] / info["attempts"])
            for row, ci in zip(bc, info["conditions"]):
                t = lang.decode(row, K)
                assert check_tree(t, BANK, budget) is None
                assert lang.size(t) == ci["size"] <= ci["target"] and lang.depth(t) == ci["depth"]
        assert fb == 0
        assert set(reasons) <= set(REASONS)
        print(f"\n{name}: rejection rate {rej / att:.3f} over {att} draws; reasons {dict(reasons)}")


def _complexity(budget, n_worlds=50, offset=80_000):
    sizes, depths, skel, ops = [], [], set(), Counter()
    for s in range(n_worlds):
        for row in law.generate(CFG, offset + s, 8, budget):
            t = lang.decode(row, K)
            sizes.append(lang.size(t)); depths.append(lang.depth(t))
            skel.add(law.canonical(t, K, "skeleton"))
            for op, _, _ in lang.iter_nodes(t):
                ops[lang.OP_NAMES[op]] += 1
    return np.array(sizes), np.array(depths), skel, ops


def test_complexity_grows_with_budget():
    rows = []
    prev = None
    for name, budget in LADDER:
        sz, dp, skel, ops = _complexity(budget)
        hist = dict(sorted(Counter(sz.tolist()).items()))
        rows.append((name, sz.mean(), np.median(sz), sz.max(), dp.mean(), dp.max(), len(skel)))
        print(f"\n{name}: size mean {sz.mean():.2f} median {np.median(sz):.0f} max {sz.max()} | depth mean "
              f"{dp.mean():.2f} max {dp.max()} | distinct skeletons {len(skel)} / {sz.size}\n  size histogram {hist}"
              f"\n  depth histogram {dict(sorted(Counter(dp.tolist()).items()))}\n  operator counts {dict(ops)}")
        assert sz.max() <= budget.size_max and dp.max() <= budget.depth_max
        if prev is not None:
            assert sz.mean() > prev[1] and dp.mean() > prev[4] and len(skel) > prev[6]
        prev = rows[-1]
    # the size target is uniform over the feasible sizes, so the accepted sizes cover the whole budget range
    assert rows[2][3] == 16 and rows[3][3] >= 30


# ---------------------------------------------------------------- nontrivial dynamics on realistic fields
def _simulated_fields(n_worlds=8, ticks=(100, 200, 300), overlay_seed=None):
    """[F, cells] from real v1 worlds (heat and matter dynamics of ref.step with idle agents), non-rock cells only.
    v1 has no bonds or excitation; with ``overlay_seed`` a synthetic built structure is added (bonds of strength
    1..4 on 1/4 of the edges between matter cells, excitation states in [-3, 1] on 1/4 of matter cells)."""
    cols = []
    rng = np.random.default_rng(overlay_seed if overlay_seed is not None else 0)
    for w in range(n_worlds):
        p = gen.generate(CFG, 300 + w)
        s = gen.initial_state(CFG, p, 300 + w)
        act = np.zeros(CFG.n_agents, np.int32)
        for t in range(1, max(ticks) + 1):
            s, _ = ref.step(CFG, p, s, act)
            if t not in ticks:
                continue
            heat = s["cell_heat"].astype(np.int32)
            matter = np.moveaxis(s["cell_matter"], -1, 0).astype(np.int32)
            holds = matter.sum(0) > 0
            excite = np.zeros_like(heat)
            bond = np.zeros(heat.shape + (2,), np.int32)
            if overlay_seed is not None:
                excite = np.where(holds & (rng.random(heat.shape) < 0.25), rng.integers(-3, 2, heat.shape), 0)
                for ch, (a, b) in enumerate(((holds[:, :-1], holds[:, 1:]), (holds[:-1, :], holds[1:, :]))):
                    ok = a & b & (rng.random(a.shape) < 0.25)
                    sl = (slice(None), slice(0, -1)) if ch == 0 else (slice(0, -1), slice(None))
                    bond[sl + (ch,)] = np.where(ok, rng.integers(1, 5, a.shape), 0)
            f = law.cell_fields(np, heat, excite.astype(np.int32), law.bond_degree(np, bond), matter)
            cols.append(f[:, s["cell_terrain"] != 1])
    return np.concatenate(cols, axis=1)


@pytest.fixture(scope="module")
def realistic():
    return {"v1_no_structure": _simulated_fields(), "v1_with_structure_overlay": _simulated_fields(overlay_seed=1)}


def test_generated_conditions_have_nontrivial_dynamics_on_realistic_fields(realistic):
    """Over real simulated heat/matter fields (with a built-structure overlay), generated conditions are neither
    always true nor always false; without any structure (v1-like states) the conditions that read only bonds or
    excitation necessarily collapse, which is reported."""
    bc = np.concatenate([law.generate(CFG, 90_000 + s, 8) for s in range(200)])
    report = {}
    for name, f in realistic.items():
        v = law.eval_np(bc, f) != 0
        frac = v.mean(axis=1)
        report[name] = {"cells": int(f.shape[1]), "always_true": float((frac == 1).mean()),
                        "always_false": float((frac == 0).mean()),
                        "true_fraction_quartiles": [float(x) for x in np.quantile(frac, [0.25, 0.5, 0.75])]}
    print("\nrealistic-field dynamics of 1,600 default conditions:", report)
    rep = report["v1_with_structure_overlay"]
    assert rep["always_true"] + rep["always_false"] <= 0.10
    # with no structure at all, a condition is constant only if it collapses when bond = excite = 0
    rep0 = report["v1_no_structure"]
    assert rep0["always_true"] + rep0["always_false"] <= 0.6
