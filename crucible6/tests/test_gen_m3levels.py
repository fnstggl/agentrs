"""F2 "L1i" information-bearing level (gen.m3levels): configuration identity, disjoint seed streams, and the level
predicate checked by an independent re-implementation on selected (admitted) and rejected worlds."""
import json

import numpy as np
import pytest

from crucible6 import gen
from crucible6.config import WorldConfig
from crucible6.env import ladder
from crucible6.gen import m3levels as M
from crucible6.gen.families import family_config
from crucible6.schema import TERRAIN_ROCK

CFG = M.l1i_cfg()
L1I_CONFIG_SHA256 = "ac4692d05b1e12bc64ce6f82355a8e5b139279a63947d1241627bcae709a66ab"


def test_config_is_the_f2_family_on_the_v2_off_base():
    fam = family_config("F2_assay_novice", m2=M.V2_OFF)
    assert CFG.to_json() == fam.to_json() and type(CFG) is WorldConfig
    assert CFG.deposit_fraction == WorldConfig().deposit_fraction            # the family's own densities
    m2 = CFG.m2
    assert not (m2.bonds or m2.push or m2.excitation or m2.ex_chem or m2.marks or m2.contact_conduction)
    rec = M.config_record()
    assert rec["config_sha256"] == L1I_CONFIG_SHA256                          # pinned: changes need a new version
    assert json.loads(CFG.to_json()) == rec["config_json"] and rec["spec_hash_seed0"] == CFG.spec_hash(0)
    a, ra, n, rn = M.bodies(CFG, gen.generate(CFG, 1))
    assert (a, ra, n, rn) == (0, 5, 1, 3)


def test_seed_streams_are_disjoint_and_deterministic():
    tr, va, se = M.train_seeds(5000), M.validation_seeds(5000), M.sealed_seeds("L3", "salt", 5000)
    assert len(set(tr)) == len(set(va)) == len(set(se)) == 5000
    assert not set(tr) & set(va) and not set(tr) & set(se) and not set(va) & set(se)
    assert all(s < 2 ** 31 for s in tr) and all(s >= 2 ** 31 for s in va + se)
    assert tr[0] == 6_300_000 and M.validation_seeds(3) == va[:3]
    el_ranges = [range(5_000_000 + 1_000_000 * f + 100_000 * lv, 5_000_000 + 1_000_000 * f + 100_000 * (lv + 1))
                 for f in (0, 1) for lv in (0, 1, 2)]                         # EL's L0-L2 train streams
    assert not any(s in r for s in tr for r in el_ranges)


def independent_predicate(cfg, p, s0) -> bool:
    """L1i written again from the specification, without m3levels."""
    opts = ladder.options(cfg, p, s0)
    singles = [o for o in opts if o["needed"] == 1]
    if not singles:
        return False
    fuel = singles[0]["species"][0]                                           # options are sorted best first
    assert fuel == ladder.best_option(cfg, p, s0, None)["species"][0]
    prof = [int(v) for v in p["agent_profile"]]
    assay_slot = [i for i, q in enumerate(prof) if cfg.m3.profiles[q].assay][0]
    novice_slot = 1 - assay_slot
    r_assay = cfg.m3.profiles[prof[assay_slot]].radius
    r_nov = cfg.m3.profiles[prof[novice_slot]].radius
    has = np.asarray(s0["cell_matter"])[:, :, fuel] > 0
    H, W = has.shape

    def within(slot, r):
        y, x = (int(v) for v in s0["agent_pos"][slot])
        return bool(has[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].any())

    ny, nx = (int(v) for v in s0["agent_pos"][novice_slot])
    src_near = any(int(sp) == fuel and s0["cell_terrain"][y, x] != TERRAIN_ROCK and max(abs(y - ny), abs(x - nx)) <= r_nov
                   for y, x, sp in zip(p["src_y"], p["src_x"], p["src_species"]))
    return (not within(novice_slot, r_nov)) and not src_near and within(assay_slot, r_assay)


def test_predicate_agrees_with_an_independent_implementation():
    seen = {True: 0, False: 0}
    for s in M.validation_seeds(80):
        p = gen.generate(CFG, s)
        s0 = gen.initial_state(CFG, p, s)
        want = independent_predicate(CFG, p, s0)
        rep = M.l1i_report(CFG, p, s0)
        assert rep["ok"] == want, (s, rep)
        seen[want] += 1
    assert seen[True] >= 5 and seen[False] >= 20


@pytest.fixture(scope="module")
def small_pool():
    return M.build_pool(M.validation_seeds(200), 4, CFG, ticks=300)


def test_selected_worlds_hold_the_predicate_and_are_admitted(small_pool):
    assert len(small_pool["seeds"]) == 4 and small_pool["tried"] > 4
    for s, (p, s0) in zip(small_pool["seeds"], small_pool["worlds"]):
        assert independent_predicate(CFG, p, s0)
        assert gen.admit(CFG, p, s0, ticks=300)["admitted"]
        q = gen.generate(CFG, s)
        assert all(np.array_equal(q[k], p[k]) for k in p)                    # normal generation, nothing added


def test_rejected_candidates_fail_the_predicate_or_admission(small_pool):
    chosen = set(small_pool["seeds"])
    tried = M.validation_seeds(200)[:small_pool["tried"]]
    for s in tried:
        if s in chosen:
            continue
        p = gen.generate(CFG, s)
        s0 = gen.initial_state(CFG, p, s)
        assert not independent_predicate(CFG, p, s0) or not gen.admit(CFG, p, s0, ticks=300)["admitted"]
    assert sum(small_pool["rejections"].values()) == small_pool["tried"] - 4
