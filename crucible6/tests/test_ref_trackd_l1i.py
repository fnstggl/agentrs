"""The contract v3 section 5 family admission check on generated F2 L1i worlds (ref.trackd_l1i): the Track D pair
perceives what env.observe gives, runs with exact invariants, and the check reports per-world gaps with their CI."""
import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.env.observe import observe
from crucible6.env.public import public_params, sensing_v3
from crucible6.gen import m3levels as M
from crucible6.ref import trackd_l1i as T

CFG = M.l1i_cfg()


@pytest.fixture(scope="module")
def worlds():
    return M.build_pool(M.validation_seeds(200), 3, CFG, ticks=300)["worlds"]


def test_heard_placement_matches_the_observation(worlds):
    """A far frame is placed in the quadrant observe's heard_{q}_{b}_{s} reports; a sensed one at the sender's cell."""
    per = T.Perceiver(CFG, worlds[0][0])
    names = schema.obs_vec_fields(CFG)
    checked = {"far": 0, "cell": 0}
    for p, s0 in worlds:
        a, _, n, _ = M.bodies(CFG, p)
        s = {k: np.array(v, copy=True) for k, v in s0.items()}
        r = np.random.default_rng(int(p["seed"]))
        for _ in range(40):
            s["agent_pos"][a] = r.integers(0, CFG.height, 2)
            s["agent_dir"][:] = r.integers(0, 4, CFG.n_agents)
            sym = int(r.integers(1, CFG.n_symbols + 1))
            s["agent_utter"][:] = 0
            s["agent_utter"][a, 0] = sym
            box = ref.step3.inbox(CFG, p, s)
            heard = per.heard(s, box, n)
            if not heard:
                continue
            (fr, (kind, where)), = heard
            assert fr == (sym,)
            vec = observe(np, CFG, public_params(p), s, sensing=sensing_v3(CFG, p, s))["vec"][n]
            far = {q: vec[names.index(f"heard_{q}_0_{sym - 1}")] for q in schema.OBS_QUADRANTS}
            if kind == "far":
                d = int(s["agent_dir"][n])
                q = schema.OBS_QUADRANTS[(where - d) % 4]
                assert far[q] > 0 and sum(v > 0 for v in far.values()) == 1
            else:
                assert all(v == 0 for v in far.values())
                dy, dx = where
                assert max(abs(dy), abs(dx)) <= per.rad[n]
            checked[kind] += 1
    assert checked["far"] >= 10 and checked["cell"] >= 1


def test_pair_runs_are_exact_deterministic_and_the_ablation_silences(worlds):
    p, s0 = worlds[0]
    a = T.run_pair(CFG, p, s0, "intact", ticks=150)
    b = T.run_pair(CFG, p, s0, "intact", ticks=150)
    c = T.run_pair(CFG, p, s0, "ablated", ticks=150)
    assert a == b and a["invariant_failures"] == 0 and c["invariant_failures"] == 0
    assert a["fuel"] == M.fuel_species(CFG, p, s0)
    per = T.Perceiver(CFG, p)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    s["agent_utter"][0, 0] = 1
    assert per.heard(s, ref.step3.inbox(CFG, p, s, np.zeros_like), 1) == []
    reach = bool(ref.step3.reach(CFG, p, s)[0, 1])            # rock on the line of sight blocks (M2, M12)
    assert (per.heard(s, ref.step3.inbox(CFG, p, s), 1) != []) == reach


def test_family_check_reports_per_world_gaps_and_a_ci(worlds):
    res = T.family_check(CFG, worlds, ticks=120)
    assert res["n_worlds"] == 3 and res["invariant_failures"] == 0
    assert res["gap_per_world"] == [i - j for i, j in zip(res["team_chem_intact"], res["team_chem_ablated"])]
    lo, hi = res["ci95"]
    assert lo <= res["mean_gap"] <= hi and 0 < res["p_one_sided"] <= 1
