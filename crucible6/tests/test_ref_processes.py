"""Environment processes (INTERFACE_CONTRACTS 3.1 step 5) and events (3.2) of the reference backend, checked against
independent straightforward per-edge / per-cell implementations written here from the contract text."""
import numpy as np

from crucible6 import gen, ref, schema
from crucible6.config import WorldConfig
from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
from crucible6.schema import A_WAIT, TERRAIN_ROCK

COMP = [[1, 0], [0, 1], [1, 1]]


def no_op(cfg):
    return np.full(cfg.n_agents, A_WAIT, np.int32)


def test_sunlight_enters_heat_and_ledger():
    cfg = tiny_config()
    sun = np.zeros((5, 5), np.int32)
    sun[1, :] = 3
    sun[2, :] = 1
    p = tiny_params(cfg, COMP, sun=sun)
    s0 = tiny_state(cfg)
    s1, ev = ref.step(cfg, p, s0, no_op(cfg))
    assert np.array_equal(s1["cell_heat"], sun)
    assert int(s1["ledger_energy_in"]) == int(ev["energy_in"]) == 20


def test_sources_fire_on_schedule_skip_rock_and_credit_ledgers():
    cfg = tiny_config()
    terrain = np.zeros((5, 5), np.int32)
    terrain[4, 4] = TERRAIN_ROCK
    p = tiny_params(cfg, COMP, mu=(7, 9, 20), sources=[
        {"species": 2, "y": 0, "x": 0, "period": 3, "phase": 1},
        {"species": 0, "y": 4, "x": 4, "period": 1, "phase": 0}])           # on rock: never emits
    s = s0 = tiny_state(cfg, terrain=terrain)
    fired_at = []
    for t in range(9):
        s, ev = ref.step(cfg, p, s, no_op(cfg))
        if ev["atoms_in"].any():
            fired_at.append(t)
            assert list(ev["atoms_in"]) == [1, 1] and int(ev["energy_in"]) == 20   # mu of species 2 (clarif. C1)
    assert fired_at == [2, 5, 8]                                            # (t + 1) % 3 == 0
    assert s["cell_matter"][0, 0, 2] == 3 and s["cell_matter"][4, 4].sum() == 0
    assert list(s["ledger_atoms_in"]) == [3, 3] and int(s["ledger_energy_in"]) == 60
    assert ref.invariants(cfg, p, s0, s)["ok"]


def test_spontaneous_reactions_activation_catalyst_energy_and_order():
    cfg = tiny_config()
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": 10},                  # r0: +40
          {"reactants": {2: 1}, "products": {0: 1, 1: 1}, "catalyst": 0, "activation": 0}]   # r1: -40, needs a
    p = tiny_params(cfg, COMP, mu=(30, 30, 20), reactions=rx)
    matter = np.zeros((5, 5, 3), np.int32)
    heat = np.zeros((5, 5), np.int32)
    matter[0, 0] = [1, 1, 0]; heat[0, 0] = 9           # below activation: nothing
    matter[0, 1] = [1, 1, 0]; heat[0, 1] = 10          # r0 fires (+40 heat); then r1 has no catalyst left (a used)
    matter[0, 2] = [2, 1, 0]; heat[0, 2] = 10          # r0 fires, leftover a catalyses r1 (heat 50 >= 40): back
    matter[0, 3] = [1, 0, 1]; heat[0, 3] = 39          # r1 needs heat + (-40) >= 0: not enough
    matter[0, 4] = [1, 0, 1]; heat[0, 4] = 40          # r1 fires, then r0 does NOT re-fire (r0 precedes r1)
    s0 = tiny_state(cfg, matter=matter, heat=heat)
    s1, ev = ref.step(cfg, p, s0, no_op(cfg))
    assert list(s1["cell_matter"][0, 0]) == [1, 1, 0] and s1["cell_heat"][0, 0] == 9
    assert list(s1["cell_matter"][0, 1]) == [0, 0, 1] and s1["cell_heat"][0, 1] == 50
    assert list(s1["cell_matter"][0, 2]) == [2, 1, 0] and s1["cell_heat"][0, 2] == 10
    assert list(s1["cell_matter"][0, 3]) == [1, 0, 1] and s1["cell_heat"][0, 3] == 39
    assert list(s1["cell_matter"][0, 4]) == [2, 1, 0] and s1["cell_heat"][0, 4] == 0
    assert list(ev["rx_cell_count"]) == [2, 2]
    assert ref.invariants(cfg, p, s0, s1)["ok"]


def test_rock_cells_never_react_and_agents_cells_do():
    cfg = tiny_config()
    p = tiny_params(cfg, COMP, mu=(30, 30, 20), reactions=[{"reactants": {0: 1, 1: 1}, "products": {2: 1}}])
    matter = np.zeros((5, 5, 3), np.int32)
    matter[2, 2] = [1, 1, 0]
    s0 = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "energy": 50}])
    s1, ev = ref.step(cfg, p, s0, no_op(cfg))
    assert list(s1["cell_matter"][2, 2]) == [0, 0, 1] and ev["rx_cell_count"][0] == 1


# ------------------------------------------------------------------ diffusion and mobility vs per-edge loops

def edges(H, W):
    for y in range(H):
        for x in range(W):
            if y + 1 < H:
                yield (y, x), (y + 1, x)
            if x + 1 < W:
                yield (y, x), (y, x + 1)


def loop_diffusion(terrain, matter, heat, tcond, scond, shift):
    H, W = heat.shape
    g_c = np.zeros((H, W), np.int64)
    for y in range(H):
        for x in range(W):
            g = int(tcond[terrain[y, x]]) + sum(int(scond[k]) * min(int(matter[y, x, k]), 3)
                                                for k in range(matter.shape[2]))
            g_c[y, x] = min(16, g)
    new = heat.astype(np.int64).copy()
    for a, b in edges(H, W):
        d = int(heat[a]) - int(heat[b])
        g = min(g_c[a], g_c[b])
        f = (1 if d > 0 else -1 if d < 0 else 0) * ((abs(d) * int(g)) >> shift)
        new[a] -= f
        new[b] += f
    return new


def loop_mobility(terrain, field, m, shift):
    H, W = field.shape
    new = field.astype(np.int64).copy()
    for a, b in edges(H, W):
        if terrain[a] == TERRAIN_ROCK or terrain[b] == TERRAIN_ROCK:
            continue
        d = int(field[a]) - int(field[b])
        f = (1 if d > 0 else -1 if d < 0 else 0) * ((abs(d) * m) >> shift)
        new[a] -= f
        new[b] += f
    return new


def test_diffusion_mobility_radiation_match_per_edge_loops():
    gen_rng = np.random.default_rng(7)
    cfg = tiny_config(H=6, W=7, rad_shift=6)
    for trial in range(10):
        terrain = gen_rng.integers(0, 3, (6, 7)).astype(np.int32)
        matter = gen_rng.integers(0, 6, (6, 7, 3)).astype(np.int32)
        matter[terrain == TERRAIN_ROCK] = 0
        heat = gen_rng.integers(0, 5000, (6, 7)).astype(np.int32)
        scond = gen_rng.integers(0, 5, 3)
        mob = np.array([0, 1, 2])
        p = tiny_params(cfg, COMP, cond=scond, mobility=mob, terrain_cond=(8, 1, 12))
        s0 = tiny_state(cfg, terrain=terrain, matter=matter, heat=heat)
        s1, ev = ref.step(cfg, p, s0, no_op(cfg))
        h = loop_diffusion(terrain, matter, heat, p["terrain_cond"], scond, cfg.cond_shift)
        loss = h >> cfg.rad_shift
        assert np.array_equal(s1["cell_heat"], h - loss)
        assert int(ev["energy_out"]) == int(loss.sum()) == int(s1["ledger_energy_out"])
        for k in range(3):
            exp = loop_mobility(terrain, matter[:, :, k], int(mob[k]), cfg.mobility_shift) if mob[k] else matter[:, :, k]
            assert np.array_equal(s1["cell_matter"][:, :, k], exp)
        assert (s1["cell_heat"] >= 0).all() and (s1["cell_matter"] >= 0).all()
        assert ref.invariants(cfg, p, s0, s1)["ok"]


def test_events_have_fixed_shapes_and_dtypes():
    cfg = WorldConfig()
    p = gen.generate(cfg, 3)
    s0 = gen.initial_state(cfg, p, 3)
    _, ev = ref.step(cfg, p, s0, no_op(cfg))
    R, A, NA = p["rx_reactants"].shape[0], cfg.n_agents, cfg.chemistry.n_atoms
    expect = {"actions": ("int32", (A,)), "ok": ("int32", (A,)), "died": ("int32", (A,)),
              "rx_cell_count": ("int32", (R,)), "rx_agent_count": ("int32", (R,)), "energy_in": ("int64", ()),
              "energy_out": ("int64", ()), "atoms_in": ("int64", (NA,))}
    assert set(ev) == set(expect)
    for k, (dt, shape) in expect.items():
        assert np.asarray(ev[k]).dtype == np.dtype(dt) and np.asarray(ev[k]).shape == shape, k


def test_rollout_matches_repeated_steps():
    cfg = WorldConfig()
    p = gen.generate(cfg, 5)
    s0 = gen.initial_state(cfg, p, 5)
    acts = np.random.default_rng(1).integers(0, cfg.n_actions, (40, cfg.n_agents)).astype(np.int32)
    s = s0
    for t in range(40):
        s, _ = ref.step(cfg, p, s, acts[t])
    r, evs = ref.rollout(cfg, p, s0, lambda st: acts[int(st["tick"])], 40, check_invariants=True)
    assert len(evs) == 40
    for k in s:
        assert np.array_equal(s[k], r[k])
