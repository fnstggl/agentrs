"""Bit-equivalence of the batched JAX backend (INTERFACE_CONTRACTS 3.3), owned by workstream M.

Targets compared every tick, field by field (dtype and every value, in schema order) plus a canonical sha256 of the
state (kernel.canon.state_hash when the kernel is importable, otherwise a local digest in the same field order):

* `crucible6.ref.step` (the reference backend, semantic source of truth) - skipped until ref is importable;
* `crucible6.jaxb.oracle.step`, an independent loop-level reading of the contract (always available).

Worlds: `crucible6.gen` worlds when the generator is importable, plus stress worlds (jaxb/worlds.py) that force the
contract's edge cases; random actions weighted towards interactions. The suite asserts that the edge cases were
actually exercised (deaths, solid cells, catalysed and endothermic reactions, same-tick movement conflicts, ...).

Fast by default (< 2 min). `-m slow` runs the long variant (more worlds, larger configs).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb, schema  # noqa: E402
from crucible6.config import ChemistryBudget, WorldConfig  # noqa: E402
from crucible6.jaxb import oracle, worlds  # noqa: E402

CFG_DEFAULT = WorldConfig()
CFG_SMALL = WorldConfig(height=16, width=16, n_agents=6)
CFG_LARGE = WorldConfig(height=64, width=64, n_agents=16)
CFG_MID = WorldConfig(height=20, width=18, n_agents=5,
                      chemistry=ChemistryBudget(n_atoms=4, n_species=7, n_reactions=12, p_catalysed=0.5))
CFG_RICH = WorldConfig(height=24, width=20, n_agents=5,
                       chemistry=ChemistryBudget(n_atoms=4, n_species=9, max_atoms_per_species=4, n_reactions=24,
                                                 p_catalysed=0.5))

EQ_SEED = 11                 # worlds/actions shared by the oracle and ref 20 x 300 equivalence tests
REQUIRED_COVERAGE = ("deaths", "move_blocked_occupied", "move_conflict_same_tick", "move_blocked_rock",
                     "move_blocked_solid_matter", "release_blocked_occupied", "release_made_cell_solid",
                     "agent_react_catalysed", "agent_react_endothermic", "agent_energy_cap_excess",
                     "cell_react_catalysed", "cell_react_endothermic", "source_emit", "action_unaffordable")


# ---------------------------------------------------------------- helpers
def _slow_selected(request) -> bool:
    return "slow" in (request.config.option.markexpr or "")


def _ref_step():
    try:
        from crucible6 import ref  # noqa: F401
    except ImportError:
        return None
    return getattr(ref, "step", None)


def _gen():
    try:
        from crucible6 import gen
    except ImportError:
        return None
    return gen if hasattr(gen, "generate") and hasattr(gen, "initial_state") else None


def state_digest(cfg, state) -> str:
    """sha256 over the state fields in schema order (name, dtype, shape, little-endian C-order bytes)."""
    try:
        from crucible6.kernel import canon
        return canon.state_hash(state, cfg)
    except ImportError:
        pass
    h = hashlib.sha256(b"C6S1")
    h.update(str(schema.SCHEMA_VERSION).encode())
    for name, dt, shape in schema.state_fields(cfg):
        a = np.asarray(state[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(np.asarray(a, dtype=np.dtype(dt).newbyteorder("<"), order="C").tobytes())
    return h.hexdigest()


def assert_states_equal(cfg, got, want, ctx=""):
    for name, dt, shape in schema.state_fields(cfg):
        g, w = np.asarray(got[name]), np.asarray(want[name])
        assert g.dtype == np.dtype(dt) and w.dtype == np.dtype(dt), f"{ctx} {name}: dtypes {g.dtype} / {w.dtype}"
        assert g.shape == tuple(shape) == w.shape, f"{ctx} {name}: shapes {g.shape} / {w.shape}"
        if not np.array_equal(g, w):
            idx = np.argwhere(g != w) if g.ndim else np.zeros((1, 0), dtype=int)
            first = tuple(idx[0])
            raise AssertionError(f"{ctx} field {name} differs at {len(idx)} positions, first {first}: "
                                 f"jaxb={g[first]} want={w[first]}")
    assert state_digest(cfg, got) == state_digest(cfg, want), f"{ctx}: digest differs although fields are equal"


def assert_events_equal(got, want, R, ctx=""):
    for k in ("actions", "ok", "died", "energy_in", "energy_out", "atoms_in"):
        assert np.array_equal(np.asarray(got[k]), np.asarray(want[k])), f"{ctx} event {k}: {got[k]} != {want[k]}"
    for k in ("rx_cell_count", "rx_agent_count"):
        g = np.asarray(got[k])
        assert np.array_equal(g[:R], np.asarray(want[k])), f"{ctx} event {k}: {g[:R]} != {want[k]}"
        assert not g[R:].any(), f"{ctx} event {k}: padded reactions fired {g[R:]}"


def equivalence_worlds(cfg, n, seed0=0):
    """n (params, state0, label) triples: gen worlds (if the generator exists) and stress worlds."""
    out = []
    gen = _gen()
    if gen is not None:
        for j in range(n // 2):
            seed = seed0 + 1000 + j
            p = gen.generate(cfg, seed)
            s0 = gen.initial_state(cfg, p, seed)
            if j % 2 == 1:                    # crowded copy: same generated world, agents packed, some low energy
                out.append((p, worlds.crowd(cfg, p, s0, seed), f"gen{seed}-crowded"))
            else:
                out.append((p, s0, f"gen{seed}"))
    j = 0
    while len(out) < n:
        p, s = worlds.stress_world(cfg, seed0 + j, full=(j % 3 == 0))
        out.append((p, s, f"stress{seed0 + j}"))
        j += 1
    return out


def run_equivalence(cfg, step_fn, n_worlds, n_ticks, seed0=0, coverage=None, with_oracle_coverage=True):
    """Step n_worlds mixed worlds as ONE jaxb batch and each world alone with step_fn, compare every tick."""
    ws = equivalence_worlds(cfg, n_worlds, seed0)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _, _ in ws])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s, _ in ws])
    acts = np.stack([worlds.stress_actions(cfg, np.random.default_rng([seed0, b]), n_ticks)
                     for b in range(n_worlds)], axis=1)                       # [T, B, A]
    ref_states = [s for _, s, _ in ws]
    for t in range(n_ticks):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t])
        got_s = jaxb.to_numpy(cfg, S)
        got_e = jaxb.to_numpy(cfg, EV)
        for b, (p, _, label) in enumerate(ws):
            want_s, want_e = step_fn(cfg, p, ref_states[b], acts[t, b])
            if with_oracle_coverage and step_fn is not oracle.step and coverage is not None:
                oracle.step(cfg, p, ref_states[b], acts[t, b], coverage=coverage)
            ctx = f"[{cfg.height}x{cfg.width}/{cfg.n_agents} {label} tick {t}]"
            assert_states_equal(cfg, got_s[b], want_s, ctx)
            assert_events_equal(got_e[b], want_e, p["rx_reactants"].shape[0], ctx)
            ref_states[b] = want_s
    return ws, got_s


def _oracle_with_coverage(cov):
    def f(cfg, p, s, a):
        return oracle.step(cfg, p, s, a, coverage=cov)
    f.__name__ = "oracle_cov"
    return f


# ---------------------------------------------------------------- unit tests of the layout and arithmetic
def test_layout_roundtrip_and_inert_padding():
    for cfg in (CFG_DEFAULT, CFG_RICH):
        for seed in range(4):
            p, s = worlds.stress_world(cfg, seed)
            pj = jaxb.to_jax(cfg, p)
            assert pj["rx_reactants"].shape[0] == jaxb.r_max(cfg) and pj["src_y"].shape[0] == jaxb.s_max(cfg)
            R, S = p["rx_reactants"].shape[0], p["src_y"].shape[0]
            assert int(pj["rx_valid"].sum()) == R and int(pj["src_valid"].sum()) == S
            back = jaxb.to_numpy(cfg, pj)
            assert list(back) == [f for f, _, _ in schema.param_fields(cfg, R, S)]
            for k in p:
                assert back[k].dtype == p[k].dtype and np.array_equal(back[k], p[k]), k
            sb = jaxb.to_numpy(cfg, jaxb.to_jax(cfg, s))
            assert_states_equal(cfg, sb, s, "roundtrip")
            # padded reactions are inert by value too
            pad = slice(R, None)
            assert not np.asarray(pj["rx_reactants"][pad]).any() and not np.asarray(pj["rx_products"][pad]).any()
            assert (np.asarray(pj["rx_catalyst"][pad]) == -1).all() and not np.asarray(pj["rx_delta_e"][pad]).any()


def test_layout_rejects_oversized_and_misshapen():
    cfg = CFG_SMALL
    p, s = worlds.stress_world(cfg, 0)
    with pytest.raises(ValueError):
        jaxb.to_jax(cfg, p, rmax=p["rx_reactants"].shape[0] - 1)
    bad = dict(s)
    bad["cell_heat"] = s["cell_heat"].astype(np.int64)
    with pytest.raises(ValueError):
        jaxb.to_jax(cfg, bad)


def test_mulshift_is_exact_for_large_values():
    import jax.numpy as jnp
    from crucible6.jaxb.core import _edge_flow
    g = np.random.default_rng(5)
    a = g.integers(0, 2**31 - 1, 20000, dtype=np.int64)
    b = g.integers(0, 2**31 - 1, 20000, dtype=np.int64)
    a[:100] = 2**31 - 1
    b[:50] = 0
    gg = g.integers(0, 17, 20000, dtype=np.int64)
    for shift in (0, 3, 5, 7):
        sel = (np.abs(a - b) >> shift) * gg < 2**31        # documented precondition (always true for heat/matter)
        assert sel.mean() > 0.3
        want = np.sign(a - b) * ((np.abs(a - b) * gg) >> shift)
        got = np.asarray(_edge_flow(jnp.asarray(a.astype(np.int32)), jnp.asarray(b.astype(np.int32)),
                                    jnp.asarray(gg.astype(np.int32)), shift))
        assert got.dtype == np.int32
        assert np.array_equal(got[sel], want[sel]), shift


def test_step_is_pure_and_keeps_schema_dtypes():
    cfg = CFG_SMALL
    p, s = worlds.stress_world(cfg, 2)
    pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
    before = {k: np.array(v) for k, v in sj.items()}
    s1, ev = jaxb.step(cfg, pj, sj, np.zeros(cfg.n_agents, np.int32))
    for k, v in before.items():
        assert np.array_equal(np.asarray(sj[k]), v)
    for name, dt, shape in schema.state_fields(cfg):
        assert s1[name].dtype == np.dtype(dt) and s1[name].shape == tuple(shape), name
    assert int(s1["tick"]) == int(s["tick"]) + 1


def _without_reactions_and_sources(cfg, p):
    """Copy of canonical params with R = 0 reactions and S = 0 sources (generated worlds can have R = 0)."""
    q = dict(p)
    K = cfg.chemistry.n_species
    for f in ("rx_reactants", "rx_products"):
        q[f] = np.zeros((0, K), np.int32)
    for f in ("rx_activation", "rx_catalyst", "rx_delta_e", "src_species", "src_y", "src_x", "src_period",
              "src_phase"):
        q[f] = np.zeros(0, np.int32)
    return q


@pytest.mark.parametrize("cfg", [CFG_SMALL, WorldConfig(height=10, width=12, n_agents=3, n_sources=0,
                                                       chemistry=ChemistryBudget(n_reactions=0))],
                         ids=["Rmax8", "Rmax0_Smax0"])
def test_zero_reactions_and_sources(cfg):
    ref_step = _ref_step() or oracle.step
    p, s = worlds.stress_world(CFG_SMALL if cfg is CFG_SMALL else cfg, 3)
    p = _without_reactions_and_sources(cfg, p)
    pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
    assert int(pj["rx_valid"].sum()) == 0 and int(pj["src_valid"].sum()) == 0
    acts = worlds.stress_actions(cfg, np.random.default_rng(3), 40)
    sn = s
    for t in range(40):
        sj, ev = jaxb.step(cfg, pj, sj, acts[t])
        sn, evn = ref_step(cfg, p, sn, acts[t])
        assert_states_equal(cfg, jaxb.to_numpy(cfg, sj), sn, f"R=0 tick {t}")
        assert_events_equal(jaxb.to_numpy(cfg, ev), evn, 0, f"R=0 tick {t}")


def test_scanned_reaction_loop_beyond_unroll_limit():
    """R_max > RX_UNROLL_MAX takes the lax.scan path for spontaneous reactions."""
    from crucible6.jaxb.core import RX_UNROLL_MAX
    cfg = WorldConfig(height=12, width=12, n_agents=4,
                      chemistry=ChemistryBudget(n_atoms=3, n_species=8, n_reactions=RX_UNROLL_MAX + 8,
                                                p_catalysed=0.5))
    p, s = worlds.stress_world(cfg, 5, full=True)
    assert p["rx_reactants"].shape[0] > RX_UNROLL_MAX
    ref_step = _ref_step() or oracle.step
    pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
    acts = worlds.stress_actions(cfg, np.random.default_rng(5), 30)
    sn = s
    fired = 0
    for t in range(30):
        sj, ev = jaxb.step(cfg, pj, sj, acts[t])
        sn, evn = ref_step(cfg, p, sn, acts[t])
        assert_states_equal(cfg, jaxb.to_numpy(cfg, sj), sn, f"scan path tick {t}")
        assert_events_equal(jaxb.to_numpy(cfg, ev), evn, p["rx_reactants"].shape[0], f"scan path tick {t}")
        fired += int(np.asarray(ev["rx_cell_count"]).sum())
    assert fired > 0


# ---------------------------------------------------------------- equivalence against the contract oracle
def test_jaxb_equals_oracle_20_worlds_300_ticks():
    cov: dict = {}
    run_equivalence(CFG_DEFAULT, _oracle_with_coverage(cov), n_worlds=20, n_ticks=300, seed0=EQ_SEED, coverage=cov)
    missing = [k for k in REQUIRED_COVERAGE if cov.get(k, 0) == 0]
    assert not missing, f"edge cases not exercised: {missing} (coverage {cov})"


@pytest.mark.parametrize("cfg", [CFG_SMALL, CFG_RICH], ids=["16x16a6", "rich24x20a5"])
def test_jaxb_equals_oracle_other_configs_short(cfg):
    run_equivalence(cfg, oracle.step, n_worlds=8, n_ticks=80, seed0=12)


def test_jaxb_equals_oracle_large_config_short():
    run_equivalence(CFG_LARGE, oracle.step, n_worlds=4, n_ticks=60, seed0=21)


# ---------------------------------------------------------------- equivalence against the reference backend
def test_jaxb_equals_ref_20_worlds_300_ticks():
    """Same 20 worlds (10 generated, 5 of them crowded, + 10 stress) and actions as
    test_jaxb_equals_oracle_20_worlds_300_ticks, which asserts the edge-case coverage of exactly these inputs."""
    ref_step = _ref_step()
    if ref_step is None:
        pytest.skip("crucible6.ref.step not importable yet (workstream CD)")
    ws, _ = run_equivalence(CFG_DEFAULT, ref_step, n_worlds=20, n_ticks=300, seed0=EQ_SEED)
    assert sum(label.startswith("gen") for _, _, label in ws) == 10


# ---------------------------------------------------------------- batched vs single, rollout vs step
def test_batched_equals_single_and_rollouts_equal_steps():
    cfg = CFG_MID
    T = 30
    ws = equivalence_worlds(cfg, 6, seed0=41)
    assert len({p["rx_reactants"].shape[0] for p, _, _ in ws}) > 1 or len({p["src_y"].shape[0] for p, _, _ in ws}) > 1
    pjs = [jaxb.to_jax(cfg, p) for p, _, _ in ws]
    sjs = [jaxb.to_jax(cfg, s) for _, s, _ in ws]
    acts = np.stack([worlds.stress_actions(cfg, np.random.default_rng([41, b]), T) for b in range(len(ws))], 1)
    P, S0 = jaxb.stack(pjs), jaxb.stack(sjs)
    S = S0
    singles = list(sjs)
    for t in range(T):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t])
        for b in range(len(ws)):
            singles[b], ev = jaxb.step(cfg, pjs[b], singles[b], acts[t, b])
            assert_states_equal(cfg, jaxb.to_numpy(cfg, {k: v[b] for k, v in S.items()}),
                                jaxb.to_numpy(cfg, singles[b]), f"batch-vs-single world {b} tick {t}")
            for k in ev:
                assert np.array_equal(np.asarray(EV[k][b]), np.asarray(ev[k])), (k, b, t)
    # batch_rollout == T batch steps; rollout == T single steps (events too)
    SR, EVR = jaxb.batch_rollout(cfg, P, S0, acts)
    for b in range(len(ws)):
        assert_states_equal(cfg, jaxb.to_numpy(cfg, SR)[b], jaxb.to_numpy(cfg, singles[b]), f"batch_rollout {b}")
        sr, evr = jaxb.rollout(cfg, pjs[b], sjs[b], acts[:, b])
        assert_states_equal(cfg, jaxb.to_numpy(cfg, sr), jaxb.to_numpy(cfg, singles[b]), f"rollout {b}")
        for k in evr:
            assert np.array_equal(np.asarray(evr[k]), np.asarray(EVR[k][:, b])), (k, b)


def test_chunked_batches_equal_unchunked():
    cfg = CFG_SMALL
    T, B = 12, 6
    ws = equivalence_worlds(cfg, B, seed0=61)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _, _ in ws])
    S0 = jaxb.stack([jaxb.to_jax(cfg, s) for _, s, _ in ws])
    acts = np.stack([worlds.stress_actions(cfg, np.random.default_rng([61, b]), T) for b in range(B)], 1)
    want_s, want_e = jaxb.batch_rollout(cfg, P, S0, acts, chunk=None)
    s_noev, none = jaxb.batch_rollout(cfg, P, S0, acts, chunk=1, keep_events=False)
    assert none is None
    for k in want_s:
        assert np.array_equal(np.asarray(s_noev[k]), np.asarray(want_s[k])), k
    got_s, got_e = jaxb.batch_rollout(cfg, P, S0, acts, chunk=1)
    for k in want_s:
        assert np.array_equal(np.asarray(got_s[k]), np.asarray(want_s[k])), k
    for k in want_e:
        assert np.array_equal(np.asarray(got_e[k]), np.asarray(want_e[k])), k
    s1, e1 = jaxb.batch_step(cfg, P, S0, acts[0], chunk=4)    # 4 -> largest divisor of 6 below it = 3
    s2, e2 = jaxb.batch_step(cfg, P, S0, acts[0], chunk=None)
    for k in s1:
        assert np.array_equal(np.asarray(s1[k]), np.asarray(s2[k])), k
    for k in e1:
        assert np.array_equal(np.asarray(e1[k]), np.asarray(e2[k])), k


def test_auto_chunk_rule():
    """chunk='auto' never chunks on one XLA device (review C6-M-1: chunking halved single-device throughput) and,
    with host devices, only for per-device batches of >= AUTO_CHUNK_MIN_CELLS cells (where it measured faster)."""
    from crucible6.jaxb.core import AUTO_CHUNK_MIN_CELLS, _chunk_size
    c32, c64 = WorldConfig(), CFG_LARGE
    for B in (1, 16, 64, 256, 1024, 4096):
        assert _chunk_size(B, "auto", c32, n_devices=1) == B
        assert _chunk_size(B, "auto", c64, n_devices=1) == B
    assert _chunk_size(32, "auto", c32, n_devices=8) == 32               # 32 x 1024 cells < 65536: no chunking
    assert _chunk_size(64, "auto", c32, n_devices=8) == 4                # 64 x 1024 cells: 4 worlds per group
    assert _chunk_size(128, "auto", c32, n_devices=8) == 4
    assert _chunk_size(8, "auto", c64, n_devices=8) == 8                 # 8 x 4096 cells: no chunking
    assert _chunk_size(16, "auto", c64, n_devices=16) == 1               # 16 x 4096 cells: one world per group
    assert AUTO_CHUNK_MIN_CELLS == 65536
    assert _chunk_size(6, 4, c32) == 3 and _chunk_size(6, None, c32) == 6 and _chunk_size(6, 8, c32) == 6


def test_shared_params_broadcast_batch():
    cfg = CFG_SMALL
    p, s = worlds.stress_world(cfg, 7)
    pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
    B = 5
    acts = np.random.default_rng(0).integers(0, cfg.n_actions, (B, cfg.n_agents)).astype(np.int32)
    SB, _ = jaxb.batch_step(cfg, jaxb.broadcast(pj, B), jaxb.broadcast(sj, B), acts)
    for b in range(B):
        s1, _ = jaxb.step(cfg, pj, sj, acts[b])
        assert_states_equal(cfg, jaxb.to_numpy(cfg, SB)[b], jaxb.to_numpy(cfg, s1), f"broadcast {b}")


# ---------------------------------------------------------------- invariants on jaxb trajectories (3.4)
def _energy_atoms(p, s):
    mu = p["species_mu"].astype(np.int64)
    comp = p["species_comp"].astype(np.int64)
    m = s["cell_matter"].astype(np.int64)
    c = s["agent_carry"].astype(np.int64)
    E = int(s["cell_heat"].astype(np.int64).sum() + s["agent_energy"].astype(np.int64).sum()
            + (m @ mu).sum() + (c @ mu).sum())
    atoms = (m.reshape(-1, m.shape[-1]) @ comp).sum(0) + (c @ comp).sum(0)
    return E, atoms


def test_jaxb_invariants_conservation_and_nonnegativity():
    cfg = CFG_DEFAULT
    T = 200
    ws = equivalence_worlds(cfg, 6, seed0=51)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _, _ in ws])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s, _ in ws])
    acts = np.stack([worlds.stress_actions(cfg, np.random.default_rng([51, b]), T) for b in range(len(ws))], 1)
    base = [(_energy_atoms(p, s), s) for p, s, _ in ws]
    for t in range(T):
        S, _ = jaxb.batch_step(cfg, P, S, acts[t])
        for b, st in enumerate(jaxb.to_numpy(cfg, S)):
            p = ws[b][0]
            (E0, at0), s0 = base[b]
            E, at = _energy_atoms(p, st)
            dE = (int(st["ledger_energy_in"]) - int(s0["ledger_energy_in"])
                  - int(st["ledger_energy_out"]) + int(s0["ledger_energy_out"]))
            assert E == E0 + dE, (b, t)          # [v1.1] C1: source mu is in ledger_energy_in
            dat = (st["ledger_atoms_in"] - s0["ledger_atoms_in"]) - (st["ledger_atoms_out"] - s0["ledger_atoms_out"])
            assert np.array_equal(at, at0 + dat), (b, t)
            for f in ("cell_matter", "cell_heat", "agent_energy", "agent_carry"):
                assert st[f].min() >= 0, (f, b, t)
            al = st["agent_alive"] == 1
            cells = [tuple(x) for x in st["agent_pos"][al]]
            assert len(cells) == len(set(cells)), (b, t)


# ---------------------------------------------------------------- long variant (-m slow)
@pytest.mark.slow
@pytest.mark.parametrize("cfg", [CFG_DEFAULT, CFG_SMALL, CFG_RICH, CFG_LARGE],
                         ids=["32x32a4", "16x16a6", "rich24x20a5", "64x64a16"])
def test_slow_equivalence_many_worlds(cfg, request):
    if not _slow_selected(request):
        pytest.skip("long variant: run with -m slow")
    targets = [("oracle", oracle.step)]
    if _ref_step() is not None:
        targets.append(("ref", _ref_step()))
    for i, (name, fn) in enumerate(targets):
        n_worlds, n_ticks = (24, 300) if cfg is not CFG_LARGE else (20, 300)
        run_equivalence(cfg, fn, n_worlds=n_worlds, n_ticks=n_ticks, seed0=1000 + 100 * i)
