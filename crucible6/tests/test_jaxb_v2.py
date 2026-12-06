"""jaxb on contract v2 worlds (INTERFACE_CONTRACTS_v2 + lead rulings), owned by workstream M.

* jaxb v2 == the v2 contract oracle (jaxb/oracle_v2.py) every tick on every field and event, and == crucible6.ref.step
  once ref accepts v2 worlds (workstream CD; skipped until then);
* reduction property (contract v2 section 0): toggles off + v1 actions == the v1 transition, bit for bit;
* v1 worlds keep the v1 program (m2 = None);
* batched == single for v2 worlds; v2 energy/atom invariants (3.9) on jaxb trajectories;
* the construction edge cases were exercised (attach, detach, push incl. multi-cell, blocked pushes, activate,
  firing, inhibition, contact conduction, ex-coupled reactions, dissolution, melting, marks, L14 specificity).
Fast by default; `-m slow` runs the long variant.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb, schema  # noqa: E402
from crucible6.config import ChemistryBudget  # noqa: E402
from crucible6.jaxb import m2spec, oracle_v2, worlds  # noqa: E402


def _m2(**kw):
    import dataclasses
    return dataclasses.replace(m2spec.M2Config(), **kw)


CFG2 = m2spec.make_cfg(m2=_m2(), height=16, width=16, n_agents=6)
CFG2_DEFAULT = m2spec.make_cfg(m2=_m2())
CFG2_RICH = m2spec.make_cfg(m2=_m2(push_max_cells=4), height=20, width=18, n_agents=5,
                            chemistry=ChemistryBudget(n_atoms=4, n_species=7, n_reactions=12, p_catalysed=0.5))
REQUIRED_V2 = ("attach", "detach", "push", "push_multi_cell", "push_blocked_target", "activate", "ex_fired",
               "inhibition_rearm", "contact_conduction_input", "ex_coupled_firings", "bond_dissolved", "bond_melted",
               "mark", "agent_react_specific_over_first", "push_blocked_agent_on_component",
               "condition_blocked", "condition_passed")               # L15: generated conditions gate cell reactions


def _slow_selected(request) -> bool:
    return "slow" in (request.config.option.markexpr or "")


def _ref_v2():
    """ref.step when the reference backend implements v2 worlds (ref.step2, workstream CD), else None."""
    try:
        from crucible6 import ref
        from crucible6.ref import step2  # noqa: F401
    except ImportError:
        return None
    return ref.step


def v2_worlds(cfg, n, seed0):
    """n (params, state0) v2 worlds: crucible6.gen v2 worlds (every other one with agents crowded and some low on
    energy; gen starts with no bonds, so the construction-biased actions build them) and v2 stress worlds with
    pre-built structures, excitation and marks."""
    out = []
    try:
        from crucible6 import gen
        for j in range(n // 2):
            p = gen.generate(cfg, seed0 + 5000 + j)
            s0 = gen.initial_state(cfg, p, seed0 + 5000 + j)
            out.append((p, worlds.crowd(cfg, p, s0, seed0 + j) if j % 2 else s0))
    except (ImportError, AttributeError):
        pass
    j = 0
    while len(out) < n:
        out.append(worlds.stress_world_v2(cfg, seed0 + j, full=(j % 3 == 0)))
        j += 1
    return out


def assert_equal(cfg, got, want, ctx):
    for name, dt, shape in m2spec.state_fields(cfg):
        g, w = np.asarray(got[name]), np.asarray(want[name])
        assert g.dtype == np.dtype(dt) and g.shape == tuple(shape), f"{ctx} {name}: {g.dtype}{g.shape}"
        assert w.dtype == np.dtype(dt) and w.shape == tuple(shape), f"{ctx} {name} (want): {w.dtype}{w.shape}"
        if not np.array_equal(g, w):
            idx = np.argwhere(g != w) if g.ndim else np.zeros((1, 0), int)
            first = tuple(idx[0])
            raise AssertionError(f"{ctx} {name} differs at {len(idx)} positions, first {first}: "
                                 f"jaxb={g[first]} want={w[first]}")


def assert_events(got, want, R, ctx):
    for k, w in want.items():
        g = np.asarray(got[k])
        w = np.asarray(w)
        if k in ("rx_cell_count", "rx_agent_count"):
            assert np.array_equal(g[:R], w) and not g[R:].any(), f"{ctx} event {k}: {g} vs {w}"
        else:
            assert np.array_equal(g, w), f"{ctx} event {k}: {g} vs {w}"


def run_v2(cfg, step_fn, n_worlds, n_ticks, seed0, coverage=None):
    ws = v2_worlds(cfg, n_worlds, seed0)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in ws])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in ws])
    acts = np.stack([worlds.stress_actions_v2(cfg, np.random.default_rng([seed0, b]), n_ticks)
                     for b in range(n_worlds)], axis=1)
    want = [s for _, s in ws]
    for t in range(n_ticks):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t])
        got_s, got_e = jaxb.to_numpy(cfg, S), jaxb.to_numpy(cfg, EV)
        for b_, (p, _) in enumerate(ws):
            if coverage is not None and step_fn is not oracle_v2.step:
                oracle_v2.step(cfg, p, want[b_], acts[t, b_], coverage=coverage)
            if step_fn is oracle_v2.step:
                ws_, we = step_fn(cfg, p, want[b_], acts[t, b_], coverage=coverage)
            else:
                ws_, we = step_fn(cfg, p, want[b_], acts[t, b_])
            ctx = f"[v2 {cfg.height}x{cfg.width}/{cfg.n_agents} world {seed0 + b_} tick {t}]"
            assert_equal(cfg, got_s[b_], ws_, ctx)
            assert_events(got_e[b_], we, p["rx_reactants"].shape[0], ctx)
            want[b_] = ws_
    return ws, got_s


# ---------------------------------------------------------------- spec / layout
def test_v2_action_layout_and_fields():
    cfg = CFG2_DEFAULT
    b = schema.v1_n_actions(cfg)
    assert m2spec.v1_n_actions(cfg) == b == 22 == schema.n_actions(m2spec.v1_cfg(cfg))
    assert m2spec.n_actions(cfg) == schema.n_actions(cfg) == b + 10 + cfg.m2.n_marks == 36
    assert [f for f, _ in schema.action_factors(cfg)][b:] == (["ATTACH"] * 3 + ["DETACH"] * 3 + ["PUSH", "ACTIVATE"]
                                                              + ["MARK"] * (cfg.m2.n_marks + 1) + ["EXEC"])
    assert len(m2spec.action_cost_table(cfg)) == m2spec.n_actions(cfg)
    names = [n for n, _, _ in m2spec.state_fields(cfg)]
    assert names[-3:] == ["cell_bond", "cell_excite", "cell_mark"]
    p, s = worlds.stress_world_v2(cfg, 0)
    back = jaxb.to_numpy(cfg, jaxb.to_jax(cfg, p))
    for k in p:
        assert np.array_equal(back[k], p[k]) and back[k].dtype == p[k].dtype, k


# ---------------------------------------------------------------- equivalence vs the v2 oracle
def test_jaxb_v2_equals_oracle_with_coverage():
    """Same seeds as the ref 20 x 300 test (first 10 worlds, 150 ticks), instrumented by the oracle's coverage."""
    cov: dict = {}
    run_v2(CFG2, oracle_v2.step, n_worlds=10, n_ticks=150, seed0=200, coverage=cov)
    missing = [k for k in REQUIRED_V2 if cov.get(k, 0) == 0]
    assert not missing, f"v2 edge cases not exercised: {missing} (coverage {cov})"


def test_jaxb_v2_equals_ref_20_worlds_300_ticks():
    ref_step = _ref_v2()
    if ref_step is None:
        pytest.skip("crucible6.ref.step does not accept v2 worlds yet (workstream CD)")
    run_v2(CFG2, ref_step, n_worlds=20, n_ticks=300, seed0=200)


def test_law_conditions_off_world_equals_ref_and_skips_evaluation():
    """law_conditions = False (amendment v2.1 1.1): empty programs, no evaluation in the traced step (static),
    still bit-equal to ref; a world with conditions on but all-empty programs gives the same trajectory."""
    from crucible6 import law
    cfg_off = m2spec.make_cfg(m2=_m2(law_conditions=False), height=12, width=12, n_agents=4)
    run_v2(cfg_off, _ref_v2() or oracle_v2.step, n_worlds=4, n_ticks=80, seed0=1200)
    cfg_on = m2spec.make_cfg(m2=_m2(), height=12, width=12, n_agents=4)
    p, s = worlds.stress_world_v2(cfg_off, 1300)
    p_on = dict(p, rx_cond=law.empty(p["rx_reactants"].shape[0], cfg_on.m2.law.size_max))
    acts = worlds.stress_actions_v2(cfg_off, np.random.default_rng(13), 40)
    a, b_ = jaxb.to_jax(cfg_off, s), jaxb.to_jax(cfg_on, s)
    pa, pb = jaxb.to_jax(cfg_off, p), jaxb.to_jax(cfg_on, p_on)
    for t in range(40):
        a, _ = jaxb.step(cfg_off, pa, a, acts[t])
        b_, _ = jaxb.step(cfg_on, pb, b_, acts[t])
        for k in a:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b_[k])), (t, k)


@pytest.mark.slow
@pytest.mark.parametrize("toggle", ["bonds", "push", "excitation", "ex_chem", "marks", "contact_conduction",
                                    "law_conditions"])
def test_slow_v2_single_toggle_off(toggle, request):
    if not _slow_selected(request):
        pytest.skip("long variant: run with -m slow")
    cfg = m2spec.make_cfg(m2=_m2(**{toggle: False}), height=12, width=12, n_agents=4)
    run_v2(cfg, _ref_v2() or oracle_v2.step, n_worlds=4, n_ticks=100, seed0=500)


# ---------------------------------------------------------------- reduction property and v1 untouched
def test_reduction_toggles_off_v1_actions_equal_v1():
    """Contract v2 section 0: every toggle off + only v1 action ids reproduces every v1 field bit for bit."""
    off = m2spec.M2Config.all_off() if hasattr(m2spec.M2Config, "all_off") else _m2(
        bonds=False, push=False, excitation=False, ex_chem=False, marks=False, contact_conduction=False)
    cfg2 = m2spec.make_cfg(m2=off, height=16, width=16, n_agents=6)
    cfg1 = m2spec.make_cfg(m2=None, height=16, width=16, n_agents=6)
    T = 60
    for seed in range(3):
        p2, s2 = worlds.stress_world_v2(cfg2, 600 + seed)
        s2 = dict(s2, cell_bond=np.zeros_like(s2["cell_bond"]), cell_excite=np.zeros_like(s2["cell_excite"]),
                  cell_mark=np.zeros_like(s2["cell_mark"]))
        v1_fields = [n for n, _, _ in schema.state_fields(cfg1)]
        p1 = {n: p2[n] for n, _, _ in schema.param_fields(cfg1, p2["rx_reactants"].shape[0], p2["src_y"].shape[0])}
        s1 = {n: s2[n] for n in v1_fields}
        acts = worlds.stress_actions(cfg1, np.random.default_rng(600 + seed), T)
        # L14 (most specific REACT) applies in v2 worlds only, so REACT is excluded from the reduction check
        # (contract issue M-V2-1; ref.step2 documents the same exception)
        acts = np.where(acts == schema.a_react(cfg1), schema.A_WAIT, acts).astype(np.int32)
        pj2, sj2 = jaxb.to_jax(cfg2, p2), jaxb.to_jax(cfg2, s2)
        pj1, sj1 = jaxb.to_jax(cfg1, p1), jaxb.to_jax(cfg1, s1)
        for t in range(T):
            sj2, _ = jaxb.step(cfg2, pj2, sj2, acts[t])
            sj1, _ = jaxb.step(cfg1, pj1, sj1, acts[t])
            a2, a1 = jaxb.to_numpy(cfg2, sj2), jaxb.to_numpy(cfg1, sj1)
            for n in v1_fields:
                assert np.array_equal(a2[n], a1[n]), (seed, t, n)


def test_v1_world_uses_v1_program():
    """m2 = None dispatches to the v1 step (same compiled program as before v2 existed)."""
    from crucible6.jaxb import core
    from crucible6.config import WorldConfig
    assert core._fns(WorldConfig())[0] is core._step_internal
    cfg1 = m2spec.make_cfg(m2=None)
    assert core._fns(cfg1)[0] is core._step_internal


# ---------------------------------------------------------------- batched vs single, invariants
def test_v2_batched_equals_single_and_rollout():
    cfg = CFG2
    ws = [worlds.stress_world_v2(cfg, 700 + j) for j in range(3)] + v2_worlds(cfg, 2, 700)[:1]
    pjs = [jaxb.to_jax(cfg, p) for p, _ in ws]
    sjs = [jaxb.to_jax(cfg, s) for _, s in ws]
    T = 12
    acts = np.stack([worlds.stress_actions_v2(cfg, np.random.default_rng([7, b]), T) for b in range(4)], 1)
    S = jaxb.stack(sjs)
    singles = list(sjs)
    for t in range(T):
        S, EV = jaxb.batch_step(cfg, jaxb.stack(pjs), S, acts[t])
        for b in range(4):
            singles[b], ev = jaxb.step(cfg, pjs[b], singles[b], acts[t, b])
            for k in singles[b]:
                assert np.array_equal(np.asarray(S[k][b]), np.asarray(singles[b][k])), (t, b, k)
            for k in ev:
                assert np.array_equal(np.asarray(EV[k][b]), np.asarray(ev[k])), (t, b, k)
    SR, _ = jaxb.batch_rollout(cfg, jaxb.stack(pjs), jaxb.stack(sjs), acts)
    for k in SR:
        assert np.array_equal(np.asarray(SR[k]), np.asarray(S[k])), k


def _energy_v2(cfg, p, s):
    mu = p["species_mu"].astype(np.int64)
    m2 = cfg.m2
    return (int(s["cell_heat"].astype(np.int64).sum()) + int(s["agent_energy"].astype(np.int64).sum())
            + int((s["cell_matter"].astype(np.int64) @ mu).sum()) + int((s["agent_carry"].astype(np.int64) @ mu).sum())
            + m2.bond_energy * int(s["cell_bond"].astype(np.int64).sum())
            + int(p["ex_energy"]) * int((s["cell_excite"] == 1).sum()))


def test_v2_invariants_on_jaxb_trajectories():
    cfg = CFG2
    T = 120
    ws = [worlds.stress_world_v2(cfg, 800 + j) for j in range(4)]
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in ws])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in ws])
    acts = np.stack([worlds.stress_actions_v2(cfg, np.random.default_rng([8, b]), T) for b in range(4)], 1)
    base = [(_energy_v2(cfg, p, s), s) for p, s in ws]
    for t in range(T):
        S, _ = jaxb.batch_step(cfg, P, S, acts[t])
        for b, st in enumerate(jaxb.to_numpy(cfg, S)):
            p = ws[b][0]
            E0, s0 = base[b]
            dE = (int(st["ledger_energy_in"]) - int(s0["ledger_energy_in"])
                  - int(st["ledger_energy_out"]) + int(s0["ledger_energy_out"]))
            assert _energy_v2(cfg, p, st) == E0 + dE, (b, t)
            bnd = st["cell_bond"]
            assert bnd.min() >= 0 and bnd.max() <= cfg.m2.bond_max
            assert not bnd[:, -1, 0].any() and not bnd[-1, :, 1].any()
            hold = st["cell_matter"].sum(-1) > 0
            deg = bnd[..., 0] + bnd[..., 1]
            deg[:, 1:] += bnd[:, :-1, 0]
            deg[1:, :] += bnd[:-1, :, 1]
            assert not (deg > 0)[~hold].any(), (b, t)
            assert not st["cell_mark"][~hold].any() and not st["cell_excite"][~hold].any()
            e = st["cell_excite"]
            assert e.max() <= 1 and e.min() >= -int(p["ex_refractory"])
            for f in ("cell_matter", "cell_heat", "agent_energy", "agent_carry"):
                assert st[f].min() >= 0, (f, b, t)


def test_vm_worlds_are_rejected():
    cfg = m2spec.make_cfg(m2=_m2(vm=True), height=8, width=8, n_agents=2)
    p, s = worlds.stress_world_v2(cfg, 1)
    with pytest.raises(NotImplementedError):
        jaxb.step(cfg, jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s), np.zeros(2, np.int32))


# ---------------------------------------------------------------- long variant
@pytest.mark.slow
@pytest.mark.parametrize("cfg", [CFG2, CFG2_DEFAULT, CFG2_RICH], ids=["16x16a6", "32x32a4", "rich20x18a5"])
def test_slow_v2_equivalence(cfg, request):
    """24 worlds x 300 ticks per config against ref (and 20 x 300 against the oracle with coverage on 16x16)."""
    if not _slow_selected(request):
        pytest.skip("long variant: run with -m slow")
    if _ref_v2() is not None:
        run_v2(cfg, _ref_v2(), n_worlds=24, n_ticks=300, seed0=950)
    cov: dict = {}
    run_v2(cfg, oracle_v2.step, n_worlds=20 if cfg is CFG2 else 6, n_ticks=300, seed0=900, coverage=cov)
    if cfg is CFG2:
        missing = [k for k in REQUIRED_V2 if cov.get(k, 0) == 0]
        assert not missing, f"v2 edge cases not exercised: {missing}"
