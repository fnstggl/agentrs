"""jaxb on contract v3 worlds (INTERFACE_CONTRACTS_v3 + lead rulings M1-M11), owned by workstream M.

* jaxb v3 == crucible6.ref.step (step_v3, workstream CD) every tick on every state field and event: >= 20 worlds x
  300 ticks of communication-heavy random/biased actions (utterances on the parallel channel, TRANSFER_M/E, joint
  PUSH ticks, v2 construction actions), plus respawn and emit-channel configurations;
* coverage of the v3 rules actually exercised (pooled pushes by >= 2 agents, transfers of matter and energy, heard
  utterances, line-of-sight blocking, unaffordable utterances, EMIT failing on the parallel channel, births);
* reduction (contract v3 section 0): emit channel, comm_range = view // 2, utter_cost = emit_cost, no pooled push,
  no TRANSFER ids == the v2 world bit for bit;
* batched == single for v3 worlds.

REF WORKAROUND (reported to the lead): ref.step3.phase_pooled_push indexes the component mask with an intent's front
cell even when it is off the grid (IndexError past the far edge, wrap-around at -1). Contract v3 3.8: an off-grid
front cell is never in C. Until CD fixes it, the comparison uses ref with that one condition bounds-guarded (a copy of
the function patched in this module only); remove `_guarded_ref` once ref has the guard.
Fast by default; `-m slow` runs the long variant.
"""
from __future__ import annotations

import dataclasses
import inspect
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb  # noqa: E402
from crucible6.config import M2Config  # noqa: E402
from crucible6.jaxb import core_v2, m2spec, m3spec, worlds  # noqa: E402

M3 = m3spec.M3Config()
CFG3 = m3spec.make_cfg(m2=M2Config(), m3=M3, height=16, width=16, n_agents=8)
CFG3_RESPAWN = m3spec.make_cfg(m2=M2Config(), m3=dataclasses.replace(M3, respawn=True, respawn_delay=3, comm_range=-1),
                               height=16, width=16, n_agents=8)
CFG3_EMIT = m3spec.make_cfg(m2=M2Config(), m3=dataclasses.replace(M3, channel="emit", bandwidth=1), height=16,
                            width=16, n_agents=8)


def _guarded_ref():
    """ref.step with phase_pooled_push's group test bounds-guarded (see module docstring); None without ref v3."""
    try:
        from crucible6 import ref
        from crucible6.ref import step3
    except ImportError:
        return None
    src = inspect.getsource(step3.phase_pooled_push)
    old = "if j not in resolved and dj == d and C[fj]]"
    if old in src:
        src = src.replace(old, "if j not in resolved and dj == d and 0 <= fj[0] < C.shape[0] and "
                               "0 <= fj[1] < C.shape[1] and C[fj]]")
        ns = dict(step3.__dict__)
        exec(src, ns)
        step3.phase_pooled_push = ns["phase_pooled_push"]
    return ref.step


REF = _guarded_ref()
needs_ref = pytest.mark.skipif(REF is None, reason="crucible6.ref v3 (workstream CD) not available")


def _slow_selected(request) -> bool:
    return "slow" in (request.config.option.markexpr or "")


def v3_worlds(cfg, n, seed0):
    """Half crucible6.gen v3 worlds (agents crowded in every other one), half v3 stress worlds (bonded structures,
    heavy 2-cell blocks with a pusher pair facing one, excitation, marks, conditions, low/near-cap energies)."""
    from crucible6 import gen
    out = []
    for j in range(n // 2):
        p = gen.generate(cfg, seed0 + 7000 + j)
        s = gen.initial_state(cfg, p, seed0 + 7000 + j)
        out.append((p, worlds.crowd(cfg, p, s, seed0 + j) if j % 2 else s))
    j = 0
    while len(out) < n:
        out.append(worlds.stress_world_v3(cfg, seed0 + j))
        j += 1
    return out


def _coverage(cfg, cov, s_before, s_after, ev, p):
    A = cfg.n_agents
    g = np.asarray(ev["push_group"])
    for leader in set(g[g >= 0].tolist()):
        members = np.flatnonzero(g == leader)
        if len(members) >= 2 and (np.asarray(ev["push_mass"])[members] > 0).all():
            cov["pooled_push_2plus"] = cov.get("pooled_push_2plus", 0) + 1
    cov["transfer_e"] = cov.get("transfer_e", 0) + int(np.asarray(ev["transfer_e"]).sum())
    cov["transfer_units"] = cov.get("transfer_units", 0) + int(np.asarray(ev["transfer_units"]).sum())
    cov["heard"] = cov.get("heard", 0) + int(np.asarray(ev["heard_count"]).sum())
    cov["born"] = cov.get("born", 0) + int(np.asarray(ev["born"]).sum())
    if m3spec.parallel(cfg):
        cov["emit_failed"] = cov.get("emit_failed", 0) + int(
            ((np.asarray(ev["actions"]) >= 6 + 2 * cfg.chemistry.n_species)
             & (np.asarray(ev["actions"]) < m2spec.v1_n_actions(cfg)) & (np.asarray(s_before["agent_alive"]) == 1)
             & (np.asarray(ev["ok"]) == 0)).sum())
    if cfg.m3.line_of_sight:
        import jax.numpy as jnp
        cfg_nolos = m3spec.make_cfg(m2=cfg.m2, m3=dataclasses.replace(cfg.m3, line_of_sight=False),
                                    **{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
                                       if f.name not in ("m2", "m3")})
        args = (jnp.asarray(s_after["cell_terrain"]), jnp.asarray(s_after["agent_pos"]),
                jnp.asarray(s_after["agent_alive"]) != 0)
        los = np.asarray(core_v2.delivery(cfg, {"agent_profile": jnp.asarray(p["agent_profile"])}, *args))
        nolos = np.asarray(core_v2.delivery(cfg_nolos, {"agent_profile": jnp.asarray(p["agent_profile"])}, *args))
        cov["los_blocked_pairs"] = cov.get("los_blocked_pairs", 0) + int((nolos & ~los).sum())
    return cov


def run_v3(cfg, step_fn, n_worlds, n_ticks, seed0, coverage=None):
    ws = v3_worlds(cfg, n_worlds, seed0)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in ws])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in ws])
    seqs = [worlds.stress_actions_v3(cfg, np.random.default_rng([seed0, b]), n_ticks) for b in range(n_worlds)]
    acts = np.stack([a for a, _ in seqs], axis=1)
    utt = None if seqs[0][1] is None else np.stack([u for _, u in seqs], axis=1)
    want = [s for _, s in ws]
    for t in range(n_ticks):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t], None if utt is None else utt[t])
        got_s, got_e = jaxb.to_numpy(cfg, S), jaxb.to_numpy(cfg, EV)
        for b, (p, _) in enumerate(ws):
            ws_, we = step_fn(cfg, p, want[b], acts[t, b], utter=None if utt is None else utt[t, b])
            ctx = f"[v3 {cfg.m3.channel} world {seed0 + b} tick {t}]"
            for name, dt, shape in m3spec.state_fields(cfg):
                g, w = np.asarray(got_s[b][name]), np.asarray(ws_[name])
                assert g.dtype == np.dtype(dt) and w.dtype == np.dtype(dt) and g.shape == tuple(shape), (ctx, name)
                assert np.array_equal(g, w), f"{ctx} {name}: jaxb {g.reshape(-1)[:8]} ref {w.reshape(-1)[:8]}"
            R = p["rx_reactants"].shape[0]
            for k, w in we.items():
                g = np.asarray(got_e[b][k])
                if k in ("rx_cell_count", "rx_agent_count"):
                    g = g[:R]
                assert np.array_equal(g, np.asarray(w)), f"{ctx} event {k}: {g} vs {w}"
            if coverage is not None:
                _coverage(cfg, coverage, want[b], ws_, we, p)
            want[b] = ws_


@needs_ref
def test_jaxb_v3_equals_ref_20_worlds_300_ticks():
    cov: dict = {}
    run_v3(CFG3, REF, n_worlds=20, n_ticks=300, seed0=100, coverage=cov)
    for k in ("pooled_push_2plus", "transfer_e", "transfer_units", "heard", "emit_failed", "los_blocked_pairs"):
        assert cov.get(k, 0) > 0, f"v3 case not exercised: {k} ({cov})"


@needs_ref
def test_jaxb_v3_respawn_and_emit_equal_ref():
    cov: dict = {}
    run_v3(CFG3_RESPAWN, REF, n_worlds=6, n_ticks=150, seed0=200, coverage=cov)
    assert cov.get("born", 0) > 0, cov
    run_v3(CFG3_EMIT, REF, n_worlds=6, n_ticks=150, seed0=300)


def test_v3_reduction_to_v2():
    """Contract v3 section 0: emit channel, comm_range = view // 2, utter_cost = emit_cost, one default profile, no
    pooled push, no respawn, no TRANSFER ids -> every base (v2) field equals the v2 world's, bit for bit."""
    m3 = dataclasses.replace(M3, channel="emit", bandwidth=1, comm_range=7 // 2, utter_cost=1, push_pool=False)
    c3 = m3spec.make_cfg(m2=M2Config(), m3=m3, height=16, width=16, n_agents=8)
    c2 = m3spec.make_cfg(m2=M2Config(), height=16, width=16, n_agents=8)
    for seed in (1, 2):
        p3, s3 = worlds.stress_world_v3(c3, 400 + seed)
        p2 = {k: p3[k] for k, _, _ in m2spec.param_fields(c2, p3["rx_reactants"].shape[0], p3["src_y"].shape[0])}
        s2 = {k: s3[k] for k, _, _ in m2spec.state_fields(c2)}
        a, _ = worlds.stress_actions_v3(c3, np.random.default_rng(seed), 80)
        a = np.where(a >= m3spec.base_n_actions(c3), 0, a).astype(np.int32)
        P3, S3, P2, S2 = jaxb.to_jax(c3, p3), jaxb.to_jax(c3, s3), jaxb.to_jax(c2, p2), jaxb.to_jax(c2, s2)
        for t in range(80):
            S3, _ = jaxb.step(c3, P3, S3, a[t])
            S2, _ = jaxb.step(c2, P2, S2, a[t])
            for k in S2:
                assert np.array_equal(np.asarray(S3[k]), np.asarray(S2[k])), (seed, t, k)


def test_v3_batched_equals_single_and_rollout():
    cfg = CFG3
    ws = [worlds.stress_world_v3(cfg, 500 + j) for j in range(3)]
    pjs = [jaxb.to_jax(cfg, p) for p, _ in ws]
    sjs = [jaxb.to_jax(cfg, s) for _, s in ws]
    T = 10
    seqs = [worlds.stress_actions_v3(cfg, np.random.default_rng([5, b]), T) for b in range(3)]
    acts = np.stack([a for a, _ in seqs], 1)
    utt = np.stack([u for _, u in seqs], 1)
    S = jaxb.stack(sjs)
    singles = list(sjs)
    for t in range(T):
        S, EV = jaxb.batch_step(cfg, jaxb.stack(pjs), S, acts[t], utt[t])
        for b in range(3):
            singles[b], ev = jaxb.step(cfg, pjs[b], singles[b], acts[t, b], utt[t, b])
            for k in singles[b]:
                assert np.array_equal(np.asarray(S[k][b]), np.asarray(singles[b][k])), (t, b, k)
            for k in ev:
                assert np.array_equal(np.asarray(EV[k][b]), np.asarray(ev[k])), (t, b, k)
    SR, _ = jaxb.batch_rollout(cfg, jaxb.stack(pjs), jaxb.stack(sjs), acts, utt)
    for k in SR:
        assert np.array_equal(np.asarray(SR[k]), np.asarray(S[k])), k


@pytest.mark.slow
@pytest.mark.parametrize("cfg", [CFG3, CFG3_RESPAWN, CFG3_EMIT], ids=["parallel", "respawn_unlimited", "emit"])
def test_slow_v3_equivalence(cfg, request):
    if not _slow_selected(request):
        pytest.skip("long variant: run with -m slow")
    if REF is None:
        pytest.skip("ref v3 not available")
    run_v3(cfg, REF, n_worlds=24, n_ticks=300, seed0=900)
