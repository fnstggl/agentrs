"""jaxb on contract v4 worlds (INTERFACE_CONTRACTS_v4 3.1-3.5, 3.9, 3.10 with lead rulings N1-N3, N10, N15),
owned by workstream M.

* jaxb v4 == crucible6.ref.step (ref.step4.step_v4, workstream CD) every tick on every state field (v1-v4) and
  every event: >= 20 v4 worlds x 300 ticks of random actions including MEASURE(q) for every q, INSCRIBE, READ,
  VERIFY and records moved by pooled PUSH (contract v4 section 9), plus variants: emit channel with MEASURE noise
  (N1 [OPT]), mixed bodies (instruments / marks off) and respawn; single (v2 sequential) PUSH moving records with a
  bandwidth that does not divide L_rec; records off; instruments off;
* coverage of the v4 rules actually exercised (successful MEASURE of every quantity, failures, INSCRIBE with
  symbols and failing on the per-symbol part, READ ok / blank, VERIFY, records moved by PUSH and cleared by 5.7
  integrity, non-blank speech FIFOs);
* reduction (contract v4 section 0): M4Config.all_off() == the v3 world bit for bit on every v3 field and event
  under v3 actions, v4 fields constant; v4 actions there are charged and fail; with v4 on, v3 actions leave every v3
  field and event equal to the v3 world's;
* batched == single (and rollout) for v4 worlds; formal_bridge = True is refused (N10, contract 3.10).
Fast by default; `-m slow` runs the long variant.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb, schema  # noqa: E402
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile  # noqa: E402
from crucible6.jaxb import m2spec, m3spec, m4spec, worlds  # noqa: E402

DIMS = dict(height=16, width=16, n_agents=8)
CFG4 = m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=M4Config(), **DIMS)            # parallel, pooled PUSH
CFG4_EMIT = m4spec.make_cfg(
    m2=M2Config(),
    m3=M3Config(channel="emit", bandwidth=1, respawn=True, respawn_delay=3,
                profiles=(SensorProfile(), SensorProfile(instruments=False), SensorProfile(marks=False, radius=2))),
    m4=M4Config(measure_noise=3, record_len=12), **DIMS)
CFG4_SINGLE = m4spec.make_cfg(m2=M2Config(), m3=M3Config(push_pool=False, bandwidth=3), m4=M4Config(inscribe_cost=2),
                              **DIMS)                                             # v2 PUSH; L // B_s = 5 frames
CFG4_NOREC = m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=M4Config(records=False), **DIMS)
CFG4_NOINST = m4spec.make_cfg(m2=M2Config(), m3=M3Config(push_pool=False), m4=M4Config(instruments=False), **DIMS)


def noise_key(cfg, b=0):
    """A throwaway run noise key per world slot b for worlds with measure_noise > 0 (C6-ISO-15), None otherwise."""
    return (0xBB67AE85 + 0x9E3779B1 * b) & 0xFFFFFFFF if cfg.m4.measure_noise else None


def _ref_step():
    """crucible6.ref.step (v4 capable); None without ref v4."""
    try:
        from crucible6 import ref
        from crucible6.ref import step4  # noqa: F401
    except ImportError:
        return None
    return ref.step


REF = _ref_step()
needs_ref = pytest.mark.skipif(REF is None, reason="crucible6.ref v4 (workstream CD) not available")


def _slow_selected(request) -> bool:
    return "slow" in (request.config.option.markexpr or "")


def v4_worlds(cfg, n, seed0):
    """Half crucible6.gen v4 worlds (agents crowded in every other one), half v4 stress worlds (records on matter and
    on every bonded structure, heavy blocks with a pusher pair, partly filled speech buffers, stale readings)."""
    from crucible6 import gen
    out = []
    for j in range(n // 2):
        p = gen.generate(cfg, seed0 + 7000 + j)
        s = gen.initial_state(cfg, p, seed0 + 7000 + j)
        out.append((p, worlds.crowd(cfg, p, s, seed0 + j) if j % 2 else s))
    j = 0
    while len(out) < n:
        out.append(worlds.stress_world_v4(cfg, seed0 + j))
        j += 1
    return out


def _coverage(cfg, cov, s0, s1, ev):
    def add(k, v):
        cov[k] = cov.get(k, 0) + int(v)
    d, Q = m4spec.v3_n_actions(cfg), m4spec.n_quantities(cfg)
    a = np.asarray(ev["actions"])
    al = np.asarray(s0["agent_alive"]) == 1
    ok = np.asarray(ev["ok"]) == 1
    for q in range(Q):
        add(f"measure_ok_q{q}", (al & ok & (a == d + q)).sum())
    add("measure_fail", (al & ~ok & (a >= d) & (a < d + Q)).sum())
    add("inscribe_symbols", (np.asarray(ev["inscribed"]) > 0).sum())
    ins = al & (a == d + Q)
    add("inscribe_fail", (ins & ~ok).sum())
    # failed on the per-symbol part: the base was paid, energy after it below inscribe_cost x symbols
    n_sym = (np.asarray(s0["agent_speech"]) > 0).sum(axis=1)
    add("inscribe_fail_symbols", (ins & ~ok & (n_sym > 0)
                                  & (np.asarray(s1["agent_energy"]) < cfg.m4.inscribe_cost * n_sym)).sum())
    add("read_ok", np.asarray(ev["read_ok"]).sum())
    add("read_fail", (al & ~ok & (a == d + Q + 1)).sum())
    add("verify", (al & (a == d + Q + 2)).sum())
    org = np.asarray(ev["origin"])
    H, W = org.shape
    stay = org == np.arange(H * W).reshape(H, W)
    moved = (org >= 0) & ~stay
    had = np.asarray(s0["cell_record"]).reshape(H * W, -1).any(-1)
    add("records_moved_by_push", (moved & had[np.clip(org, 0, None)]).sum())
    before, after = np.asarray(s0["cell_record"]).any(-1), np.asarray(s1["cell_record"]).any(-1)
    # 5.7: a record that stayed on its cell and is gone with the cell's matter (not a cell vacated by PUSH)
    add("records_cleared_by_integrity",
        (stay & before & ~after & (np.asarray(s1["cell_matter"]).sum(-1) == 0)).sum())
    add("speech_nonblank", (np.asarray(s1["agent_speech"]) > 0).any(-1).sum())
    add("born", np.asarray(ev["born"]).sum())


def run_v4(cfg, step_fn, n_worlds, n_ticks, seed0, coverage=None):
    ws = v4_worlds(cfg, n_worlds, seed0)
    P = jaxb.stack([jaxb.to_jax(cfg, p, noise_key=noise_key(cfg, b)) for b, (p, _) in enumerate(ws)])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in ws])
    seqs = [worlds.stress_actions_v4(cfg, np.random.default_rng([seed0, b]), n_ticks) for b in range(n_worlds)]
    acts = np.stack([a for a, _ in seqs], axis=1)
    utt = None if seqs[0][1] is None else np.stack([u for _, u in seqs], axis=1)
    want = [s for _, s in ws]
    for t in range(n_ticks):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t], None if utt is None else utt[t])
        got_s, got_e = jaxb.to_numpy(cfg, S), jaxb.to_numpy(cfg, EV)
        for b, (p, _) in enumerate(ws):
            ws_, we = step_fn(cfg, p, want[b], acts[t, b], utter=None if utt is None else utt[t, b],
                              noise_key=noise_key(cfg, b))
            ctx = f"[v4 {cfg.m3.channel} world {seed0 + b} tick {t}]"
            for name, dt, shape in m4spec.state_fields(cfg):
                g, w = np.asarray(got_s[b][name]), np.asarray(ws_[name])
                assert g.dtype == np.dtype(dt) and w.dtype == np.dtype(dt) and g.shape == tuple(shape), (ctx, name)
                assert np.array_equal(g, w), f"{ctx} {name}: jaxb {g.reshape(-1)[:8]} ref {w.reshape(-1)[:8]}"
            assert set(we) == set(got_e[b]), (ctx, sorted(set(we) ^ set(got_e[b])))
            R = p["rx_reactants"].shape[0]
            for k, w in we.items():
                g = np.asarray(got_e[b][k])
                if k in ("rx_cell_count", "rx_agent_count"):
                    g = g[:R]
                assert np.array_equal(g, np.asarray(w)), f"{ctx} event {k}: {g} vs {w}"
            if coverage is not None:
                _coverage(cfg, coverage, want[b], ws_, we)
            want[b] = ws_


@needs_ref
def test_jaxb_v4_equals_ref_20_worlds_300_ticks():
    cov: dict = {}
    run_v4(CFG4, REF, n_worlds=20, n_ticks=300, seed0=100, coverage=cov)
    Q = m4spec.n_quantities(CFG4)
    need = [f"measure_ok_q{q}" for q in range(Q)] + [
        "measure_fail", "inscribe_symbols", "inscribe_fail", "inscribe_fail_symbols", "read_ok", "read_fail",
        "verify", "records_moved_by_push", "records_cleared_by_integrity", "speech_nonblank"]
    for k in need:
        assert cov.get(k, 0) > 0, f"v4 case not exercised: {k} ({cov})"


@needs_ref
@pytest.mark.parametrize("cfg", [CFG4_EMIT, CFG4_SINGLE, CFG4_NOREC, CFG4_NOINST],
                         ids=["emit_noise_profiles_respawn", "single_push_bw3", "records_off", "instruments_off"])
def test_jaxb_v4_variants_equal_ref(cfg):
    cov: dict = {}
    run_v4(cfg, REF, n_worlds=6, n_ticks=150, seed0=200, coverage=cov)
    if cfg.m4.records:
        for k in ("inscribe_symbols", "read_ok", "records_moved_by_push", "speech_nonblank"):
            assert cov.get(k, 0) > 0, f"v4 case not exercised: {k} ({cov})"
    else:
        assert cov.get("inscribe_symbols", 0) == 0 and cov.get("read_ok", 0) == 0, cov
    if cfg.m4.instruments:
        assert cov.get("measure_ok_q0", 0) > 0, cov
    else:
        assert sum(v for k, v in cov.items() if k.startswith("measure_ok")) == 0, cov
    if cfg is CFG4_EMIT:
        assert cov.get("born", 0) > 0 and cov.get("measure_fail", 0) > 0 and cov.get("read_fail", 0) > 0, cov


@needs_ref
def test_measure_noise_matches_the_declared_stream():
    """N1 [OPT] / V4-5: the noise index range is the reference's, and noisy readings differ from exact ones."""
    from crucible6.ref import step4
    assert m4spec.NOISE_INDEX == step4.NOISE_INDEX
    exact = dataclasses.replace(CFG4_EMIT, m4=dataclasses.replace(CFG4_EMIT.m4, measure_noise=0))
    p, s = worlds.stress_world_v4(CFG4_EMIT, 3)
    acts = np.full(CFG4_EMIT.n_agents, m4spec.a_measure(CFG4_EMIT, 0), np.int32)
    diffs = 0
    for t in range(6):
        sn, _ = jaxb.step(CFG4_EMIT, jaxb.to_jax(CFG4_EMIT, p, noise_key=noise_key(CFG4_EMIT)),
                          jaxb.to_jax(CFG4_EMIT, s), acts)
        se, _ = jaxb.step(exact, jaxb.to_jax(exact, p), jaxb.to_jax(exact, s), acts)
        rn, re_ = np.asarray(sn["agent_reading"]), np.asarray(se["agent_reading"])
        assert np.array_equal(rn[:, 0], re_[:, 0])
        assert (np.abs(rn[:, 1] - re_[:, 1]) <= 3).all()
        diffs += int((rn[:, 1] != re_[:, 1]).sum())
        s = dict(s, tick=np.int64(s["tick"] + 1))
    assert diffs > 0


def _v3_part(cfg3, tree, fields):
    return {k: np.asarray(tree[k]) for k, _, _ in fields(cfg3)}


def test_v4_reduction_to_v3():
    """Contract v4 section 0 [CORE]: instruments = records = formal_bridge = False reproduces the v3 world bit for
    bit on every v3 state field and event under v3 action ids, and the v4 fields stay constant; with v4 on, v3
    actions also leave every v3 field and event equal (the FIFO and records have no physical effect)."""
    for base_m3 in (M3Config(), M3Config(channel="emit", bandwidth=1, push_pool=False)):
        c3 = m3spec.make_cfg(m2=M2Config(), m3=base_m3, **DIMS)
        for m4 in (M4Config.all_off(), M4Config()):
            c4 = m4spec.make_cfg(m2=M2Config(), m3=base_m3, m4=m4, **DIMS)
            for seed in (1, 2):
                p4, s4 = worlds.stress_world_v4(c4, 400 + seed)
                if not m4.records:
                    s4 = dict(s4, agent_speech=np.zeros_like(s4["agent_speech"]),
                              cell_record=np.zeros_like(s4["cell_record"]))
                s3 = {k: s4[k] for k, _, _ in m3spec.state_fields(c3)}
                a, u = worlds.stress_actions_v3(c3, np.random.default_rng(seed), 60)
                P3, S3, P4, S4 = jaxb.to_jax(c3, p4), jaxb.to_jax(c3, s3), jaxb.to_jax(c4, p4), jaxb.to_jax(c4, s4)
                v4_0 = {k: np.asarray(S4[k]) for k in ("agent_speech", "cell_record")}
                ev3_names = [k for k, _, _ in m3spec.event_fields(c3, p4["rx_reactants"].shape[0])]
                for t in range(60):
                    S3, E3 = jaxb.step(c3, P3, S3, a[t], None if u is None else u[t])
                    S4, E4 = jaxb.step(c4, P4, S4, a[t], None if u is None else u[t])
                    for k in S3:
                        assert np.array_equal(np.asarray(S3[k]), np.asarray(S4[k])), (m4, seed, t, k)
                    for k in ev3_names:
                        assert np.array_equal(np.asarray(E3[k]), np.asarray(E4[k])), (m4, seed, t, "event", k)
                    assert not np.asarray(S4["agent_reading"]).any() and not np.asarray(S4["agent_read"]).any()
                    if not m4.records:
                        for k, v in v4_0.items():
                            assert np.array_equal(np.asarray(S4[k]), v), (seed, t, k)


def test_v4_actions_in_v4_off_world_are_charged_and_fail():
    c4 = m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=M4Config.all_off(), **DIMS)
    p, s = worlds.stress_world_v4(c4, 7)
    s = dict(s, agent_speech=np.zeros_like(s["agent_speech"]), agent_alive=np.ones_like(s["agent_alive"]),
             agent_energy=np.full_like(s["agent_energy"], 300))
    d, Q = m4spec.v3_n_actions(c4), m4spec.n_quantities(c4)
    P = jaxb.to_jax(c4, p)
    for a_id in [d + q for q in range(Q)] + [d + Q, d + Q + 1, d + Q + 2]:
        acts = np.full(c4.n_agents, a_id, np.int32)
        S1, EV = jaxb.step(c4, P, jaxb.to_jax(c4, s), acts)
        assert not np.asarray(EV["ok"]).any(), a_id
        cost = c4.basal_cost + schema.action_cost(c4, a_id)
        assert (np.asarray(S1["agent_energy"]) == 300 - cost).all(), a_id
        if REF is not None:
            ws, _ = REF(c4, p, s, acts, utter=np.zeros((c4.n_agents, m3spec.bandwidth(c4)), np.int32))
            for k in ws:
                assert np.array_equal(np.asarray(S1[k]), ws[k]), (a_id, k)


def test_v4_batched_equals_single_and_rollout():
    for cfg in (CFG4, CFG4_EMIT):
        ws = [worlds.stress_world_v4(cfg, 500 + j) for j in range(3)]
        pjs = [jaxb.to_jax(cfg, p, noise_key=noise_key(cfg, j)) for j, (p, _) in enumerate(ws)]
        sjs = [jaxb.to_jax(cfg, s) for _, s in ws]
        T = 10
        seqs = [worlds.stress_actions_v4(cfg, np.random.default_rng([5, b]), T) for b in range(3)]
        acts = np.stack([a for a, _ in seqs], 1)
        utt = None if seqs[0][1] is None else np.stack([u for _, u in seqs], 1)
        S = jaxb.stack(sjs)
        singles = list(sjs)
        for t in range(T):
            S, EV = jaxb.batch_step(cfg, jaxb.stack(pjs), S, acts[t], None if utt is None else utt[t])
            for b in range(3):
                singles[b], ev = jaxb.step(cfg, pjs[b], singles[b], acts[t, b], None if utt is None else utt[t, b])
                for k in singles[b]:
                    assert np.array_equal(np.asarray(S[k][b]), np.asarray(singles[b][k])), (t, b, k)
                for k in ev:
                    assert np.array_equal(np.asarray(EV[k][b]), np.asarray(ev[k])), (t, b, k)
        SR, ER = jaxb.batch_rollout(cfg, jaxb.stack(pjs), jaxb.stack(sjs), acts, utt)
        for k in SR:
            assert np.array_equal(np.asarray(SR[k]), np.asarray(S[k])), k
        assert np.array_equal(np.asarray(ER["read_ok"][-1]), np.asarray(EV["read_ok"]))


def test_formal_bridge_and_short_records_refused():
    """Contract 3.10 / N10: jaxb rejects formal_bridge = True (VERIFY and the theorem registry are reference-only).
    M-V4-1: a speech bandwidth above record_len leaves the FIFO no frame (ref raises inside the step), so jaxb refuses
    that configuration up front."""
    bridge = m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=M4Config(formal_bridge=True), **DIMS)
    p, s = worlds.stress_world_v4(CFG4, 1)
    acts = np.zeros(CFG4.n_agents, np.int32)
    with pytest.raises(NotImplementedError):
        jaxb.step(bridge, jaxb.to_jax(CFG4, p), jaxb.to_jax(CFG4, s), acts)
    short = m4spec.make_cfg(m2=M2Config(), m3=M3Config(bandwidth=4), m4=M4Config(record_len=3), height=8, width=8,
                            n_agents=2)
    from crucible6 import gen, schema
    # M-V4-1 is enforced by the lead in schema.check_v4_config, so the configuration is refused everywhere (already at
    # generation), not only by jaxb.
    with pytest.raises(ValueError, match="M-V4-1"):
        schema.check_v4_config(short)
    with pytest.raises(ValueError, match="M-V4-1"):
        gen.generate(short, 1)


@pytest.mark.slow
@pytest.mark.parametrize("cfg", [CFG4, CFG4_EMIT, CFG4_SINGLE], ids=["parallel_pooled", "emit_noise", "single_push"])
def test_slow_v4_equivalence(cfg, request):
    if not _slow_selected(request):
        pytest.skip("long variant: run with -m slow")
    if REF is None:
        pytest.skip("ref v4 not available")
    run_v4(cfg, REF, n_worlds=24, n_ticks=300, seed0=900)
