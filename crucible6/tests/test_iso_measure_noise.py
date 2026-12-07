"""C6-ISO-15 (review R-E11v6-3): MEASURE noise is keyed by the run's noise key, never by the hidden world seed.

With ``measure_noise = n > 0`` a reading is ``value + u - n``, ``u = rng.uniform_int(noise_key, tick, STREAM_ENV,
NOISE_INDEX + slot, 2n + 1)``. ``noise_key`` is a uint32 derived orchestrator-side from a run secret
(``ref.step4.derive_noise_key``) and handed to the simulator only: ``ref.step(..., noise_key=k)``, the jaxb params
layout (``params_to_jax(..., noise_key=k)``) and ``kernel.store.resolve_step(backend, noise_key=k)`` for runs, replay
and resume. Before the fix the draw was keyed by ``params["seed"]``, so a MEASURE of a known quantity (matter on ROCK
is always 0) read a deterministic function of the seed, which generates the hidden laws.

* fail closed: no key, no noisy reading (ref raises at the draw, jaxb refuses to trace); bad keys are refused;
* same key -> same noise, other key -> other noise, noise == the declared draw, |noise| <= n, on both backends;
* the world seed is out of the draw: on ROCK the reading is the keyed draw whatever params["seed"] is, and the
  reviewer's C18' MEASURE differential on a family world finds no hidden key (seed included) that moves a reading;
* ref == jaxb with noise on: several worlds x ticks, one key per world slot, both channels, step and rollout;
* replay (E1) at trace level 3 on both backends, resume after an interruption, a wrong or missing key detected,
  and the key absent from every byte the run store wrote;
* isolation (E11 model): the key is in no cfg, params, state, event or observation layout, ``env.public`` withholds
  it, ``observe`` refuses it, and changing it changes only the reading fields of the learner's observation;
* measure_noise = 0 (every family): any key is ignored and the jaxb layout is exactly the pre-fix layout;
* the identifiability gate (evaluator-side) keeps its verdict: the noise is common-mode across the programs it
  compares, so its fixed key does not matter.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, jaxb, ref, rng, schema  # noqa: E402
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile  # noqa: E402
from crucible6.env.observe import observe  # noqa: E402
from crucible6.env.public import RUN_SECRETS, WITHHELD, public_params  # noqa: E402
from crucible6.gen import identify  # noqa: E402
from crucible6.gen.families4 import family_config  # noqa: E402
from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state  # noqa: E402
from crucible6.iso import leak  # noqa: E402
from crucible6.jaxb import m3spec, m4spec, worlds  # noqa: E402
from crucible6.kernel import runner  # noqa: E402
from crucible6.kernel.store import ReplayDivergence, RunStore, resolve_step  # noqa: E402
from crucible6.ref import step4  # noqa: E402

SECRET = np.random.default_rng(15).bytes(32)              # a throwaway run secret: tests mint their own
OTHER_SECRET = np.random.default_rng(16).bytes(32)
KEY = step4.derive_noise_key(SECRET, "run")
KEY2 = step4.derive_noise_key(OTHER_SECRET, "run")
DIMS = dict(height=16, width=16, n_agents=8)
NOISY = {
    "emit": m4spec.make_cfg(
        m2=M2Config(), m3=M3Config(channel="emit", bandwidth=1, respawn=True, respawn_delay=3,
                                   profiles=(SensorProfile(), SensorProfile(instruments=False))),
        m4=M4Config(measure_noise=3, record_len=12), **DIMS),
    "parallel": m4spec.make_cfg(m2=M2Config(), m3=M3Config(), m4=M4Config(measure_noise=2), **DIMS),
}


def exact(cfg):
    return dataclasses.replace(cfg, m4=dataclasses.replace(cfg.m4, measure_noise=0))


def silent(cfg):
    B = m3spec.bandwidth(cfg)
    return np.zeros((cfg.n_agents, B), np.int32) if B else None


def measure_all(cfg, t):
    """Every slot MEASUREs, quantities cycled over slots and ticks."""
    Q = m4spec.n_quantities(cfg)
    return np.array([m4spec.a_measure(cfg, (t + i) % Q) for i in range(cfg.n_agents)], np.int32)


def declared_noise(cfg, key, t, i):
    n = int(cfg.m4.measure_noise)
    return int(rng.uniform_int(np, np.uint32(key), np.int64(t), rng.STREAM_ENV, m4spec.NOISE_INDEX + i, 2 * n + 1)) - n


def np_tree(tree):
    return {k: np.asarray(v) for k, v in tree.items()}


# ------------------------------------------------------------------------------------------------ the key itself
def test_derive_noise_key_is_a_one_way_function_of_secret_and_label():
    assert KEY == step4.derive_noise_key(SECRET, "run") and 0 <= KEY < 1 << 32
    assert KEY != KEY2 != step4.derive_noise_key(SECRET, "run/1")
    keys = {step4.derive_noise_key(SECRET, f"slot{b}") for b in range(256)}
    assert len(keys) == 256 and all(0 <= k < 1 << 32 for k in keys)
    with pytest.raises(ValueError):
        step4.derive_noise_key(SECRET[:15], "run")                  # too short to be a secret
    assert m4spec.NOISE_INDEX == step4.NOISE_INDEX


def test_no_key_no_noisy_reading_and_bad_keys_are_refused():
    cfg = NOISY["emit"]
    p, s = worlds.stress_world_v4(cfg, 3)
    acts = measure_all(cfg, 0)
    _, ev = ref.step(cfg, p, s, acts, noise_key=KEY)
    assert (ev["measure_q"] >= 0).any()                             # some MEASURE succeeds here
    with pytest.raises(ValueError, match="C6-ISO-15"):
        ref.step(cfg, p, s, acts)                                   # ref: raises at the draw
    with pytest.raises(ValueError, match="C6-ISO-15"):
        resolve_step("ref")(cfg, p, s, acts)
    wait = np.full(cfg.n_agents, schema.A_WAIT, np.int32)
    ref.step(cfg, p, s, wait)                                       # no MEASURE, no draw: no key needed (admission)
    with pytest.raises(ValueError, match="C6-ISO-15"):
        jaxb.step(cfg, jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s), wait)   # jaxb: refuses to trace
    with pytest.raises(ValueError, match="C6-ISO-15"):
        resolve_step("jaxb")(cfg, p, s, wait)
    for bad in (-1, 1 << 32, 1.5, True, np.array([1, 2])):
        with pytest.raises(ValueError):
            ref.step(cfg, p, s, acts, noise_key=bad)
        with pytest.raises(ValueError):
            jaxb.params_to_jax(cfg, p, noise_key=bad)
    with pytest.raises(ValueError):
        jaxb.to_jax(cfg, s, noise_key=KEY)                          # a key belongs to params, not to a state


# ------------------------------------------------------------------------------------------------ key semantics
@pytest.mark.parametrize("name", sorted(NOISY))
def test_same_key_same_noise_other_key_other_noise_on_both_backends(name):
    cfg = NOISY[name]
    cx, n = exact(cfg), int(cfg.m4.measure_noise)
    for w in range(2):
        p, s = worlds.stress_world_v4(cfg, 40 + w)
        P = {k: jaxb.to_jax(cfg, p, noise_key=k) for k in (KEY, KEY2)}
        diff, drawn = 0, 0
        for t in range(10):
            acts, u = measure_all(cfg, t), silent(cfg)
            r1, e1 = ref.step(cfg, p, s, acts, u, noise_key=KEY)
            r1b, _ = ref.step(cfg, p, s, acts, u, noise_key=KEY)
            r2, _ = ref.step(cfg, p, s, acts, u, noise_key=KEY2)
            rx, ex = ref.step(cx, p, s, acts, u)
            assert np.array_equal(r1["agent_reading"], r1b["agent_reading"])
            for k, r in ((KEY, r1), (KEY2, r2)):
                j, _ = jaxb.step(cfg, P[k], jaxb.to_jax(cfg, s), acts, u)
                for f in r:
                    assert np.array_equal(np.asarray(j[f]), r[f]), (name, w, t, f)
            for f in r1:                                            # noise touches the reading only
                if f != "agent_reading":
                    assert np.array_equal(r1[f], rx[f]) and np.array_equal(r2[f], rx[f]), (name, f)
            assert np.array_equal(e1["measure_q"], ex["measure_q"])
            for i in np.flatnonzero(e1["measure_q"] >= 0):
                tick = int(s["tick"])
                for k, r in ((KEY, r1), (KEY2, r2)):
                    noise = int(r["agent_reading"][i, 1]) - int(rx["agent_reading"][i, 1])
                    assert noise == declared_noise(cfg, k, tick, i) and abs(noise) <= n
                diff += int(r1["agent_reading"][i, 1] != r2["agent_reading"][i, 1])
                drawn += 1
            s = r1
        assert drawn >= 20 and diff >= drawn // 3, (name, w, drawn, diff)


# ------------------------------------------------------------------------------------------------ seed independence
def _rock_world(seed):
    """Three agents around one ROCK cell, all facing it: MEASURE(matter_0) there reads exactly 0 + noise."""
    cfg = tiny_config(H=9, W=9, n_agents=3, n_species=2, n_atoms=2, n_symbols=4, m2=M2Config(law_conditions=False),
                      m3=M3Config(push_pool=False, channel="emit", bandwidth=1), m4=M4Config(measure_noise=2))
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(3, 50), v2={"species_bond_aff": [3, 3]})
    p = dict(p, seed=np.asarray(seed, np.uint32))
    terrain = np.zeros((9, 9), np.int32)
    terrain[4, 5] = schema.TERRAIN_ROCK
    s = tiny_state(cfg, terrain=terrain, agents=[dict(pos=(4, 4), dir=1, energy=900), dict(pos=(3, 5), dir=2,
                                                                                            energy=900),
                                                 dict(pos=(5, 5), dir=0, energy=900)])
    return cfg, p, s


def test_reading_on_rock_is_the_keyed_draw_whatever_the_world_seed():
    """The R-E11v6-3 channel: matter on ROCK is 0, so the reading IS the noise. It must equal the keyed draw for
    every world seed (and differ from the old seed-keyed draw), on both backends."""
    cfg, _, _ = _rock_world(0)
    q1 = np.full(3, m4spec.a_measure(cfg, 1), np.int32)
    seeds = (0, 1, 12345, 0xFFFFFFFF, 7_000_001)
    got = {}
    old_draw = {sd: [[declared_noise(cfg, sd, t, i) for i in range(3)] for t in range(12)] for sd in seeds}
    for key in (KEY, KEY2):
        for sd in seeds:
            _, p, s = _rock_world(sd)
            P = jaxb.to_jax(cfg, p, noise_key=key)
            S = jaxb.to_jax(cfg, s)
            seq = []
            for t in range(12):
                s, ev = ref.step(cfg, p, s, q1, noise_key=key)
                S, _ = jaxb.step(cfg, P, S, q1)
                assert np.array_equal(np.asarray(S["agent_reading"]), s["agent_reading"])
                assert ev["ok"].tolist() == [1, 1, 1] and (s["agent_reading"][:, 0] == 2).all()
                want = [declared_noise(cfg, key, t, i) for i in range(3)]
                assert s["agent_reading"][:, 1].tolist() == want, (key, sd, t)
                seq.append(want)
            got[key, sd] = seq
        assert len({tuple(map(tuple, got[key, sd])) for sd in seeds}) == 1       # seed-free
    assert got[KEY, 0] != got[KEY2, 0]                                           # key-dependent
    assert len({tuple(map(tuple, old_draw[sd])) for sd in seeds}) > 1            # the old draw depended on the seed
    assert all(old_draw[sd] != got[KEY, sd] for sd in seeds)


def test_measure_differential_on_a_family_world_no_hidden_key_moves_a_noisy_reading():
    """The reviewer's C18' MEASURE differential (docs/reviews/m4_e11v6_evidence/measure_diff_v6.py) at noise 2 with a
    fixed run key: every agent MEASUREs every quantity, each hidden param is perturbed (+1, roll) with the state
    fixed, the tick is stepped and the learner observation rebuilt as the simulator does. Before the fix `seed`
    moved the readings; now no hidden key does, while changing the run key does (the differential can see it)."""
    base = family_config("M4-regulatory")
    cfg = dataclasses.replace(base, m4=dataclasses.replace(base.m4, measure_noise=2))
    p = {k: np.asarray(v) for k, v in gen.generate(cfg, 7_000_001).items()}
    s0 = gen.initial_state(cfg, p, 7_000_001)
    A, Q = cfg.n_agents, m4spec.n_quantities(cfg)
    vn = list(schema.obs_vec_fields(cfg))
    rd = [i for i, nm in enumerate(vn) if nm.startswith("reading")]
    rounds = [np.array([m4spec.a_measure(cfg, (sh + i) % Q) for i in range(A)], np.int32) for sh in range(0, Q, A)]

    def readings(pp, key=KEY):
        out = []
        for acts in rounds:
            s1, _ = ref.step(cfg, pp, s0, acts, utter=silent(cfg), noise_key=key)
            out.append(leak.reset_observation(cfg, pp, s1)["vec"][:, rd])
        return out

    b = readings(p)
    assert sum(int((x != 0).sum()) for x in b) > 0
    assert any(not np.array_equal(x, y) for x, y in zip(b, readings(p, KEY2)))
    moved, errors, tried = [], [], []
    for k in sorted(p):
        if k not in schema.HIDDEN_PARAMS:
            continue
        for how in ("plus1", "roll"):
            a = p[k]
            pk = dict(p)
            pk[k] = (a + 1).astype(a.dtype) if how == "plus1" or a.ndim == 0 else np.roll(a, 1, axis=0)
            try:
                o = readings(pk)
            except Exception:  # noqa: BLE001  (e.g. rx_cond rows that are no longer valid programs, as in the review)
                errors.append(k)
                continue
            tried.append(k)
            if any(not np.array_equal(x, y) for x, y in zip(o, b)):
                moved.append((k, how))
    assert "seed" in tried and "seed" not in errors
    assert moved == [], moved


# ------------------------------------------------------------------------------------------------ ref == jaxb
def _worlds(cfg, n, seed0):
    out = []
    for j in range(n // 2):
        p = gen.generate(cfg, seed0 + j)
        out.append((p, worlds.crowd(cfg, p, gen.initial_state(cfg, p, seed0 + j), seed0 + j)))
    while len(out) < n:
        out.append(worlds.stress_world_v4(cfg, seed0 + len(out)))
    return out


@pytest.mark.parametrize("name", sorted(NOISY))
def test_ref_equals_jaxb_with_noise_over_worlds_ticks_and_per_slot_keys(name):
    cfg, B, T = NOISY[name], 4, 60
    ws = _worlds(cfg, B, 300)
    keys = [step4.derive_noise_key(SECRET, f"slot{b}") for b in range(B)]
    P = jaxb.stack([jaxb.to_jax(cfg, p, noise_key=keys[b]) for b, (p, _) in enumerate(ws)])
    S0 = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in ws])
    seqs = [worlds.stress_actions_v4(cfg, np.random.default_rng([15, b]), T) for b in range(B)]
    acts = np.stack([a for a, _ in seqs], axis=1)
    utt = None if seqs[0][1] is None else np.stack([u for _, u in seqs], axis=1)
    want = [s for _, s in ws]
    S, noisy = S0, 0
    for t in range(T):
        S, EV = jaxb.batch_step(cfg, P, S, acts[t], None if utt is None else utt[t])
        got_s, got_e = jaxb.to_numpy(cfg, S), jaxb.to_numpy(cfg, EV)
        for b, (p, _) in enumerate(ws):
            ws_, we = ref.step(cfg, p, want[b], acts[t, b], None if utt is None else utt[t, b], noise_key=keys[b])
            for f, _, _ in m4spec.state_fields(cfg):
                assert np.array_equal(np.asarray(got_s[b][f]), ws_[f]), (name, b, t, f)
            R = p["rx_reactants"].shape[0]
            for k, v in we.items():
                g = np.asarray(got_e[b][k])
                assert np.array_equal(g[:R] if k in ("rx_cell_count", "rx_agent_count") else g, v), (name, b, t, k)
            noisy += int((we["measure_q"] >= 0).sum())
            want[b] = ws_
    assert noisy > 50, noisy
    SR, _ = jaxb.batch_rollout(cfg, P, S0, acts, utt, keep_events=False)
    for k in SR:
        assert np.array_equal(np.asarray(SR[k]), np.asarray(S[k])), k


# ------------------------------------------------------------------------------------------------ replay and resume
def _policy(cfg):
    d, Q = m4spec.v3_n_actions(cfg), m4spec.n_quantities(cfg)

    def act(state):
        t = int(state["tick"])
        if t % 6 == 5:
            return np.array([schema.A_MOVE if i % 2 else schema.A_TURN_R for i in range(cfg.n_agents)], np.int32)
        return np.array([d + (t + i) % Q for i in range(cfg.n_agents)], np.int32)
    return act


def test_replay_and_resume_reproduce_with_noise_and_the_store_never_holds_the_key(tmp_path):
    cfg = NOISY["emit"]                         # the store replays without utterances: emit channel
    p, s0 = worlds.stress_world_v4(cfg, 7)      # starts at tick 2**33 + 11 (the draw's high tick word is used)
    seed, T, t0 = int(p["seed"]), 48, int(s0["tick"])
    step = resolve_step("ref", noise_key=KEY)
    drawn = []
    full = runner.run(cfg, seed, _policy(cfg), T, RunStore(tmp_path, "full"), checkpoint_every=16, trace_level=3,
                      step_fn=step, params=p, state0=s0, chunk_ticks=8,
                      on_step=lambda a, b, c, ev: drawn.append(int((ev["measure_q"] >= 0).sum())))
    assert sum(drawn) > 100
    st = RunStore(tmp_path, "full")
    assert st.verify(step_fn=resolve_step("ref", noise_key=KEY))["tick_hashes"] == T
    assert st.verify(step_fn=resolve_step("jaxb", noise_key=KEY))["tick_hashes"] == T     # cross-backend E1
    mid = st.checkpoints()[1]                                       # restore from a mid-run checkpoint
    assert t0 < int(mid["tick"]) < t0 + T
    end = st.replay(mid["state_sha"], t0 + T, step)
    assert int(end["tick"]) == t0 + T and st.last_replay["tick_hashes"] == t0 + T - int(mid["tick"])
    with pytest.raises(ReplayDivergence):
        st.verify(step_fn=resolve_step("ref", noise_key=KEY2))      # a wrong key diverges at the first reading
    with pytest.raises(ValueError, match="C6-ISO-15"):
        st.verify()                                                 # no key: refused, never silently seed-keyed
    # restore: interrupted at tick 20, resumed to T with the same key -> the uninterrupted run, bit for bit
    part = runner.run(cfg, seed, _policy(cfg), 20, RunStore(tmp_path, "cut"), checkpoint_every=16, trace_level=3,
                      step_fn=step, params=p, state0=s0, chunk_ticks=8)
    assert part.tick == t0 + 20
    res = runner.run(cfg, seed, _policy(cfg), T, RunStore(tmp_path, "cut"), checkpoint_every=16, trace_level=3,
                     step_fn=step, params=p, state0=s0, chunk_ticks=8)
    assert res.resumed_from == t0 + 20 and res.sha == full.sha
    assert RunStore(tmp_path, "cut").verify(step_fn=step)["tick_hashes"] == T
    # nothing the store wrote holds the key or the secret
    pats = [KEY.to_bytes(4, "little"), KEY.to_bytes(4, "big"), str(KEY).encode(), f"{KEY:08x}".encode(), SECRET]
    n_files = 0
    for root, _, files in os.walk(tmp_path):
        for fn in files:
            with open(os.path.join(root, fn), "rb") as fh:
                data = fh.read()
            n_files += 1
            assert not any(x in data for x in pats), fn
    assert n_files > 10


# ------------------------------------------------------------------------------------------------ isolation (E11)
def test_the_key_is_in_no_layout_and_never_reaches_observe():
    cfg = NOISY["parallel"]
    p, s = worlds.stress_world_v4(cfg, 11)
    names = ([n for n, _, _ in schema.state_fields(cfg)] + [n for n, _, _ in schema.event_fields(cfg, 4)]
             + [n for n, _, _ in schema.param_fields(cfg, 4, 2)] + list(schema.obs_vec_fields(cfg))
             + list(schema.obs_grid_channels(cfg)))
    assert m4spec.NOISE_KEY not in names and "noise_key" not in cfg.to_json() and str(KEY) not in cfg.to_json()
    assert m4spec.NOISE_KEY in RUN_SECRETS and m4spec.NOISE_KEY in WITHHELD
    assert m4spec.NOISE_KEY not in schema.HIDDEN_PARAMS              # not a world param: no hash, no store, no audit
    layout = jaxb.params_to_jax(cfg, p, noise_key=KEY)
    assert int(layout[m4spec.NOISE_KEY]) == KEY and layout[m4spec.NOISE_KEY].dtype == np.uint32
    assert m4spec.NOISE_KEY not in public_params(layout)
    assert m4spec.NOISE_KEY not in jaxb.to_numpy(cfg, layout)        # back to canonical params: dropped
    with pytest.raises(ValueError, match="hidden params"):
        observe(np, cfg, {m4spec.NOISE_KEY: np.uint32(KEY)}, s)


def test_changing_the_key_changes_only_the_reading_fields_of_the_learner_observation():
    cfg = NOISY["parallel"]
    vn = list(schema.obs_vec_fields(cfg))
    noise_cols = [i for i, nm in enumerate(vn) if nm == "reading_neg" or nm.startswith("reading_bit_")]
    other_cols = [i for i in range(len(vn)) if i not in noise_cols]
    seen = 0
    for w in range(2):
        p, s = worlds.stress_world_v4(cfg, 60 + w)
        acts, utt = worlds.stress_actions_v4(cfg, np.random.default_rng([60, w]), 20)
        s1 = s2 = s
        for t in range(20):
            s1, _ = ref.step(cfg, p, s1, acts[t], utt[t], noise_key=KEY)
            s2, _ = ref.step(cfg, p, s2, acts[t], utt[t], noise_key=KEY2)
            for f in s1:
                if f != "agent_reading":
                    assert np.array_equal(s1[f], s2[f]), (w, t, f)
            o1, o2 = leak.reset_observation(cfg, p, s1), leak.reset_observation(cfg, p, s2)
            assert np.array_equal(o1["grid"], o2["grid"])
            assert np.array_equal(o1["vec"][:, other_cols], o2["vec"][:, other_cols])
            seen += int((o1["vec"][:, noise_cols] != o2["vec"][:, noise_cols]).any(axis=1).sum())
    assert seen > 0                                                  # the noise itself does reach the readings


# ------------------------------------------------------------------------------------------------ noise 0
def test_noise_zero_ignores_any_key_and_keeps_the_exact_layout():
    for cfg, with_jaxb in ((exact(NOISY["emit"]), True), (family_config("M4-thermal"), False)):
        assert cfg.m4.measure_noise == 0
        p, s = worlds.stress_world_v4(cfg, 21)
        acts, utt = worlds.stress_actions_v4(cfg, np.random.default_rng(21), 12)
        plain = jaxb.to_jax(cfg, p)
        R, S_ = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        assert set(plain) == {n for n, _, _ in schema.param_fields(cfg, R, S_)} | {"rx_valid", "src_valid"}
        keyed = jaxb.to_jax(cfg, p, noise_key=KEY)
        a = {k: s for k in (None, 0, KEY, KEY2)}
        ja, jb = jaxb.to_jax(cfg, s), jaxb.to_jax(cfg, s)
        for t in range(12):
            u = None if utt is None else utt[t]
            out = {k: ref.step(cfg, p, a[k], acts[t], u, noise_key=k) for k in a}
            for k in a:
                for f in out[None][0]:
                    assert np.array_equal(out[k][0][f], out[None][0][f]), (k, t, f)
                for f in out[None][1]:
                    assert np.array_equal(out[k][1][f], out[None][1][f]), (k, t, f)
                a[k] = out[k][0]
            if with_jaxb and t < 6:                                  # jaxb: with and without a key, = ref
                ja, _ = jaxb.step(cfg, plain, ja, acts[t], u)
                jb, _ = jaxb.step(cfg, keyed, jb, acts[t], u)
                for f in out[None][0]:
                    assert np.array_equal(np.asarray(ja[f]), out[None][0][f]), (t, f)
                    assert np.array_equal(np.asarray(jb[f]), out[None][0][f]), (t, f)


# ------------------------------------------------------------------------------------------------ evaluator side
def test_identifiability_gate_verdict_does_not_depend_on_noise_or_its_key(monkeypatch):
    """The gate (gen.identify, run at admission) MEASUREs with its fixed evaluator-side key; its readings never leave
    the evaluator and the noise is common-mode across the programs it compares, so the verdict is the noise-free one
    for any key (admission of a noisy family is unchanged)."""
    base = family_config("M4-thermal")
    noisy = dataclasses.replace(base, m4=dataclasses.replace(base.m4, measure_noise=2))
    p = gen.generate(base, 2887281511)
    s0 = gen.initial_state(base, p, 2887281511)
    want = identify.identifiable(base, p, s0)
    assert want["ok"]
    assert identify.identifiable(noisy, p, s0) == want
    monkeypatch.setattr(identify, "GATE_NOISE_KEY", KEY2)
    assert identify.identifiable(noisy, p, s0) == want
