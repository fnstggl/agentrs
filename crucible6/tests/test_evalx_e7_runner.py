"""E7/v2 runner (evalx.proc_e7) on pilot seeds with stub backends where the real implementations have not landed
(env.observe v3, jaxb v3 step, jaxb.observe_v3): the reference-only parts run for real; C1(ii), C8 and C9 run
against fakes, including faulty fakes that the runner must catch. Never uses the evaluation seeds."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.env import observe as observe_v2
from crucible6.evalx import proc_e7 as E
from crucible6.evalx.comm import e7oracle as O
from crucible6.evalx.common import Context, events_digest
from crucible6.kernel import canon
from crucible6.ref.step3 import inbox, step_v3


def _names(cfg):
    return E.ref_obs_names(cfg)                                   # schema's layout (v3 names appended, EL-V3-1)


def fake_observe(cfg, params, state, drop_messages=False):
    """Stand-in for EL's env.observe v3 on schema's layout: the base (v1 + v2) prefix from env.observe, the message
    channels from the oracle's expectation (M14 placement), every other v3 entry zero."""
    gnames, vnames = _names(cfg)
    base = observe_v2(np, cfg, gen.public_params(params), state)
    A, V = cfg.n_agents, cfg.view
    grid = np.zeros((A, V, V, len(gnames)), np.float32)
    vec = np.zeros((A, len(vnames)), np.float32)
    nb_g, nb_v = np.asarray(base["grid"]).shape[-1], np.asarray(base["vec"]).shape[-1]
    assert gnames.index("unseen") == nb_g and vnames.index("compass_0") == nb_v      # base = schema's prefix
    grid[..., :nb_g] = base["grid"]
    vec[:, :nb_v] = base["vec"]
    msg, heard = O.expected_message_obs(cfg, params, state)
    if not drop_messages:
        for b in range(msg.shape[3]):
            for q in range(msg.shape[4]):
                grid[..., gnames.index(f"msg_{b}_{q}")] = msg[..., b, q]
    if heard is not None:
        for qi, q in enumerate(O.QUADRANTS):
            for b in range(heard.shape[2]):
                for t in range(heard.shape[3]):
                    vec[:, vnames.index(f"heard_{q}_{b}_{t}")] = heard[:, qi, b, t]
    return {"grid": grid, "vec": vec}


def fakes(**kw) -> E.Backends:
    B = E.Backends(step_ref=lambda c, p, s, a, u: ref.step(c, p, s, a, utter=u),
                   step_envfree=lambda c, p, s, a, u: step_v3(c, p, s, a, utter=u, environment=False),
                   inbox=lambda c, p, s: inbox(c, p, s), observe_ref=fake_observe, obs_names=_names,
                   step_jax=lambda c, p, s, a, u: ref.step(c, p, s, a, utter=u),
                   observe_jax=lambda c, p, s: fake_observe(c, p, s),
                   status={k: {"present": "stub", "commit": None} for k in E.REQUIRED})
    return dataclasses.replace(B, **kw)


def test_prerequisites_refuse_evidence_runs_until_everything_landed():
    st = E.detect_backends(jax=False).status
    assert st["ref_v3"]["present"] and st["schema3_patch"]["present"]
    if not st["env_observe_v3"]["present"]:
        assert "env_observe_v3" in E.check_prerequisites(pilot=False)
    assert E.check_prerequisites(pilot=True) is None
    assert all(min(E.PILOT_SEED_BASE.values()) > max(E.SEED_BASE.values()) + 1000 for _ in [0])


def test_transform_world_round_trips_and_keeps_bonds():
    cfg, p, s0 = E.design_d1()
    for v in range(8):
        c2, p2, s2, cell, dmap = E.transform_world(cfg, p, s0, v)
        assert int(s2["cell_matter"].sum()) == int(s0["cell_matter"].sum())
        assert int(s2["cell_bond"].sum()) == int(s0["cell_bond"].sum())
        (y, x) = cell(5, 5), cell(6, 5)
        a, b = sorted([cell(5, 5), cell(6, 5)])
        ch = 0 if a[0] == b[0] else 1
        assert s2["cell_bond"][a[0], a[1], ch] == 1                  # the boulder's bond follows its cells
    c4, p4, s4 = cfg, p, s0
    for _ in range(4):
        c4, p4, s4, _, _ = E.transform_world(c4, p4, s4, 1)
    for k in s0:
        assert np.array_equal(s4[k], s0[k]), k                         # four quarter turns = identity


@pytest.mark.parametrize("variant", [0, 5])
def test_designed_units_pass(variant, tmp_path):
    B = fakes()
    d1 = E.run_d1(variant, B)
    assert d1["pass"], d1
    d2 = E.run_d2(variant, B)
    assert d2["pass"] and d2["conversions_coincident"] >= 1 and d2["conversions_single"] == 0, d2
    d3 = E.run_d3(variant, B, str(tmp_path))
    assert d3["pass"], {k: v for k, v in d3.items() if not k.startswith("_")}
    erased = E.run_d3(variant, B, str(tmp_path / "erased"), erase_mark=True)
    assert not erased["pass"] and erased["replay"]["hash_equal"] and erased["replay"]["perceives_after_restore"] is False


def test_transfer_turn_check_and_faults():
    cfg = E.build_cfg("E7-T")
    params, s0, _, used = gen.generate_admitted(cfg, E.PILOT_SEED_BASE["E7-T"])
    s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 2))
    ctrl = E.give_controller(cfg, used + 607)
    s, seen = s0, 0
    for _ in range(40):
        a, u = ctrl(s)
        turns = []
        with E.transfer_probe(cfg, turns):
            s1, ev = ref.step(cfg, params, s, a, utter=u)
        c = E.check_transfer_tick(cfg, params, s0, s, s1, ev, turns)
        assert not (c.get("transfer_turn_mismatch") or c.get("recv_mismatch") or c.get("identity_violation")), c
        for rec in turns:
            if rec["ok"]:
                forged = dict(rec, post=dict(rec["post"], energy=rec["post"]["energy"] + 1))
                assert E.check_transfer_turn(cfg, params, forged)                 # a forged turn is reported
                seen += 1
        s = s1
    assert seen > 0


def test_quick_run_with_stubs_passes_and_faulty_stubs_are_caught(tmp_path):
    ctx = Context(raw_dir=tmp_path, procs=1, pilot=True, quick=True, scale="quick")
    res = E.run(ctx, backends=fakes())
    bad = [c for c in res["criteria"] if not c["pass"]]
    assert not bad, [(c["id"], c["value"]) for c in bad]
    assert res["metrics"]["c1"]["delivered_pairs"] > 0 and res["metrics"]["c2"].get("exact", 0) > 0
    units = [u for u in res["metrics"]["designed_detail"]]
    assert len(units) == 6
    # C8: a jaxb step that differs on one field from tick 3 on
    def bad_step(c, p, s, a, u):
        o, e = ref.step(c, p, s, a, utter=u)
        if int(o["tick"]) >= 3:
            o = dict(o, cell_heat=np.array(o["cell_heat"], copy=True))
            o["cell_heat"][0, 0] += 1
        return o, e
    # C9: a jaxb observation with one extra nonzero entry; C1(ii): a reference observation without messages
    def bad_obs(c, p, s):
        o = fake_observe(c, p, s)
        o["vec"] = np.array(o["vec"], copy=True)
        o["vec"][0, -1] = np.float32(1e-9) if o["vec"][0, -1] == 0 else 0.0
        return o
    units_raw = [u for u in res["metrics"]["examples"]]
    assert units_raw == []
    Bbad = fakes(step_jax=bad_step, observe_jax=bad_obs)
    import json
    us = [json.loads(line) for line in (tmp_path / "units.jsonl").read_text().splitlines()]
    jc = E.jax_and_observation_phase(ctx, Bbad, us[:1], [], want_c9=True)
    assert jc["c8"]["mismatching"] == 1 and jc["c9"]["failures"] > 0
    t = dict(config="E7-A", seed=E.PILOT_SEED_BASE["E7-A"], ticks=8, raw_dir=str(tmp_path / "drop"),
             backends=fakes(observe_ref=lambda c, p, s: fake_observe(c, p, s, drop_messages=True)))
    r = E.unit_task(t)
    assert r["c1"]["observation_mismatches"] > 0 or r["c1"].get("delivered_pairs", 0) == 0


def test_real_jaxb_v3_adapter_matches_reference_when_present():
    """C8 / C9 plumbing with the real batched backend (merged from c6/m): the adapter's jaxb step equals the
    reference step on an E7 world (pilot seed), and observe_v3 returns schema's layout."""
    B = E.detect_backends()
    if not (B.status["jaxb_v3_step"]["present"] and B.status["jaxb_observe_v3"]["present"]):
        pytest.skip("jaxb v3 not present")
    for name in ("E7-B", "E7-T"):
        cfg = E.build_cfg(name)
        params, s0, _, used = gen.generate_admitted(cfg, E.PILOT_SEED_BASE[name])
        ctrl = E.random_controller(cfg, used + 503)
        sr = sj = s0
        for _ in range(12):
            a, u = ctrl(sr)
            sr, er = B.step_ref(cfg, params, sr, a, u)
            sj, ej = B.step_jax(cfg, params, sj, a, u)
            R = int(params["rx_reactants"].shape[0])
            assert canon.state_digest(sr, cfg) == canon.state_digest(sj, cfg)
            assert events_digest(er, R) == events_digest(ej, R)
        o = B.observe_jax(cfg, params, sr)
        g, v = E.ref_obs_names(cfg)
        assert o["grid"].shape == (cfg.n_agents, cfg.view, cfg.view, len(g)) and o["vec"].shape == (cfg.n_agents, len(v))
        rep = O.check_message_obs(cfg, params, sr, o["grid"], o["vec"], g, v)
        assert rep["mismatches"] == 0, rep                            # jaxb's message channels follow M14 too
