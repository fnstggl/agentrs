"""Communication evaluation layer: meaning registry, controls C0-C5, causal influence (policy CIC / flip rate and
world-fork message swaps), transmission statistics, and the L3 / L8 decision-rule templates."""
import datetime as dt

import numpy as np
import pytest

from crucible6.evalx.comm import causal, controls, decision, meanings, transmission


# ---------------------------------------------------------------------------------------------- meanings
def _dir_meaning(state, params, sender, tick):
    return (int(state["target"][0] > 0), int(state["target"][1] > 0))


def test_meaning_registry_sealing_and_timing(tmp_path):
    reg = meanings.MeaningRegistry("L3-test", tmp_path / "ev")
    reg.register("dir", _dir_meaning, ("dy", "dx"), rationale="patch direction",
                 asymmetry="patch outside the listener's radius")
    with pytest.raises(meanings.MeaningError):
        reg.evaluate("dir", {"target": (1, -1)}, None, 0, 0)             # not sealed yet
    man = reg.seal()
    assert man["meanings"]["dir"]["attributes"] == ["dy", "dx"] and (tmp_path / "ev" / "L3-test.json").exists()
    assert reg.evaluate("dir", {"target": (1, -1)}, None, 0, 5) == (1, 0)
    with pytest.raises(meanings.MeaningError):
        reg.register("late", _dir_meaning, ("a", "b"), "r", "a")       # sealed: no late registration
    later = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat(timespec="seconds")
    earlier = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).isoformat(timespec="seconds")
    reg.assert_sealed_before(later)
    with pytest.raises(meanings.MeaningError):
        reg.assert_sealed_before(earlier)                              # run started before the meanings existed
    reg.verify_sources()
    with pytest.raises(meanings.MeaningError):
        meanings.MeaningRegistry("x", meanings.P.C6_DIR / "src" / "crucible6")   # never inside the source tree
    with pytest.raises(meanings.MeaningError):
        meanings.MeaningRegistry("y", tmp_path).register("n", _dir_meaning, ("a",), "", "")


def test_obs_decodability_detects_visible_meanings():
    g = np.random.default_rng(0)
    Z = g.integers(0, 3, 400)
    visible = np.eye(3)[Z] + 0.1 * g.normal(size=(400, 3))            # listener sees the meaning
    hidden = g.normal(size=(400, 5))                                   # listener's obs independent of it
    assert meanings.obs_decodability(visible, Z, seed=1)["decodable"] is True
    assert meanings.obs_decodability(hidden, Z, seed=1)["decodable"] is False


# ---------------------------------------------------------------------------------------------- controls
def test_controls_transform_streams():
    g = np.random.default_rng(1)
    U = g.integers(0, 4, (5, 20, 3, 2))
    U[:, ::3] = 0
    assert not controls.apply_control("C1", U).any()
    S, perm = controls.shuffle_streams(U, seed=2)
    assert (perm != np.arange(5)).all() and np.array_equal(S, U[perm])
    R = controls.random_from_marginal(U, seed=3)
    live = np.any(U > 0, axis=-1)
    assert np.array_equal(np.any(R > 0, axis=-1), live)                # when to speak kept
    pool = {tuple(f) for f in controls.channel_marginal(U)}
    assert all(tuple(f) in pool for f in R.reshape(-1, 2)[live.reshape(-1)])
    D = controls.delay(U, 2)
    assert not D[:, :2].any() and np.array_equal(D[:, 2:], U[:, :-2])
    for c in ("C0", "C1", "C2", "C3", "C4"):
        oc = controls.OnlineControl(c, c0_streams=U, seed=2, k=2)
        out = np.stack([np.stack([oc.deliver(e, t, U[e, t]) for t in range(20)]) for e in range(5)])
        ref = controls.apply_control(c, U, seed=2, k=2)
        if c != "C3":
            assert np.array_equal(out, ref), c
        else:
            assert np.array_equal(np.any(out > 0, -1), live)
    with pytest.raises(ValueError):
        controls.apply_control("C5", U)
    with pytest.raises(ValueError):
        controls.derangement(1, 0)


def test_matched_compute_check():
    base = {k: f"v-{k}" for k in controls.MATCHED_KEYS}
    assert controls.matched_compute_mismatches(dict(base), dict(base, channel_ablated_from_step0=True)) == []
    bad = controls.matched_compute_mismatches(dict(base), dict(base, budget="other"))
    assert "budget" in bad and any("C5" in b for b in bad)


# ---------------------------------------------------------------------------------------------- causal
def test_cic_and_flip_rate_on_toy_listeners():
    def listening(obs, h):                                             # action distribution follows the message
        p = np.full(4, 0.02)
        p[obs["msg"] % 4] = 0.94
        return p

    def deaf(obs, h):
        return np.array([0.1, 0.2, 0.3, 0.4])

    def intervene(obs, m):
        return dict(obs, msg=m)
    recs = [{"obs": {"msg": m}, "h": None} for m in range(4) for _ in range(10)]
    pool = list(range(4))
    r1 = causal.cic(recs, listening, intervene, pool, K=8, seed=0)
    r0 = causal.cic(recs, deaf, intervene, pool, K=8, seed=0)
    assert r1["cic_mean"] > 0.3 and r1["cic_ci95"][0] > 0 and 0.6 < r1["flip_rate"] <= 1.0
    assert r0["cic_mean"] == pytest.approx(0.0) and r0["flip_rate"] == 0.0
    assert causal.js_divergence([1, 0], [0, 1]) == pytest.approx(1.0) and causal.js_divergence([.5, .5], [.5, .5]) == 0
    fr = causal.flip_rate(recs, lambda o, h: o["msg"] % 4, intervene, pool, K=8)
    assert 0.6 < fr["flip_rate"] <= 1.0


def _toy_step(cfg, params, state, actions, utter):
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    s["pos"] = s["pos"] + np.asarray(actions)
    s["agent_utter"] = np.asarray(utter).copy()
    s["tick"] = np.int64(int(s["tick"]) + 1)
    return s, {}


def test_message_swap_fork_detects_listening():
    state = {"tick": np.int64(10), "pos": np.zeros(2, np.int64), "agent_utter": np.array([[2, 0], [0, 0]])}

    def policy_listens(s):                     # agent 1 moves by the first symbol agent 0 uttered last tick
        return np.array([0, int(s["agent_utter"][0, 0])]), np.array([[2, 0], [0, 0]])

    def policy_deaf(s):
        return np.array([0, 1]), np.array([[2, 0], [0, 0]])
    r = causal.message_swap_fork(_toy_step, None, None, state, policy_listens, listener=1, sender=0,
                                 new_utter=[3, 0], horizon=5, outcome=lambda s: s["pos"][1])
    assert r["first_action_changed"] and r["first_divergent_tick"] == 10 and r["outcome_diff"] == 1.0
    assert state["agent_utter"][0, 0] == 2                             # the original is untouched (a fork)
    r0 = causal.message_swap_fork(_toy_step, None, None, state, policy_deaf, 1, 0, [3, 0], 5)
    assert not r0["first_action_changed"] and r0["fraction_actions_changed"] == 0.0
    study = causal.swap_study([{"state": state, "listener": 1, "sender": 0}] * 6, _toy_step, None,
                              lambda s: None, lambda s: policy_listens, [[1, 0], [3, 0]], horizon=3, seed=4)
    assert study["first_action_flip_rate"] == 1.0


# ---------------------------------------------------------------------------------------------- transmission
def test_transmission_statistics():
    Z = [(i % 4,) for i in range(200)]
    code = [(1 + z[0],) for z in Z]
    gens = [(Z, code), (Z, code), (Z, [(1 + (z[0] + 1) % 4,) for z in Z])]      # gen 2 relabels every meaning
    rows = transmission.protocol_persistence(gens, n_perm=100)
    assert rows[1]["overlap_gen0"]["overlap"] == 1.0 and rows[2]["overlap_gen0"]["overlap"] == 0.0
    assert rows[2]["mi"]["I_over_HZ"] == pytest.approx(1.0)              # still a code, a different one
    ad = transmission.adoption(Z, code, Z, code, n_perm=100)
    assert ad["overlap_with_incumbents"]["overlap"] == 1.0 and ad["newcomer_mi"]["p"] < 0.02
    x = np.linspace(0, 100, 11)
    fast = [(x, np.minimum(1.0, x / 30)) for _ in range(6)]
    slow = [(x, np.minimum(1.0, x / 90)) for _ in range(6)]
    gain = transmission.newcomer_gain(fast, slow, budget=100, n_boot=2000)
    assert gain["test"]["ci"][0] > 0
    assert transmission.curve_auc([0, 1, 2], [0, 1, 1]) == pytest.approx(0.75)
    Y = np.full((4, 4), 1.0) + 3 * np.eye(4)
    cp = transmission.cross_play(Y, n_boot=500)
    assert cp["gap"] == pytest.approx(3.0) and cp["gap_ci95"][0] > 0


# ---------------------------------------------------------------------------------------------- decision rules
def _l3_data(effect, seed=0, S=6, W=40):
    g = np.random.default_rng(seed)
    base = g.normal(10, 1, (S, W))
    Y = {"C0": base + effect, "C1": base + g.normal(0, .3, (S, W)), "C2": base + g.normal(0, .3, (S, W)),
         "C3": base + g.normal(0, .3, (S, W)), "C5": base + g.normal(0, .3, (S, W))}
    return Y, base - 1.0, np.abs(g.normal(effect / 20, 0.01, (S, 12)))


def test_l3_rule_passes_only_with_benefit_influence_learning_and_independence():
    rule = decision.l3_template("L3-test", "team_net_energy", delta_Y=0.5, meaning="patch_dir")
    Y, Yi, cic = _l3_data(effect=2.0)
    ok = decision.evaluate_l3(rule, Y, Yi, cic, {"mode": "independent", "n_learners": 2})
    assert ok["pass"] and ok["primary_pass"]
    shared = decision.evaluate_l3(rule, Y, Yi, cic, {"mode": "shared", "n_learners": 1})
    assert shared["primary_pass"] and not shared["pass"] and "report_only" in shared
    Yn, Yin, cicn = _l3_data(effect=0.0)
    no = decision.evaluate_l3(rule, Yn, Yin, cicn * 0, {"mode": "independent", "n_learners": 2})
    assert not no["pass"] and not no["c_causal_influence"]["pass"]
    few = decision.evaluate_l3(rule, {k: v[:3] for k, v in Y.items()}, Yi[:3], cic[:3],
                               {"mode": "independent", "n_learners": 2})
    assert not few["pass"] and not few["population"]["seeds_ok"]
    gated = decision.l3_template("L3-test", "y", 0.5, gate_secondary=True)
    r = decision.evaluate_l3(gated, Y, Yi, cic, {"mode": "independent", "n_learners": 2},
                             secondary={"mi": {"p": 0.2, "null": "cluster"}})
    assert r["primary_pass"] and not r["pass"]                         # secondary gates only when registered so


def test_l8_rule():
    rule = decision.l8_template("L8-test", "y", budget=1e6, delta_auc=0.1, record_min_fraction=0.5)
    g = np.random.default_rng(2)
    base = g.normal(1, .1, (5, 20))
    auc = {"C0": base + 0.5, "C5": base, "marks_off": base + 0.05}
    r = decision.evaluate_l8(rule, auc, base + 1, base, [True] * 7 + [False] * 3,
                             {"mode": "groups", "n_learners": 2})
    assert r["pass"]
    r2 = decision.evaluate_l8(rule, auc, base, base, [True] * 7 + [False] * 3, {"mode": "groups", "n_learners": 2})
    assert not r2["pass"] and not r2["b_mid_training_ablation"]["pass"]
