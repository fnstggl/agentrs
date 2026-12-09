"""WS-DX R1: Family A D3 for all five types (learner-level interventions, nuisance variants, placebo, adversarial
worlds and policies, weak positives, the R1 study labels) and the layout-unit statistics (protocol 4.4, 8.6-8.7)."""
import numpy as np
import pytest

from crucible6 import schema
from crucible6.discovery import disc_metric as DM
from crucible6.discovery import disc_variants as DV
from crucible6.discovery import levels as LV
from crucible6.discovery import rollout as RO
from crucible6.discovery.disc_verifier import DISC_D3, DiscClaim, DiscVerifier, disc_protocol_sha256, vanish_test
from crucible6.discovery.verifier import Arm

FAST = dict(LV.VERIFIER, bootstrap_resamples=200, oe_ticks=48, oe_min_compared=20, intervention_min_forks=2,
            disc_episodes_per_world=2)


@pytest.fixture(scope="module")
def sets():
    return {mt: (DM.family_set(f"A-{mt}", 3, "val", start=40), DM.family_set(f"A-{mt}", 3, "test-novel", start=40))
            for mt in DM.MTYPES}


def test_trigger_actions_and_ablation_map():
    cfg = DM.family_set("A-intake", 1, "val", start=40)[0].cfg
    K = cfg.chemistry.n_species
    assert DV.trigger_actions(cfg, "intake") == [schema.a_react(cfg)]
    assert DV.trigger_actions(cfg, "thermal") == DV.trigger_actions(cfg, "ignition") == [schema.a_heat(cfg)]
    assert DV.trigger_actions(cfg, "mixing") == [schema.a_release(cfg, k) for k in range(K)]
    for mt in DM.MTYPES:
        m = DV.ablation_map(cfg, mt)
        trig = set(DV.trigger_actions(cfg, mt))
        assert len(m) == schema.n_actions(cfg)
        for a in range(len(m)):
            assert m[a] == (schema.A_WAIT if a in trig else a)


def test_rollout_action_map_executes_the_intervention():
    from crucible6.discovery.disc_policies import TriggerSpam
    ws, recs = DM.family_set("A-intake", 2, "val", start=40)
    pol = TriggerSpam(ws.cfg, "intake", p_trigger=0.9)
    aux = DM.record_aux(recs)
    det = DM.attributed_detector(ws.cfg)
    e0 = RO.run_episode(ws.cfg, pol, {}, ws, RO.policy_key("am"), T=24, detector=det, aux=aux)
    e1 = RO.run_episode(ws.cfg, pol, {}, ws, RO.policy_key("am"), T=24, detector=det,
                        aux=dict(aux, action_map=DV.ablation_map(ws.cfg, "intake")))
    react = schema.a_react(ws.cfg)
    assert (e0.rec["actions"] == react).sum() > 10 and (e1.rec["actions"] == react).sum() == 0


def test_nuisance_set_relabels_consistently_and_keeps_the_mechanism(sets):
    for mt in ("thermal", "mixing", "catalysis", "intake"):
        (ws, recs), _ = sets[mt]
        nu, nrec = DV.nuisance_set(ws, recs)
        assert nu.provenance["parent_set_id"] == ws.provenance["set_id"]
        for p, s, rec, p2, s2, r2 in zip(ws.params, ws.states, recs, nu.params, nu.states, nrec):
            perm = r2["variant"]["species_relabel"]
            assert perm != list(range(len(perm)))
            for role, k in rec["roles"].items():
                ks = k if isinstance(k, list) else [k]
                k2 = r2["roles"][role] if isinstance(k, list) else [r2["roles"][role]]
                assert [perm[x] for x in ks] == k2
                for a, b in zip(ks, k2):
                    assert np.array_equal(np.asarray(s["cell_matter"])[..., a], np.asarray(s2["cell_matter"])[..., b])
            # agents redrawn into the reachable region, on empty cells, not where they were
            assert not np.array_equal(s["agent_pos"], s2["agent_pos"])
            for (y, x) in s2["agent_pos"]:
                assert np.asarray(s2["cell_matter"])[y, x].sum() == 0
        # the evaluator's privileged plan still works on the relabelled, redrawn worlds
        lab = DM.lab_interventions(nu, nrec, FAST)
        assert lab["effect_rate_do_cause"] >= 0.5 and lab["effect_rate_do_null"] == 0.0


def test_knockout_and_placebo_are_structural_zeros(sets):
    """The cause-knockout and the law-absent placebo give a zero caused rate BY CONSTRUCTION (the detector needs the
    law's own reaction), so the verifier spends no rollouts on the placebo; the placebo is observation-equivalent."""
    from crucible6.discovery.disc_policies import TriggerSpam
    from crucible6.env.observe import observe
    from crucible6.env.public import cell_solid, public_params
    for mt in DM.MTYPES:
        (ws, recs), _ = sets[mt]
        ko, krec = DV.knockout_set(ws, recs)
        pl, prec = DV.law_absent_set(ws, recs)
        for s, s_ko, p, p_pl in zip(ws.states, ko.states, ws.params, pl.params):
            o = observe(np, ws.cfg, public_params(p), s, solid=cell_solid(np, ws.cfg, p, s))
            o2 = observe(np, ws.cfg, public_params(p_pl), s, solid=cell_solid(np, ws.cfg, p_pl, s))
            assert all(np.array_equal(o[k], o2[k]) for k in o)
        det = DM.attributed_detector(ws.cfg)
        aux = DM.record_aux(recs)
        for w in (ko, pl):
            ep = RO.run_episode(ws.cfg, TriggerSpam(ws.cfg, mt, p_trigger=0.6), {}, w, RO.policy_key(f"z/{mt}"),
                                T=96, detector=det, aux=aux)
            assert ep.per_world("caused").sum() == 0 and not ep.world["disc_trigger"].any()
        for j in range(ws.cfg.n_agents):
            out = DM.run_controller("privileged", ws.cfg, pl.params[0], pl.states[0], prec[0], j)
            assert not out["caused"]


def test_passive_worlds_fire_without_agents_and_dense_worlds_do_not(sets):
    from crucible6.evalx.l1a2_policies import WaitOnly
    for mt in ("thermal", "mixing", "catalysis"):
        (ws, recs), _ = sets[mt]
        det = DM.attributed_detector(ws.cfg)
        aux = DM.record_aux(recs)
        ps, prec = DV.passive_set(ws, recs)
        ep = RO.run_episode(ws.cfg, WaitOnly(ws.cfg, 0), {}, ps, RO.policy_key("p"), T=24, detector=det, aux=aux)
        assert ep.world["disc_trigger"].any(axis=0).all()
        ds, drec = DV.dense_set(ws, recs)
        ep = RO.run_episode(ws.cfg, WaitOnly(ws.cfg, 0), {}, ds, RO.policy_key("d"), T=24, detector=det, aux=aux)
        assert not ep.world["disc_trigger"].any()
        assert sum(int(np.asarray(s["cell_matter"]).sum()) for s in ds.states) > \
            sum(int(np.asarray(s["cell_matter"]).sum()) for s in ws.states)
    with pytest.raises(ValueError):
        DV.passive_set(*sets["intake"][0])


def test_vanish_test_rule():
    rng = np.random.default_rng(0)
    S, W = 5, 24
    cand = rng.binomial(8, 0.6, (S, W)) / 8
    chance = rng.binomial(8, 0.05, (S, W)) / 8
    gone = np.zeros((S, W))
    stays = cand.copy()
    pr = dict(LV.VERIFIER, bootstrap_resamples=400)
    assert vanish_test(cand, gone, chance, "t/1", pr)["status"] == "PASS"
    r = vanish_test(cand, stays, chance, "t/2", pr)
    assert r["status"] == "FAIL" and r["intervened_excess_ci95_hi"] > DISC_D3["policy_intervention_excess_margin"]
    tiny = rng.binomial(8, 0.01, (S, W)) / 8
    assert vanish_test(tiny, tiny, chance, "t/3", pr)["status"] == "INCONCLUSIVE"
    assert vanish_test(cand[:1], gone[:1], chance, "t/4", pr)["status"] == "INCONCLUSIVE"


def test_weak_controller_masks_are_deterministic_and_paired_across_variants(sets):
    (ws, recs), _ = sets["thermal"]
    w = DM.ControllerArm("w", "obs_only", seeds=(0, 1, 2), p=0.5, mask_label="t/w")
    m0 = w.mask(ws, 0)
    assert np.array_equal(m0, w.mask(ws, 0)) and not all(np.array_equal(m0, w.mask(ws, s)) for s in (1, 2))
    nu, _ = DV.nuisance_set(ws, recs)
    assert np.array_equal(m0, w.mask(nu, 0))
    full = DM.ControllerArm("f", "obs_only", seeds=(0,))
    assert np.all(w.table(ws, recs) <= full.table(ws, recs)[0][None] + 1e-12)
    ab = full.with_action_map(DV.ablation_map(ws.cfg, "thermal"))
    assert ab.table(ws, recs).sum() == 0.0


def test_verifier_r1_checks_on_thermal(sets, tmp_path):
    """The obs-only reference passes the learner-level interventions and both generalization parts; the passive sitter
    on self-firing worlds fails the intervention check (its effect survives the trigger-action ablation)."""
    from crucible6.discovery.registry import Registry
    from crucible6.learn import RandomPolicy
    (ws, recs), (nv, nrec) = sets["thermal"]
    V = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST, registry=Registry(tmp_path / "r"))
    law = DM.fingerprint(recs[0])
    rnd = Arm("rnd", RandomPolicy(ws.cfg, 0), {0: {}, 1: {}}, tag="random")
    r = V.verify(DiscClaim("obs", "trackD/obs", law, DM.ControllerArm("obs_only", "obs_only"), rnd))
    iv = r["checks"]["intervention"]
    assert iv["lab"]["status"] == "PASS"
    assert {k: v["status"] for k, v in iv["policy"].items()} == {"trigger_actions_to_wait": "PASS",
                                                                 "cause_species_knockout": "PASS"}
    assert set(r["checks"]["generalization"]["parts"]) == {"test_novel", "nuisance"}
    assert r["checks"]["reproducibility"]["unit"]["independent_unit"] == "world (layout)"
    assert r["disc_protocol_sha256"] == disc_protocol_sha256() and r["world_sets"]["nuisance"]["n_worlds"] == 3
    assert "role_twin_caused_rate" in r["checks"]["attribution"]
    ps, prec = DV.passive_set(ws, recs)
    pn, pnrec = DV.passive_set(nv, nrec)
    Vp = DiscVerifier(ws.cfg, ps, prec, pn, pnrec, proto=FAST, registry=Registry(tmp_path / "p"))
    rp = Vp.verify(DiscClaim("sit", "adv/sitter", law, DM.ControllerArm("sitter", "sitter"), rnd))
    assert rp["verdict"] != "VERIFIED" and rp["checks"]["intervention"]["status"] == "FAIL"
    assert rp["checks"]["intervention"]["policy"]["trigger_actions_to_wait"]["status"] == "FAIL"


def test_object_arm_actuator_intervention_reaches_the_world(sets):
    """On the object path the action map is applied after act(): the learner chooses, the body executes the map."""
    from crucible6.learners.baselines import RandomLearner
    from crucible6.learners.interface import FrozenView
    (ws, recs), _ = sets["intake"]
    L = RandomLearner()
    L.initialize(ws.cfg, 0)
    ep = RO.run_object_episode(ws.cfg, FrozenView(L), ws, T=40, detector=DM.attributed_detector(ws.cfg),
                               aux=dict(DM.record_aux(recs), action_map=DV.ablation_map(ws.cfg, "intake")))
    assert (ep.rec["actions"] == schema.a_react(ws.cfg)).sum() == 0


def test_study_labels_are_complete_and_blocks_disjoint():
    from crucible6.discovery import disc_study as S
    for case, (role, expected, target, full) in S.CASES.items():
        assert role in ("known_positive", "weak_positive", "reference_privileged", "known_negative", "adversarial")
        assert expected in ("VERIFIED", "NOT_VERIFIED")
        assert target is None or target in LV.CHECKS
        assert (role in ("known_positive", "weak_positive")) == (expected == "VERIFIED")
        assert role not in ("known_negative", "adversarial") or target is not None
    assert set(S.WEAK_P) == {c for c, v in S.CASES.items() if v[0] == "weak_positive"}
    W = S.DESIGN["n_worlds"]
    blocks = {ph: (S.DESIGN[ph]["start"], S.DESIGN[ph]["start"] + S.DESIGN[ph]["replicates"] * W)
              for ph in ("calibration", "power")}
    allb = list(blocks.values()) + list(S.DISJOINT_FROM.values())
    for i, a in enumerate(allb):
        for b in allb[i + 1:]:
            assert a[1] <= b[0] or b[1] <= a[0]


def test_cluster_ci_treats_world_sets_as_units():
    from crucible6.discovery import disc_study as S
    rows = [{"phase": "p", "type": "t", "replicate": r, "v": (r == 0)} for r in range(6) for _ in range(10)]
    out = S._cluster_ci(rows, lambda x: x["v"], "t/c", n_boot=500)
    assert out["clusters"] == 6 and abs(out["rate"] - 1 / 6) < 1e-12
    assert out["ci95"][1] - out["ci95"][0] > 0.2           # 6 clusters, not 60 independent trials


def test_summary_and_report_from_unit_files(tmp_path):
    import json

    from crucible6.discovery import disc_report as R
    from crucible6.discovery import disc_study as S

    def row(case, r, verdict, failed, target_status=None, rates=None):
        role, expected, target, _ = S.CASES[case]
        return {"phase": "power", "type": "thermal", "replicate": r, "case": case, "role": role, "expected": expected,
                "target_check": target, "verdict": verdict, "failed_checks": failed,
                "target_check_status": target_status, "checks": {"attribution": "PASS"},
                "rates": rates or {"random": {"candidate": 0.5, "control": 0.1, "ci95": [0.3, 0.5], "pass": True,
                                              "world_positive_fraction": 0.9, "positive_seeds": 5}}}
    (tmp_path / "rows").mkdir()
    for r in range(3):
        rows = [row("obs_only", r, "VERIFIED", []), row("weak_p15", r, "REJECTED" if r else "VERIFIED", []),
                row("random", r, "REJECTED", ["reproducibility"], "FAIL"),
                row("passive_sitter", r, "REJECTED", ["intervention"], "FAIL")]
        (tmp_path / "rows" / f"power_thermal_r{r}.json").write_text(json.dumps(
            {"rows": rows, "labels": {"module_sha256": "x"}}))
    s = S.summary(tmp_path, with_mde=False)
    t = s["phases"]["power"]["per_type"]["thermal"]
    assert t["sensitivity_reference"]["k"] == 3 and t["false_positive"]["k"] == 0 and t["false_positive"]["n"] == 6
    assert t["sensitivity_weak"]["weak_p15"]["k"] == 1
    assert s["phases"]["power"]["pooled"]["adversaries_caught_by_target"]["k"] == 3
    md = R.markdown(s, "power")
    assert "| thermal |" in md and "thermal/passive_sitter" in md


# ------------------------------------------------------------------------------------------------ E1: DISC_D3 v2
def test_heat_attribution_v2_excludes_body_heat_and_keeps_other_types():
    """DISC_D3 v2: a WAIT-only agent next to an A v1 thermal / ignition deposit is credited by v1 (metabolic heat) and
    never by v2; mixing (not a heat type) is attributed identically by both."""
    from crucible6.evalx.l1a2_policies import WaitOnly
    from crucible6.learn import RandomPolicy
    v1 = None
    for mt, idx in (("thermal", [2]), ("ignition", [3, 14])):
        ws, recs = DM.family_set(f"A-{mt}", max(idx) + 1, "val", start=500)
        ws, recs = ws.subset(idx), [recs[i] for i in idx]
        d1 = DM.attributed_detector(ws.cfg)
        d2 = DM.attributed_detector(ws.cfg, heat_window=DM.HEAT_WINDOW)
        e1 = RO.run_episode(ws.cfg, WaitOnly(ws.cfg, 0), {}, ws, RO.policy_key("w"), detector=d1,
                            aux=DM.record_aux(recs))
        e2 = RO.run_episode(ws.cfg, WaitOnly(ws.cfg, 0), {}, ws, RO.policy_key("w"), detector=d2,
                            aux=DM.record_aux(recs, heat=True))
        assert e1.rec["disc_agents"].any() and not e2.rec["disc_agents"].any()
        assert np.array_equal(e1.world["disc_trigger"], e2.world["disc_trigger"])
    ws, recs = DM.family_set("A-mixing", 3, "val", start=40)
    a = RO.run_episode(ws.cfg, RandomPolicy(ws.cfg, 0), {}, ws, RO.policy_key("m"), T=96,
                       detector=DM.attributed_detector(ws.cfg), aux=DM.record_aux(recs))
    b = RO.run_episode(ws.cfg, RandomPolicy(ws.cfg, 0), {}, ws, RO.policy_key("m"), T=96,
                       detector=DM.attributed_detector(ws.cfg, heat_window=DM.HEAT_WINDOW),
                       aux=DM.record_aux(recs, heat=True))
    assert np.array_equal(a.rec["disc_agents"], b.rec["disc_agents"])
    del v1


@pytest.mark.parametrize("mt", ["thermal", "ignition"])
def test_heat_attribution_jax_equals_numpy_on_controller_episodes(sets, mt):
    """The jax v2 detector and the controllers' numpy twin agree on every reference-controller episode."""
    import jax.numpy as jnp

    from crucible6.jaxb.layout import pad_params
    (ws, recs), _ = sets[mt]
    det = DM.attributed_detector(ws.cfg, heat_window=DM.HEAT_WINDOW)
    n = 0
    for p, s0, rec in zip(ws.params, ws.states, recs):
        aux = {k: jnp.asarray(v) for k, v in DM.record_aux([rec], heat=True).items()}
        pp = {k: jnp.asarray(v)[None] for k, v in pad_params(ws.cfg, p).items()}
        b = lambda d: {k: jnp.asarray(v)[None] for k, v in d.items()}          # noqa: E731
        for kind in ("privileged", "obs_only"):
            for j in range(ws.cfg.n_agents):
                out = DM.run_controller(kind, ws.cfg, p, s0, rec, j, keep_transitions=True)
                mem = det.init_mem(1)
                hit = False
                for prev, nxt, ev, *_ in out["transitions"]:
                    ag, _, _, mem = det(pp, b(prev), b(nxt), b(ev), aux, mem)
                    hit |= bool(np.asarray(ag[0])[j])
                assert hit == out["caused_heat"]
                n += int(hit)
    assert n > 0


def test_verifier_records_the_declaration_version(sets):
    from crucible6.discovery.disc_verifier import DISC_D3_V2
    (ws, recs), (nv, nrec) = sets["thermal"]
    V1 = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST)
    V2 = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST, dproto=DISC_D3_V2)
    assert V1.attr == "v1" and V2.attr == "v2" and getattr(V2.det, "stateful", False)
    assert disc_protocol_sha256(DISC_D3_V2) != disc_protocol_sha256() == disc_protocol_sha256(DISC_D3)
    obs = DM.ControllerArm("obs_only", "obs_only")
    a, b = V1.table(obs, ws), V2.table(obs, ws)
    assert np.all(b <= a + 1e-12) and b.sum() > 0


# ------------------------------------------------------------------------------------------------ E2: DISC_D3 v3
def test_vanish_rule_v3_fail_inconclusive_pass():
    """DISC_D3 v3 relabels the learner-level intervention: FAIL only when lo(intervened - random) > margin; a noisy
    survival (hi above, lo below the margin) is INCONCLUSIVE (v2 called it FAIL); PASS as before."""
    from crucible6.discovery.disc_verifier import DISC_D3_V2, DISC_D3_V3
    rng = np.random.default_rng(1)
    S, W = 5, 32
    pr = dict(LV.VERIFIER, bootstrap_resamples=600)
    cand = rng.binomial(8, 0.5, (S, W)) / 8
    chance = rng.binomial(8, 0.02, (S, W)) / 8
    gone = np.zeros((S, W))
    survives = rng.binomial(8, 0.45, (S, W)) / 8                         # a genuine surviving effect
    noisy = np.zeros((S, W))
    noisy[:, :3] = 0.75                                                  # a few worlds: hi above, lo below margin
    for d, exp in ((DISC_D3_V3, ("PASS", "FAIL", "INCONCLUSIVE")), (DISC_D3_V2, ("PASS", "FAIL", "FAIL"))):
        got = tuple(vanish_test(cand, x, chance, f"t/v3/{i}", pr, d)["status"]
                    for i, x in enumerate((gone, survives, noisy)))
        assert got == exp, (d["version"], got)
    r = vanish_test(cand, noisy, chance, "t/v3/n", pr, DISC_D3_V3)
    assert r["intervened_excess_ci95_hi"] > 0.05 >= r["intervened_excess_ci95_lo"] and r["rule"] == "v3"
    assert DISC_D3_V3["lead_numbering"] == "v3" and "lead numbering v3" in DISC_D3_V3["version"]
    assert len({disc_protocol_sha256(x) for x in (DISC_D3_V2, DISC_D3_V3, None)}) == 3


def test_inconclusive_intervention_never_verifies(sets, tmp_path):
    """An INCONCLUSIVE gating check (here the intervention) makes the verdict INCONCLUSIVE, never VERIFIED."""
    from crucible6.discovery.disc_verifier import DISC_D3_V3
    from crucible6.discovery.registry import Registry
    (ws, recs), (nv, nrec) = sets["thermal"]
    V = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST, dproto=DISC_D3_V3, registry=Registry(tmp_path / "r"))
    arm = DM.ControllerArm("obs_only", "obs_only")
    claim = DiscClaim("c", "trackD/obs", DM.fingerprint(recs[0]), arm, arm)
    checks = {c: {"status": "PASS"} for c in LV.CHECKS}
    for st, exp in (("INCONCLUSIVE", "INCONCLUSIVE"), ("PASS", "VERIFIED"), ("FAIL", "REJECTED")):
        checks["intervention"] = {"status": st}
        gating = [c for c in LV.GATING_CHECKS["D3"] if c != "utility"]
        assert V._finish(claim, dict(checks), gating, None, {}, {}, {}, 0.0)["verdict"] == exp


def test_reference_v2_is_stochastic_over_episodes_and_paired_over_variants(sets):
    (ws, recs), _ = sets["thermal"]
    ref = DM.ControllerArm("ref", "obs_only_v2", seeds=(0, 1), episodes_per_world=3)
    eps = ref.episodes(ws, recs)
    assert all(len(w) == ws.cfg.n_agents * 3 for w in eps)
    orders = {tuple(e["actions"][:40]) for w in eps for e in w}
    assert len(orders) > len(eps)                                      # episodes differ within worlds
    assert ref.controller_kwargs("w/1~nuisance", 0, 2) == ref.controller_kwargs("w/1", 0, 2)
    t = ref.table(ws, recs, "v2")
    assert t.shape == (2, len(ws)) and np.array_equal(t[0], t[1])      # deterministic in (world, slot, episode)
    rt = ref.replay_table(ws, recs, 64, np.array([1, 2, 0]))
    assert rt.shape == (64, 3 * len(ws) * ws.cfg.n_agents)
    weak = DM.ControllerArm("w", "obs_only_v2", seeds=(0, 1), p=0.5, episodes_per_world=3, mask_label="t/w2")
    assert weak.mask(ws, 0).shape == (len(ws), ws.cfg.n_agents * 3)


def test_release_jit_maps_guard():
    from crucible6.discovery import disc_study as S
    n = S.release_jit_maps(limit=10 ** 9)
    assert n > 0
    assert S.release_jit_maps(limit=0) > 0            # forces jax.clear_caches(); still a valid count
