"""WS-STAT round 2 (docs/STAT_C6SCI3_A2.md): the Family A v2 bank under the DISC_D3 v2 heat attribution."""
import json

import numpy as np
import pytest

from crucible6.statval import a2_bank as AB

PLUMB = 41000                    # plumbing block, outside the bank block 60000-63999


def test_block_is_enforced(tmp_path):
    with pytest.raises(ValueError):
        AB.A2BankBuilder(tmp_path, "intake", start=50000)
    AB.A2BankBuilder(tmp_path, "intake")                 # the declared block is accepted (nothing is built)


def test_v2_declaration_is_present():
    d, sha = AB.disc_d3_v2()
    assert d["heat_attribution"]["look_back_ticks"] == 16 and len(sha) == 64


def _small(tmp_path, mtype, candidates=True):
    over = {"n_worlds": 3, "start": PLUMB, "random_seeds_fresh": [1000, 1001], "random_seeds_other": [1000],
            "passive_random_seeds": [1000], "lab_chunk": 2}
    return AB.A2BankBuilder(tmp_path, mtype, candidates=candidates, cfg_override=over, log=lambda *a: None)


def test_a2_bank_mixing_with_passive_parts(tmp_path):
    from crucible6.statval.models import Bank
    B = _small(tmp_path, "mixing")
    assert B.run() and all(B.checks.values())
    assert B.V.attr == "v2" and getattr(B.V.det, "stateful", False)
    p = B.finalize()
    z = np.load(p)
    for k in ("R", "RA", "RK", "RV", "RU", "WT", "O", "OA", "P", "RP", "OP", "OPA", "SP", "SPA", "LAB"):
        assert k in z.files, k
    assert z["R"].shape == (3, 8, 2) and z["RP"].shape == (3, 4, 2) and z["SP"].shape == (3, 2)
    man = json.loads((tmp_path / "a2bank" / "bank_mixing.manifest.json").read_text())
    assert man["candidate_sources"] == "built" and man["sets"]["attribution"] == "v2"
    assert man["sets"]["family"] == "A2-mixing"
    Bank(p)                                               # round-1 loader reads it (candidate sources present)
    # R10: reference-v2 sources added beside the reference-v1 arrays (which stay unchanged)
    assert (tmp_path / "a2bank" / "mixing" / "worldsets.pkl").exists()       # persisted: no regeneration
    B2 = _small(tmp_path, "mixing")
    assert B2.run_ref2() and "ov2_abl" in B2.ref2_parts()
    z2 = np.load(B2.finalize_ref2())
    assert z2["O2"].shape == (3, 2, 4) and z2["P2"].shape == (4, 3, 4, 2) and np.array_equal(z2["O"], z["O"])
    assert not z2["OK2"].any() and np.array_equal(z2["P2"][0, :, 0], z2["WT"])
    from crucible6.statval.a2_eval import A2Bank
    assert A2Bank(p).ref == "v2"
    man = json.loads((tmp_path / "a2bank" / "bank_mixing.manifest.json").read_text())
    assert man["ref2"]["kind"] == "obs_only_v2" and man["ref2"]["zero_check"]["ko_max"] == 0.0


def test_a2_bank_holds_candidate_sources(tmp_path):
    B = _small(tmp_path, "ignition", candidates=False)
    assert "obs_fresh" not in B.parts() and "replay_obs" not in B.parts() and not B.passive_parts()
    assert B.run()
    B.finalize()
    man = json.loads((tmp_path / "a2bank" / "bank_ignition.manifest.json").read_text())
    assert man["candidate_sources"].startswith("PENDING") and "O" not in man["shapes"]
    # a heat type under v2: WAIT-only is never credited (body heat never counts)
    z = np.load(tmp_path / "a2bank" / "bank_ignition.npz")
    assert int(z["WT"].sum()) == 0


# ------------------------------------------------------------------------------------------------ evaluation path
def _fake_a2(tmp_path, mtype="mixing", N=40, candidates=True):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_statval import _fake_bank
    p = tmp_path / "a2bank" / f"bank_{mtype}.npz"
    _fake_bank(p, mtype, N=N)
    z = dict(np.load(p))
    rng = np.random.default_rng(3)
    z["RP"] = (rng.random((N, 32, 2)) < 0.05).astype(np.uint8)
    z["OP"] = (rng.random((N, 2)) < 0.9).astype(np.uint8)
    z["OPA"] = (rng.random((N, 2)) < 0.02).astype(np.uint8)
    z["SP"] = (rng.random((N, 2)) < 0.6).astype(np.uint8)
    z["SPA"] = (rng.random((N, 2)) < 0.6).astype(np.uint8)
    if not candidates:
        for k in ("O", "OA", "OK", "OU", "OV", "P", "src", "SI", "SIA", "SIK", "SIU", "SIV", "PS"):
            z.pop(k, None)
    with open(p, "wb") as f:
        np.savez_compressed(f, **z)
    return p


def _v2():
    return AB.disc_d3_v2()[0]


def test_v3_guard():
    from crucible6.discovery import disc_verifier as DVR
    from crucible6.statval import a2_eval as AE
    if not hasattr(DVR, "DISC_D3_V3"):
        with pytest.raises(RuntimeError):
            AE.disc_d3_v3("abc")


def test_a2_bank_loader_without_candidate_sources(tmp_path):
    from crucible6.statval import a2_eval as AE
    b = AE.A2Bank(_fake_a2(tmp_path, "thermal", candidates=False))
    assert b.N == 40 and not hasattr(b, "O") and hasattr(b, "R")


def test_a2_evaluation_small(tmp_path, monkeypatch):
    import dataclasses as dc
    from crucible6.statval import a2_eval as AE
    _fake_a2(tmp_path, "mixing")
    keep = ("A4_k1", "A1_k1", "L-A4_random", "G-A4_random", "V-A", "C4_k1", "FH-C_k4_E1")
    small = [dc.replace(c, n=6) for c in AE.cells_for("mixing") if c.name in keep]
    monkeypatch.setattr(AE, "cells_for", lambda t, tiers=(1,): small)
    monkeypatch.setattr(AE, "CHUNK", 3)
    monkeypatch.setattr(AE, "FULL_COMPONENTS", 3)
    AE._SOL.clear()
    r = AE.evaluate(tmp_path, None, types=("mixing",), dproto=_v2(), log=lambda *a: None)
    assert r["done"] == 14
    from crucible6.statval.report import load_cell
    _, a4 = load_cell(tmp_path, "mixing", "A4_k1")
    assert np.isfinite(a4["p_claim"]).all() and (a4["short_circuit"] == 0).all()      # a pool: every check
    _, a1 = load_cell(tmp_path, "mixing", "A1_k1")
    assert "gnov:random:p" in a1 and len(a1["i"]) == 6
    _, v = load_cell(tmp_path, "mixing", "V-A")
    assert set(np.unique(v["abl"])) <= {0, 1, 2} and np.isfinite(v["abl:hi_ex"]).all()
    sol = AE.m3p_solve(AE.A2Bank(tmp_path / "a2bank" / "bank_mixing.npz"))
    assert sol["feasible"] and abs(sol["objective_at_x"]) < 1e-9
    # resumable: nothing left to do
    AE._SOL.clear()
    assert AE.evaluate(tmp_path, None, types=("mixing",), dproto=_v2(), log=lambda *a: None)["done"] == 0
    from crucible6.statval import a2_report as AR
    monkeypatch.setattr(AR, "cells_for", lambda t, tiers=(1, 2): small)
    monkeypatch.setattr(AR, "TYPES", ("mixing",))
    res = AR.report(tmp_path, tmp_path / "ev")
    assert res["types"]["mixing"]["cells"]["V-A"]["n"] == 6
    assert (tmp_path / "ev" / "SHA256SUMS").exists()
    assert res["scope"]["disc_d3_sha256"] == AB.disc_d3_v2()[1] and "levels_protocol_sha256" in res["scope"]
    fh = res["types"]["mixing"]["cells"]["FH-C_k4_E1"]
    assert fh["n"] == 6 and fh["quantity"].startswith("P(LFC pass of frozen)")
    # R3: an extension runs only the named cell, on an independent stream, and the report classifies on it
    monkeypatch.setattr(AE, "EXT_N", 6)
    AE._SOL.clear()
    r = AE.evaluate(tmp_path, None, types=("mixing",), dproto=_v2(), ext=[("mixing", "A1_k1")], log=lambda *a: None)
    assert r["done"] == 2
    _, x = load_cell(tmp_path, "mixing", "A1_k1+ext")
    assert len(x["i"]) == 6 and not np.array_equal(x["cand_mean"], a1["cand_mean"])
    res = AR.report(tmp_path)
    assert "extension" in res["types"]["mixing"]["cells"]["A1_k1"]


def test_family_outcome_rules():
    from crucible6.statval.a2_eval import family_outcome
    T = ("intake", "thermal")
    # one false VERIFIED claim with a moderate p: base reports it; Holm over 4 claims at 0.05 needs p <= 0.0125
    cl = [(T[0], 0, True, 0.02, False), (T[1], 0, False, 0.5, False), (T[0], 1, False, 0.6, False),
          (T[1], 1, False, 0.7, False)]
    o = family_outcome(cl, {T[0]: False, T[1]: False})
    assert o["base_any"] and o["base_false"] and not o["holm_any"] and not o["confirm_any"]
    o = family_outcome(cl, {T[0]: True, T[1]: False})
    assert o["confirm_any"] and o["confirm_false"]
    # the first VERIFIED in the declared order is (checkpoint 0, intake) even if listed later
    cl2 = [(T[1], 1, True, 0.001, True), (T[0], 0, True, 0.001, False)]
    o = family_outcome(cl2, {T[0]: True, T[1]: True})
    assert o["confirm_false"] and not o["confirm_true"] and o["holm_true"] and o["holm_false"]
    # R9 per-type confirmation: each type's first VERIFIED is confirmed on its own draw (both types assessed)
    assert o["pertype_true"] and o["pertype_false"]
    o = family_outcome(cl2, {T[0]: False, T[1]: True})
    assert o["pertype_true"] and not o["pertype_false"] and not o["confirm_any"]
    # within a type only the FIRST VERIFIED checkpoint is confirmed (no second attempt)
    cl3 = [(T[0], 0, True, 0.01, False), (T[0], 1, True, 0.01, True)]
    o = family_outcome(cl3, {T[0]: True})
    assert o["pertype_false"] and not o["pertype_true"]


def test_fixed_worlds_share_worlds(tmp_path):
    from crucible6.statval import a2_eval as AE
    from crucible6.statval import models as M
    b = AE.A2Bank(_fake_a2(tmp_path, "mixing"))
    cell = AE.cell_by_name("mixing", "A4_k1")
    d0 = M.draw(b, cell, 0.2, np.random.default_rng(1))
    with AE._fixed_worlds(d0["idx"], d0["idv"]):
        d1 = M.draw(b, cell, 0.2, np.random.default_rng(2))
    assert np.array_equal(d0["idx"], d1["idx"]) and np.array_equal(d0["idv"], d1["idv"])
    assert not np.array_equal(d0["tables"]["cand"], d1["tables"]["cand"])
    assert M._draw_worlds.__name__ == "_draw_worlds"                  # restored


def _pool(out, t, name, n, verdict, p):
    d = out / "eval" / t / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "chunk_000.npz", "wb") as f:
        np.savez_compressed(f, meta=np.asarray("{}"), i=np.arange(n, dtype=float),
                            verdict=np.full(n, float(verdict)), p_claim=np.full(n, float(p)))


def test_multiplicity_plumbing(tmp_path):
    from crucible6.statval.a2_eval import multiplicity
    for t in ("intake", "mixing"):
        _pool(tmp_path, t, "A4_k1", 1250, 0, 0.9)
        _pool(tmp_path, t, "A4_k2", 1000, 2, 1e-4)
        _pool(tmp_path, t, "A4_k4", 1000, 2, 1e-4)
    m = multiplicity(tmp_path, "A4")
    assert m["types"] == ["intake", "mixing"]
    assert set(m["arms"]) >= {"pertype", "holm", "analytic_bound_draft"}
    assert m["arms"]["analytic_bound_draft"]["claims_per_arm"] == 8
    for r in ("base", "holm", "confirm", "pertype"):
        assert m["global_null_K4"][r]["k"] == 0 and m["global_null_K4"][r]["n"] == 250
        assert m["power_k2_intake"][r]["true"]["rate"] == 1.0 and m["power_k2_intake"][r]["false"]["k"] == 0
    for t in ("intake", "mixing"):
        _pool(tmp_path, t, "A4_k1", 1250, 2, 1e-4)
    m = multiplicity(tmp_path, "A4")
    assert all(m["global_null_K4"][r]["rate"] == 1.0 for r in ("base", "holm", "confirm", "pertype"))
    assert m["arms"]["pertype"]["six_arms_K_upper"] == 1.0


# ------------------------------------------------------------------------------------------------ v3 equivalence
def _has_v3():
    from crucible6.discovery import disc_verifier as DVR
    return hasattr(DVR, "DISC_D3_V3")


@pytest.mark.skipif(not _has_v3(), reason="DISC_D3_V3 not merged yet (round 2 waits for it)")
@pytest.mark.parametrize("mtype,kind,p,S", [("mixing", "controller", 1.0, 2), ("mixing", "controller", 0.5, 3),
                                            ("intake", "fused", None, 2), ("ignition", "fused_frozen_wait", None, 3),
                                            ("thermal", "controller_v2", 0.5, 2)])
def test_assembly_equals_disc_verifier_v3(tmp_path, mtype, kind, p, S):
    """The round-2 routing (rule.assemble with dproto = DISC_D3_V3) equals DiscVerifier(dproto=V3).verify on real A v2
    worlds: verdict, statuses, every p-value and CI bound."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import levels as LV
    from crucible6.discovery.disc_verifier import DISC_D3_V3, DiscClaim, DiscVerifier
    from crucible6.discovery.registry import Registry
    from crucible6.discovery.verifier import Arm
    from crucible6.learn import RandomPolicy
    from crucible6.statval import rule as RU
    fresh, frec = DM.family_set(f"A2-{mtype}", 8, "val", start=PLUMB)
    novel, nrec = DM.family_set(f"A2-{mtype}", 8, "test-novel", start=PLUMB)
    cfg = fresh.cfg
    V = DiscVerifier(cfg, fresh, frec, novel, nrec, registry=Registry(tmp_path / "reg"), dproto=DISC_D3_V3)
    seeds = list(range(S))
    if kind == "controller":
        cand = DM.ControllerArm("weak", "obs_only", seeds=seeds, p=p, mask_label="statval/test/a2weak")
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    elif kind == "controller_v2":                         # R10: reference v2, E = 4 episodes per (world, slot)
        cand = DM.ControllerArm("weak2", "obs_only_v2", seeds=seeds, p=p, mask_label="statval/test/a2weak2",
                                episodes_per_world=4)
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    elif kind == "fused_frozen_wait":                     # a frozen arm that differs from random (R7b)
        from crucible6.evalx.l1a2_policies import WaitOnly
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="cand-random")
        frozen = Arm("frozen", WaitOnly(cfg, 0), {s: {} for s in seeds}, tag="frozen-wait")
    else:
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="cand-random")
        frozen = Arm("frozen", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="frozen-random")
    res = V.verify(DiscClaim("statval-eq3", "statval-eq3-learner", DM.fingerprint(frec[0]), cand, frozen), full=True)
    rnd = Arm("random", V._rnd, {s: {} for s in seeds}, tag="random")
    wait = Arm("wait_only", V._wait, {0: {}}, tag="wait_only")
    t = {"cand": V.table(cand, V.fresh), "random": V.table(rnd, V.fresh), "frozen": V.table(frozen, V.fresh),
         "wait_only": V.table(wait, V.fresh), "replay": V.table(V.replay_arm(cand, V.fresh), V.fresh),
         "abl": V.table(cand, V.fresh, action_map=V.amap, pair_with=V.fresh),
         "ko": V.table(cand, V.ko, pair_with=V.fresh)}
    for suf, ws in (("novel", V.novel), ("nuis", V.nuis)):
        t[f"cand_{suf}"], t[f"random_{suf}"] = V.table(cand, ws), V.table(rnd, ws)
        t[f"frozen_{suf}"], t[f"wait_{suf}"] = V.table(frozen, ws), V.table(wait, ws)
    ch = res["checks"]
    stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{V.fresh.provenance['set_id']}/statval-eq3"
    mine = RU.assemble(t, stream, mtype, controller=kind.startswith("controller"), dproto=DISC_D3_V3, lab=V.lab()["status"],
                       oe_status=ch["attribution"]["observation_equivalence"]["status"],
                       utility_status=ch["utility"]["status"], novelty_status=ch["novelty"]["status"])
    mc = mine["checks"]
    assert mine["verdict"] == res["verdict"]
    for c in ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"):
        assert mc[c]["status"] == ch[c]["status"], c
    fields = ("p_one_sided", "p_holm", "ci95", "pass", "per_seed", "world_positive_fraction", "delta")

    def same_tests(a, b, tag):                            # WS-REV (REV_C6SCI3_A2): every field of every test
        assert set(a.get("tests", {})) == set(b.get("tests", {})), tag
        for c, x in a.get("tests", {}).items():
            for f in fields:
                assert x[f] == b["tests"][c][f], (tag, c, f)

    same_tests(mc["reproducibility"], ch["reproducibility"], "repro")
    for part in ("test_novel", "nuisance"):
        assert mc["generalization"]["parts"][part]["status"] == ch["generalization"]["parts"][part]["status"]
        same_tests(mc["generalization"]["parts"][part], ch["generalization"]["parts"][part], f"gen/{part}")
    vanish = set()
    for k in ("trigger_actions_to_wait", "cause_species_knockout"):
        a, b = mc["intervention"]["policy"][k], ch["intervention"]["policy"][k]
        for f in ("status", "rule", "intervened_excess_ci95_hi", "intervened_excess_ci95_lo", "drop_ci95_lo",
                  "candidate_rate", "intervened_rate", "chance_rate"):     # v3's FAIL rule reads ..._ci95_lo
            assert a.get(f) == b.get(f), (k, f)
        vanish.add(b.get("status"))
    if p == 1.0:
        assert res["verdict"] == "VERIFIED"
    if (mtype, kind) in (("intake", "fused"), ("ignition", "fused_frozen_wait")):
        assert "INCONCLUSIVE" in vanish                   # the vanish-INCONCLUSIVE path occurs and is compared


@pytest.mark.skipif(not _has_v3(), reason="DISC_D3_V3 not merged yet")
def test_v3_vanish_rule_is_the_one_validated():
    """v3: FAIL only when CI95 lo(intervened - random) > margin; a wide CI above the margin is INCONCLUSIVE."""
    from crucible6.discovery.disc_verifier import DISC_D3, DISC_D3_V3, vanish_test
    rng = np.random.default_rng(0)
    cand = rng.binomial(8, 0.6, (3, 16)) / 8
    inter = rng.binomial(8, 0.06, (3, 16)) / 8
    inter[:, :2] = 1.0                                  # two worlds where the effect survives: wide CI over the margin
    chance = rng.binomial(8, 0.02, (3, 16)) / 8
    v1 = vanish_test(cand, inter, chance, "statval/test/v3", dproto=DISC_D3)
    v3 = vanish_test(cand, inter, chance, "statval/test/v3", dproto=DISC_D3_V3)
    assert v1["intervened_excess_ci95_hi"] == v3["intervened_excess_ci95_hi"]
    if v3["intervened_excess_ci95_hi"] > 0.05:
        assert v1["status"] == "FAIL"
        lo = v3.get("intervened_excess_ci95_lo")
        assert v3["status"] == ("FAIL" if lo is not None and lo > 0.05 else "INCONCLUSIVE")


def test_frozen_model_truths_and_binding(tmp_path):
    """R1: the learner-like frozen arm's exact truth matches simulation (fresh and test-novel), and an FH cell places
    the boundary on the frozen control, which then binds."""
    import math
    from crucible6.discovery import levels as LV
    from crucible6.statval import a2_eval as AE
    from crucible6.statval import models as M
    b = AE.A2Bank(_fake_a2(tmp_path, "mixing"))
    for cell in (AE.cell_by_name("mixing", "FH-A_k4_E4"), AE.cell_by_name("mixing", "FH-C_kinf_E1"),
                 AE.cell_by_name("mixing", "A4_k1")):
        rng = np.random.default_rng(5)
        acc, accv = [], []
        for _ in range(2500):
            d = AE.draw_a2(b, cell, 0.2, rng)
            acc.append(d["tables"]["frozen"].mean())
            accv.append(d["tables"]["frozen_novel"].mean())
            assert d["tables"]["frozen"].shape == (cell.S, cell.W)
            assert d["tables"]["frozen"] is not d["tables"]["random"]
        for v, tr in ((acc, AE.frozen_truth(b, cell)), (accv, AE.frozen_truth(b, cell, novel=True))):
            v = np.asarray(v)
            assert abs(v.mean() - tr) < 4 * v.std() / math.sqrt(len(v)) + 1e-9, (cell.name, v.mean(), tr)
    fh = AE.cell_by_name("mixing", "FH-A_k4_E4")
    s = AE.solve_a2(b, fh)
    assert s["feasible"] and abs(s["deltas"]["frozen"] - LV.margin("D3")) < 1e-9
    assert min(s["deltas"], key=s["deltas"].get) == "frozen"
    assert M.Cell is not AE.A2Cell and fh.spec()["kappa_f"] == 4.0


def test_v1_v2_attribution_equal_on_non_heat_types(tmp_path):
    """Reviewer addendum item 3: DISC_D3 v2 changes nothing for intake, mixing and catalysis (random and controller
    tables equal under v1 and v2 attribution), so round-1 non-heat results carry over to v2 on A v1."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery.disc_verifier import DISC_D3, DiscVerifier
    from crucible6.discovery.verifier import Arm
    from crucible6.learn import RandomPolicy
    for fam in ("A-intake", "A-mixing", "A2-catalysis"):
        fresh, frec = DM.family_set(fam, 3, "val", start=PLUMB)
        novel, nrec = DM.family_set(fam, 3, "test-novel", start=PLUMB)
        tabs = []
        for dp in (DISC_D3, AB.disc_d3_v2()[0]):
            V = DiscVerifier(fresh.cfg, fresh, frec, novel, nrec, dproto=dp)
            rnd = Arm("random", RandomPolicy(fresh.cfg, 0), {0: {}, 1: {}}, tag="random")
            c = DM.ControllerArm("obs", "obs_only", seeds=[0])
            tabs.append((V.table(rnd, V.fresh), V.table(c, V.fresh), V.table(rnd, V.fresh, action_map=V.amap,
                                                                             pair_with=V.fresh)))
            DM.clear_controller_cache()
        for a, b in zip(*tabs):
            assert np.array_equal(a, b), fam


def test_maps_guard_clears_above_the_limit():
    logs = []
    n = AB.maps_guard(logs.append, limit=10 ** 9)
    assert n > 0 and not logs
    AB.maps_guard(logs.append, limit=0)
    assert logs and "clear_caches" in logs[0]


def _fake_ref2(tmp_path, mtype="ignition", N=40, E=4, drop_v1=True):
    p = _fake_a2(tmp_path, mtype, N=N, candidates=not drop_v1)
    z = dict(np.load(p))
    rng = np.random.default_rng(11)
    pw = rng.beta(2, 3, N)[:, None, None]                    # per-world competence
    z["O2"] = (rng.random((N, 2, E)) < pw).astype(np.uint8)
    z["OA2"] = np.zeros((N, 2, E), np.uint8)
    z["OK2"] = np.zeros((N, 2, E), np.uint8)
    z["OU2"] = (rng.random((N, 2, E)) < pw * 0.9).astype(np.uint8)
    z["OV2"] = (rng.random((N, 2, E)) < 0.4).astype(np.uint8)
    P = (rng.random((4, N, E, 2)) < np.asarray([0, 0.1, 0.1, 0.2])[:, None, None, None]).astype(np.uint8)
    P[0] = np.repeat(z["WT"][:, None, :], E, 1)
    z["P2"], z["src2"] = P, np.roll(np.arange(N), 1)
    with open(p, "wb") as f:
        np.savez_compressed(f, **z)
    return p


@pytest.mark.parametrize("name", ["A1_k1", "A2_k1", "A4_k1", "A5_k1", "FH-A_k4_E1", "G-A4_random"])
def test_ref2_truths_match_simulation(tmp_path, name):
    """R10: with reference-v2 sources (E_ref 4, no reference-v1 arrays) the exact truths that place the boundary
    equal the simulated means of the R10 draws, candidate, replay, ablation and the frozen arm included."""
    import math
    from crucible6.statval import a2_eval as AE
    b = AE.A2Bank(_fake_ref2(tmp_path))
    assert b.ref == "v2" and not hasattr(b, "O")
    cell = AE.cell_by_name("ignition", name)
    x = 0.3
    tr = AE.truths_a2(b, cell, x)
    rng = np.random.default_rng(2)
    acc = {}
    for _ in range(2500):
        t = AE.draw_a2(b, cell, x, rng)["tables"]
        novel = cell.target.startswith("novel:")
        for k, src in (("cand", "cand_novel" if novel else "cand"), ("random", "random_novel" if novel else "random"),
                       ("frozen", "frozen_novel" if novel else "frozen")) + (() if novel else
                                                                          (("contingency_shuffled_replay", "replay"),
                                                                           ("abl", "abl"))):
            acc.setdefault(k, []).append(t[src].mean())
    for k, v in acc.items():
        v = np.asarray(v)
        assert abs(v.mean() - tr[k]) < 4 * v.std() / math.sqrt(len(v)) + 1e-9, (name, k, v.mean(), tr[k])


def test_dependence_uses_the_same_reference_at_every_checkpoint(tmp_path, monkeypatch):
    """Regression: the shared-worlds sensitivity must redraw later checkpoints with the same (reference-v2) sources as
    checkpoint 0, keeping worlds and every control (frozen included) fixed within a family."""
    from crucible6.statval import a2_eval as AE
    p = _fake_ref2(tmp_path, "ignition", drop_v1=False)              # both reference v1 and v2 arrays present
    z = dict(np.load(p))
    z["O"] = np.zeros_like(z["O"])                                    # v1 sources all zero: any use shows
    with open(p, "wb") as f:
        np.savez_compressed(f, **z)
    b = AE.A2Bank(p)
    assert b.ref == "v2"
    cell = AE.cell_by_name("ignition", "A4_k1")
    seen = []
    orig = AE.evaluate_one

    def spy(bank, c, x, rng, stream, proto, dproto, full, q=None, qv=None, draw=None, p_obs=0.5):
        seen.append(draw)
        return orig(bank, c, x, rng, stream, proto, dproto, full, q, qv, draw, p_obs)
    monkeypatch.setattr(AE, "evaluate_one", spy)

    def no_v1(*a, **k):
        raise AssertionError("models.draw (reference-v1 sources) used on a reference-v2 bank")
    monkeypatch.setattr(AE.M, "draw", no_v1)
    AE._SOL.clear()
    AE.dependence(tmp_path, None, families=2, K=3, dproto=_v2(), types=("ignition",), log=lambda *a: None)
    assert len(seen) == 6
    for f in range(2):
        fam = seen[3 * f: 3 * f + 3]
        for d in fam[1:]:
            assert np.array_equal(d["idx"], fam[0]["idx"])
            for k in ("random", "frozen", "wait_only", "frozen_novel", "random_nuis"):
                assert d["tables"][k] is fam[0]["tables"][k]
