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
    keep = ("A4_k1", "A1_k1", "L-A4_random", "G-A4_random", "V-A", "C4_k1")
    small = [dc.replace(c, n=6) for c in AE.cells_for("mixing") if c.name in keep]
    monkeypatch.setattr(AE, "cells_for", lambda t: small)
    monkeypatch.setattr(AE, "CHUNK", 3)
    monkeypatch.setattr(AE, "FULL_COMPONENTS", 3)
    AE._SOL.clear()
    r = AE.evaluate(tmp_path, None, types=("mixing",), dproto=_v2(), log=lambda *a: None)
    assert r["done"] == 12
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
    monkeypatch.setattr(AR, "cells_for", lambda t: small)
    monkeypatch.setattr(AR, "TYPES", ("mixing",))
    res = AR.report(tmp_path, tmp_path / "ev")
    assert res["types"]["mixing"]["cells"]["V-A"]["n"] == 6
    assert (tmp_path / "ev" / "SHA256SUMS").exists()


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
    for r in ("base", "holm", "confirm"):
        assert m["global_null_K4"][r]["k"] == 0 and m["global_null_K4"][r]["n"] == 250
        assert m["power_k2_intake"][r]["true"]["rate"] == 1.0 and m["power_k2_intake"][r]["false"]["k"] == 0
    for t in ("intake", "mixing"):
        _pool(tmp_path, t, "A4_k1", 1250, 2, 1e-4)
    m = multiplicity(tmp_path, "A4")
    assert all(m["global_null_K4"][r]["rate"] == 1.0 for r in ("base", "holm", "confirm"))


# ------------------------------------------------------------------------------------------------ v3 equivalence
def _has_v3():
    from crucible6.discovery import disc_verifier as DVR
    return hasattr(DVR, "DISC_D3_V3")


@pytest.mark.skipif(not _has_v3(), reason="DISC_D3_V3 not merged yet (round 2 waits for it)")
@pytest.mark.parametrize("mtype,kind,p", [("ignition", "controller", 1.0), ("mixing", "controller", 0.5),
                                          ("intake", "fused", None)])
def test_assembly_equals_disc_verifier_v3(tmp_path, mtype, kind, p):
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
    seeds = [0, 1]
    if kind == "controller":
        cand = DM.ControllerArm("weak", "obs_only", seeds=seeds, p=p, mask_label="statval/test/a2weak")
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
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
    mine = RU.assemble(t, stream, mtype, controller=kind == "controller", dproto=DISC_D3_V3, lab=V.lab()["status"],
                       oe_status=ch["attribution"]["observation_equivalence"]["status"],
                       utility_status=ch["utility"]["status"], novelty_status=ch["novelty"]["status"])
    mc = mine["checks"]
    assert mine["verdict"] == res["verdict"]
    for c in ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"):
        assert mc[c]["status"] == ch[c]["status"], c
    for c, x in mc["reproducibility"].get("tests", {}).items():
        y = ch["reproducibility"]["tests"][c]
        assert (x["p_one_sided"], x["ci95"], x["pass"], x["per_seed"]) == (y["p_one_sided"], y["ci95"], y["pass"],
                                                                           y["per_seed"])
    for k in ("trigger_actions_to_wait", "cause_species_knockout"):
        a, b = mc["intervention"]["policy"][k], ch["intervention"]["policy"][k]
        for f in ("status", "intervened_excess_ci95_hi", "drop_ci95_lo"):
            assert a.get(f) == b.get(f), (k, f)
    for part in ("test_novel", "nuisance"):
        assert mc["generalization"]["parts"][part]["status"] == ch["generalization"]["parts"][part]["status"]
    if p == 1.0:
        assert res["verdict"] == "VERIFIED"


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
