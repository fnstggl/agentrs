"""WS-STAT harness (docs/STAT_C6SCI3.md): the rule assembled from tables equals DiscVerifier.verify on real world
sets; bank extraction equals the verifier's tables; exact truths match simulation; boundary placement; the LFC
reading of compare(); resumable evaluation."""
import dataclasses
import json
import math

import numpy as np
import pytest

from crucible6.discovery import disc_metric as DM
from crucible6.discovery import levels as LV
from crucible6.statval import bank as BK
from crucible6.statval import evaluate as EV
from crucible6.statval import models as M
from crucible6.statval import rule as RU

PLUMB = 41000                    # plumbing block (excluded from the bank, docs/STAT_C6SCI3.md preamble)


def test_declarations_are_the_validated_rule():
    d = BK.check_declarations()
    assert d["disc_protocol_sha256"].startswith("4d9d1e05") and d["disc_protocol_sha256"].endswith("21a92c8")
    assert LV.VERIFIER["bootstrap_stream_prefix"] == EV.PREFIX
    assert LV.VERIFIER["disc_episodes_per_world"] == M.EPISODES


# ------------------------------------------------------------------------------------------------ equivalence
def _verify_and_tables(tmp_path, mtype, cand_kind, p=0.5):
    from crucible6.discovery.disc_verifier import DiscClaim, DiscVerifier
    from crucible6.discovery.registry import Registry
    from crucible6.discovery.verifier import Arm
    from crucible6.evalx.l1a2_policies import WaitOnly
    from crucible6.learn import RandomPolicy
    fresh, frec = DM.family_set(f"A-{mtype}", 8, "val", start=PLUMB)
    novel, nrec = DM.family_set(f"A-{mtype}", 8, "test-novel", start=PLUMB)
    cfg = fresh.cfg
    V = DiscVerifier(cfg, fresh, frec, novel, nrec, registry=Registry(tmp_path / "reg"))
    seeds = [0, 1]
    if cand_kind == "controller":
        cand = DM.ControllerArm("weak", "obs_only", seeds=seeds, p=p, mask_label="statval/test/weak")
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    else:
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="cand-random")
        frozen = Arm("frozen", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="frozen-random")
    claim = DiscClaim("statval-eq", "statval-eq-learner", DM.fingerprint(frec[0]), cand, frozen)
    res = V.verify(claim, full=True)
    rnd = Arm("random", V._rnd, {s: {} for s in seeds}, tag="random")
    wait = Arm("wait_only", V._wait, {0: {}}, tag="wait_only")
    t = {"cand": V.table(cand, V.fresh), "random": V.table(rnd, V.fresh), "frozen": V.table(frozen, V.fresh),
         "wait_only": V.table(wait, V.fresh), "replay": V.table(V.replay_arm(cand, V.fresh), V.fresh),
         "abl": V.table(cand, V.fresh, action_map=V.amap, pair_with=V.fresh),
         "ko": V.table(cand, V.ko, pair_with=V.fresh)}
    for suf, ws in (("novel", V.novel), ("nuis", V.nuis)):
        t[f"cand_{suf}"] = V.table(cand, ws)
        t[f"random_{suf}"] = V.table(rnd, ws)
        t[f"frozen_{suf}"] = V.table(frozen, ws)
        t[f"wait_{suf}"] = V.table(wait, ws)
    stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{V.fresh.provenance['set_id']}/statval-eq"
    ch = res["checks"]
    mine = RU.assemble(t, stream, mtype, controller=(cand_kind == "controller"), lab=V.lab()["status"],
                       oe_status=ch["attribution"]["observation_equivalence"]["status"],
                       utility_status=ch["utility"]["status"], novelty_status=ch["novelty"]["status"])
    return res, mine, V, cand


def _same_tests(a: dict, b: dict):
    assert a["status"] == b["status"]
    assert set(a.get("tests", {})) == set(b.get("tests", {}))
    for c, x in a.get("tests", {}).items():
        y = b["tests"][c]
        for k in ("p_one_sided", "p_holm", "delta", "world_positive_fraction"):
            assert x[k] == y[k], (c, k)
        assert x["ci95"] == y["ci95"] and x["pass"] == y["pass"]
        assert x["per_seed"] == y["per_seed"]


@pytest.mark.parametrize("mtype,kind,p", [("thermal", "controller", 0.5), ("thermal", "controller", 1.0),
                                          ("intake", "fused", None)])
def test_assembly_equals_disc_verifier(tmp_path, mtype, kind, p):
    res, mine, V, cand = _verify_and_tables(tmp_path, mtype, kind, p)
    if p == 1.0:
        assert res["verdict"] == "VERIFIED"          # the PASS path of every check is exercised
    ch, mc = res["checks"], mine["checks"]
    assert mine["verdict"] == res["verdict"]
    assert sorted(mine["gating"]) == sorted(res["gating_checks"])
    for c in ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"):
        assert mc[c]["status"] == ch[c]["status"], c
    _same_tests(mc["reproducibility"], ch["reproducibility"])
    for k in ("trigger_actions_to_wait", "cause_species_knockout"):
        a, b = mc["intervention"]["policy"][k], ch["intervention"]["policy"][k]
        for f in ("status", "intervened_excess_ci95_hi", "drop_ci95_lo", "candidate_rate", "intervened_rate",
                  "chance_rate"):
            assert a.get(f) == b.get(f), (k, f)
    for p in ("test_novel", "nuisance"):
        _same_tests(mc["generalization"]["parts"][p], ch["generalization"]["parts"][p])
    if kind == "controller":
        # M1's candidate semantics: caused & mask, mean over slots (ControllerArm.per_world)
        eps = cand.episodes(V.fresh, V.fresh_records)
        caused = np.asarray([[e["caused"] for e in w] for w in eps], bool)
        for s in cand.seeds:
            assert np.allclose(cand.per_world(V.fresh, V.fresh_records, s), (caused & cand.mask(V.fresh, s)).mean(1))


# ------------------------------------------------------------------------------------------------ bank
def test_bank_builder_small(tmp_path):
    over = {"random_seeds_fresh": [1000, 1001], "random_seeds_other": [1000], "lab_chunk": 3}
    B = BK.BankBuilder(tmp_path, "thermal", n_worlds=4, start=PLUMB, cfg_override=over, log=lambda *a: None)
    assert B.run()
    assert all(B.checks.values()) and len(B.checks) == 6
    p = B.finalize()
    b = M.Bank(p)
    assert b.R.shape == (4, 8, 2) and b.RA.shape == b.RK.shape == b.RV.shape == b.RU.shape == (4, 4, 2)
    assert b.P.shape == (4, 4, 2) and b.PS.shape == (2, 4, 2) and b.LAB.shape == (4, 3)
    assert np.array_equal(b.P[0], b.WT)
    assert sorted(b.src) == [0, 1, 2, 3] and not np.any(b.src == np.arange(4))
    man = json.loads((tmp_path / "bank" / "bank_thermal.manifest.json").read_text())
    assert man["declarations"]["disc_protocol_sha256"] == BK.DISC_D3_SHA256
    # resumable: a second run computes nothing and finalize is byte-stable in content
    B2 = BK.BankBuilder(tmp_path, "thermal", n_worlds=4, start=PLUMB, cfg_override=over, log=lambda *a: None)
    assert B2.run() and B2._V is None


# ------------------------------------------------------------------------------------------------ synthetic bank
def _fake_bank(path, mtype="thermal", N=40, seed=0):
    rng = np.random.default_rng(seed)
    hi = rng.random(N) < 0.15                                    # a few high-chance layouts

    def pool(K, base):
        p = np.where(hi, 0.6, base)[:, None, None]
        return (rng.random((N, K, 2)) < p).astype(np.uint8)

    O = (rng.random((N, 2)) < 0.8).astype(np.uint8)
    b = {"R": pool(64, 0.03), "RA": pool(32, 0.02), "RK": pool(32, 0.0), "RV": pool(32, 0.03), "RU": pool(32, 0.03),
         "WT": (rng.random((N, 2)) < np.where(hi, 0.5, 0.0)[:, None]).astype(np.uint8),
         "WTV": np.zeros((N, 2), np.uint8), "WTU": np.zeros((N, 2), np.uint8),
         "O": O, "OA": (O * (rng.random((N, 2)) < 0.1)).astype(np.uint8), "OK": np.zeros((N, 2), np.uint8),
         "OU": (rng.random((N, 2)) < 0.75).astype(np.uint8), "OV": (rng.random((N, 2)) < 0.7).astype(np.uint8),
         "P": (rng.random((4, N, 2)) < np.asarray([0.0, 0.1, 0.1, 0.2])[:, None, None]).astype(np.uint8),
         "src": np.roll(np.arange(N), 1), "LAB": np.tile(np.asarray([1, 0, 0], np.uint8), (N, 1)),
         "SI": (rng.random((N, 2)) < 0.9).astype(np.uint8), "SIA": (rng.random((N, 2)) < 0.85).astype(np.uint8),
         "SIK": np.zeros((N, 2), np.uint8), "SIU": (rng.random((N, 2)) < 0.8).astype(np.uint8),
         "SIV": (rng.random((N, 2)) < 0.8).astype(np.uint8),
         "PS": (rng.random((2, N, 2)) < 0.3).astype(np.uint8)}
    b["P"][0] = b["WT"]
    man = {"type": mtype, "summary": {}, "checks": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez_compressed(f, meta=np.asarray(json.dumps(man)), **b)
    (path.parent / f"bank_{mtype}.manifest.json").write_text(json.dumps(man))
    return M.Bank(path)


CELLS = [M.Cell("m1", "M1"), M.Cell("m1k", "M1", kappa=4.0), M.Cell("m2", "M2"), M.Cell("m2k", "M2", kappa=4.0, S=3),
         M.Cell("m2e1", "M2", kappa=4.0, Ec=1), M.Cell("m3", "M3", target="survival"),
         M.Cell("tilt", "M2", weights="tilt_down"), M.Cell("half", "M1", weights="half_odd")]


@pytest.mark.parametrize("cell", CELLS, ids=[c.name for c in CELLS])
def test_truths_match_simulation(tmp_path, cell):
    b = _fake_bank(tmp_path / "bank" / "bank_thermal.npz")
    q, qv = M.weights(b.score, cell.weights), M.weights(b.score_v, cell.weights)
    x = 0.3 if cell.model != "M3" else 0.2
    tr = M.truths(b, cell, x, q)
    rng = np.random.default_rng(1)
    acc = {k: [] for k in ("cand", "random", "wait_only", "contingency_shuffled_replay", "abl")}
    for _ in range(3000):
        t = M.draw(b, cell, x, rng, q, qv)["tables"]
        acc["cand"].append(t["cand"].mean())
        acc["random"].append(t["random"].mean())
        acc["wait_only"].append(t["wait_only"].mean())
        acc["contingency_shuffled_replay"].append(t["replay"].mean())
        acc["abl"].append(t["abl"].mean())
        if cell.model != "M3":
            for k in ("cand", "random", "wait_only"):
                acc.setdefault(f"novel:{k}", []).append(t[{"cand": "cand_novel", "random": "random_novel",
                                                           "wait_only": "wait_novel"}[k]].mean())
    if cell.model != "M3":
        tr = dict(tr, **{f"novel:{k}": v for k, v in M.truths_novel(b, cell, x, qv).items()})
    for k, v in acc.items():
        v = np.asarray(v)
        se = v.std() / math.sqrt(len(v))
        assert abs(v.mean() - tr[k]) < 4 * se + 1e-9, (cell.name, k, v.mean(), tr[k])


def test_solve_places_the_boundary(tmp_path):
    b = _fake_bank(tmp_path / "bank" / "bank_thermal.npz")
    m = LV.margin("D3")
    for cell in (M.Cell("a", "M1", k=1.0), M.Cell("b", "M2", kappa=4.0, k=2.0), M.Cell("c", "M1", k=0.0),
                 M.Cell("d", "M2", target="wait_only"), M.Cell("e", "M3", target="survival"),
                 M.Cell("g", "M2", kappa=4.0, target="novel:random", rule="gen_novel")):
        s = M.solve(b, cell)
        assert s["feasible"] and s["monotone"], cell
        if cell.target == "survival":
            assert abs(s["truths"]["abl"] - s["truths"]["random"] - m) < 1e-9
        elif cell.target == "strongest":
            assert abs(min(s["deltas"].values()) - cell.k * m) < 1e-9
        else:
            assert abs(s["deltas"][cell.target.split(":")[-1]] - m) < 1e-9
    assert not M.solve(b, M.Cell("f", "M1", k=40.0))["feasible"]


def test_lfc_reading_equals_compare_when_other_controls_are_far():
    """In the least-favourable configuration Holm leaves the boundary control's own p against alpha, so compare()'s
    pass for that control equals rule.lfc_pass."""
    from crucible6.discovery.verifier import compare
    rng = np.random.default_rng(7)
    m = LV.margin("D3")
    agree = 0
    for r in range(60):
        base = rng.beta(0.5, 8, 32)
        cand = np.clip(base[None] + 0.05 + rng.normal(0, 0.08, (5, 32)) + 0.02 * rng.normal(), 0, 1)
        rnd = np.clip(base[None] + rng.normal(0, 0.08, (5, 32)), 0, 1)
        far = np.zeros((5, 32)) - 1.0
        out = compare(cand, {"random": rnd, "frozen": far, "wait_only": far[:1], "contingency_shuffled_replay": far},
                      m, f"statval/test/lfc/{r}", paired=("frozen", "contingency_shuffled_replay"))
        t = out["tests"]["random"]
        assert t["pass"] == RU.lfc_pass(t, LV.VERIFIER)
        agree += t["pass"]
    assert 0 < agree < 60                                         # both outcomes exercised


def test_evaluate_is_resumable_and_deterministic(tmp_path, monkeypatch):
    _fake_bank(tmp_path / "bank" / "bank_thermal.npz", N=40)
    monkeypatch.setattr(EV, "CHUNK", 4)
    small = [dataclasses.replace(c, n=8) for c in EV.cells_for("thermal") if c.name in ("P1_k1", "P4_k1", "P7",
                                                                                        "L-P1_random", "G-P4_random")]
    monkeypatch.setattr(EV, "cells_for", lambda t: small)
    EV._SOL.clear()
    EV.evaluate(tmp_path, types=("thermal",), log=lambda *a: None)
    files = sorted((tmp_path / "eval").rglob("chunk_*.npz"))
    assert len(files) == 10
    before = {f: dict(np.load(f)) for f in files}
    files[1].unlink()
    EV._SOL.clear()
    EV.evaluate(tmp_path, types=("thermal",), log=lambda *a: None)
    for f, arr in before.items():
        z = np.load(f)
        for k in arr:
            if k != "meta":
                assert np.array_equal(arr[k], z[k], equal_nan=True), (f, k)
    from crucible6.statval import report as RP
    monkeypatch.setattr(RP, "cells_for", lambda t: small)
    monkeypatch.setattr(RP, "TYPES", ("thermal",))
    res = RP.report(tmp_path)
    c = res["types"]["thermal"]["cells"]["P1_k1"]
    assert c["n"] == 8 and c["classification"] in ("HOLDS", "UNRESOLVED", "VIOLATED")
    g = res["types"]["thermal"]["cells"]["G-P4_random"]
    assert g["n"] == 8 and "test-novel" in g["quantity"] and g["primary"]["n"] == 8
    assert (tmp_path / "report" / "results.md").exists()
    sums = RP.export_evidence(tmp_path, tmp_path / "ev")
    assert "records_thermal.npz" in sums and "SHA256SUMS" in {p.name for p in (tmp_path / "ev").iterdir()}
    z = np.load(tmp_path / "ev" / "records_thermal.npz")
    assert np.array_equal(z["P1_k1|verdict"], res_cols_verdict(tmp_path))


def test_short_cut_preserves_the_verdict(tmp_path, monkeypatch):
    """From FULL_COMPONENTS on, a reproducibility FAIL stops the subsample; the verdict must equal the full rule's."""
    b = _fake_bank(tmp_path / "bank" / "bank_thermal.npz", N=40)
    cell = M.Cell("sc", "M1", n=40, k=1.0)
    sol = M.solve(b, cell)
    monkeypatch.setattr(EV, "FULL_COMPONENTS", 20)
    monkeypatch.setattr(EV, "CHUNK", 40)
    f = EV.run_unit(tmp_path, b, cell, 0, sol, None, None)
    z = np.load(f)
    monkeypatch.setattr(EV, "FULL_COMPONENTS", 10 ** 9)
    g = np.load(EV.run_unit(tmp_path / "full", b, cell, 0, sol, None, None))
    assert np.array_equal(z["verdict"], g["verdict"]) and np.array_equal(z["verdict_exact"], g["verdict_exact"])
    assert np.array_equal(z["rep"], g["rep"])
    assert z["short_circuit"][:20].sum() == 0 and z["short_circuit"][20:].sum() > 0


def res_cols_verdict(out):
    from crucible6.statval import report as RP
    return RP.load_cell(out, "thermal", "P1_k1")[1]["verdict"].astype(np.int8)


def test_report_aligns_columns_across_short_cut_chunks(tmp_path, monkeypatch):
    from crucible6.statval import report as RP
    b = _fake_bank(tmp_path / "bank" / "bank_thermal.npz", N=40)
    cell = M.Cell("P1_k0", "M1", n=40, k=0.0)
    sol = M.solve(b, cell)
    monkeypatch.setattr(EV, "FULL_COMPONENTS", 20)
    monkeypatch.setattr(EV, "CHUNK", 20)
    EV.run_unit(tmp_path, b, cell, 0, sol, None, None)
    EV.run_unit(tmp_path, b, cell, 1, sol, None, None)
    (tmp_path / "eval" / "thermal" / "P1_k0" / "solution.json").write_text(json.dumps({"cell": cell.spec(),
                                                                                       "solution": sol}))
    _, cols = RP.load_cell(tmp_path, "thermal", "P1_k0")
    assert {len(v) for v in cols.values()} == {40}
    assert np.array_equal(cols["i"], np.arange(40))
    assert np.isnan(cols["abl"][20:]).all() and not np.isnan(cols["abl"][:20]).any()
    monkeypatch.setattr(RP, "FULL_COMPONENTS", 20)
    out = RP.summarise_cell(cell, json.loads((tmp_path / "eval" / "thermal" / "P1_k0" / "solution.json")
                                             .read_text()), cols)
    assert out["components"]["ablation_vanish"]["n"] == 20 and out["primary"]["n"] == 40


def test_clopper_pearson_matches_the_reference():
    from crucible6.benchmarks.statistical_analysis import clopper_pearson
    from crucible6.statval import report as RP
    for k, n in ((0, 50), (1, 50), (7, 50), (50, 50), (3, 200), (100, 200)):
        assert np.allclose(RP._cp(k, n), clopper_pearson(k, n), atol=1e-6), (k, n)
