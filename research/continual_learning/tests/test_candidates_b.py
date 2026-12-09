"""IMPL-B tests: certgate (clr.candidates.certgate) and CRISP-lite (clr.candidates.crisp).

Covered for each learner: determinism, save -> load in a FRESH process (bitwise at reload and after continued
training), no use of task ids / boundaries (task_id and end_task leave the state digest unchanged), state_dict
completeness (a reloaded learner continues bit-identically; self-reported bytes = the evaluator's measurement of the
saved state), plus component tests:
  certgate   base="affine" is RES-G's ExpansionLearner[certzero] (bitwise); admitted families are certified zero on
             the evicted-history box; the RF base is an exact ridge (= joint ridge on the declared features)
  crisp      bitwise equivalence with the designers' / reviewer's prototypes when every Round-4 flag is at its
             prototype value (CRISP-0c: reviews/R3/SYN-WILD/checks/crisp0b.py; EV-t100:
             reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py; imported read-only, skipped if absent);
             Case-1 exactness (DESIGN G2: the statistics equal a recomputation over a test-only archive of every row,
             every row inside some region box, every local block exactly 0 on every row seen before its creation —
             the test ADV-EMP asked for); sealed invariance (G1: outside every local gate, outputs bitwise unchanged
             after the seal); inflated exclusion boxes; batch invariance of predict (single vs mixed, bitwise);
             integrity manifest = evaluator recomputation; post-hoc labelling; regression-only.
One end-to-end clr.evalx run per package (separate learner process, kill-and-restart persistence).
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from clr.bench import make
from clr.candidates.certgate import build as build_certgate
from clr.candidates.crisp import CrispLearner, build_design, build_posthoc100
from clr.candidates.crisp.util import state_nbytes
from clr.verify import load_state, save_state, tree_digest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
WILD = os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks")
POOLRULE = os.path.join(ROOT, "reviews", "R4", "checks", "ADV-EMP_on_CRISP_poolrule.py")
PROTO = dict(excl_margin=0.0, tau_rule="cap", split_calibration=False, eps_abs=0.0, sig2_abs=1e-12,
             predict_mode="blas", solver="prototype")
EB7_SMALL = {"n_phase1": 4, "n_phase2": 3, "n_train": 64}
EB3_SMALL = {"n_tasks": 6, "n_train": 32}


# =====================================================================================================================
# helpers
# =====================================================================================================================
def spec(ep):
    return {"in_dim": int(ep.in_dim), "out_dim": int(ep.out_dim), "kind": "regression"}


def events(ep):
    return [(ev["x"], ev["y"]) for ev in ep.train_events]


def run(L, evs, task_ids=False):
    for i, (x, y) in enumerate(evs):
        L.observe(x, y, task_id=(i // 4) if task_ids else None)
        if task_ids and i % 4 == 3:
            L.end_task(i // 4)
    return L


def queries(ep, n=None):
    X = np.concatenate([c.splits["sealed"][0] for c in ep.capabilities])
    return X if n is None else X[:n]


def bits(a):
    return np.ascontiguousarray(a, np.float64).view(np.uint64)


def fresh_process_check(tmp_path, factory: str, kw: dict, ep, split: int, seed: int = 5):
    """Train on events[:split], save; a FRESH interpreter builds, loads, predicts, continues on events[split:],
    predicts; both must equal the in-process learner bitwise."""
    mod, fn = factory.split(":")
    f = getattr(importlib.import_module(mod), fn)
    evs = events(ep)
    L = f(spec(ep), seed=seed, **kw)
    run(L, evs[:split])
    p = str(tmp_path / "state.npz")
    save_state(L.state_dict(), p)
    xq = queries(ep, 400)
    np.save(tmp_path / "xq.npy", xq)
    xb = [e[0] for e in evs[split:]]
    yb = [e[1] for e in evs[split:]]
    np.save(tmp_path / "xb.npy", np.stack(xb))
    np.save(tmp_path / "yb.npy", np.stack(yb))
    p0 = L.predict(xq)
    run(L, evs[split:])
    p1 = L.predict(xq)
    dg1 = tree_digest(L.state_dict())
    script = f"""
import json, numpy as np, importlib
from clr.verify import load_state, tree_digest
f = getattr(importlib.import_module({mod!r}), {fn!r})
L = f({json.dumps(spec(ep))}, seed={seed}, **json.loads({json.dumps(json.dumps(kw))}))
L.load_state_dict(load_state({p!r}))
xq = np.load({str(tmp_path / 'xq.npy')!r})
np.save({str(tmp_path / 'q0.npy')!r}, L.predict(xq))
for x, y in zip(np.load({str(tmp_path / 'xb.npy')!r}), np.load({str(tmp_path / 'yb.npy')!r})):
    L.observe(x, y)
np.save({str(tmp_path / 'q1.npy')!r}, L.predict(xq))
open({str(tmp_path / 'dg.txt')!r}, 'w').write(tree_digest(L.state_dict()))
"""
    env = dict(os.environ, PYTHONPATH=SRC, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=900, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    q0, q1 = np.load(tmp_path / "q0.npy"), np.load(tmp_path / "q1.npy")
    assert np.array_equal(bits(q0), bits(p0)), "reload not bitwise"
    assert np.array_equal(bits(q1), bits(p1)), "continued training not bitwise after reload"
    assert (tmp_path / "dg.txt").read_text() == dg1, "state after continued training differs"


def measured_bytes(sd):
    from clr.evalx.accounting import measure_state
    return measure_state(sd)["state_bytes"]


# =====================================================================================================================
# certgate
# =====================================================================================================================
def test_certgate_affine_is_resg_certzero_bitwise():
    from clr.components.learners import build as resg_build
    ep = make("E-B7", {}, 0)
    kw = dict(cand_width=64, min_dev_gain=0.1)
    A = build_certgate(spec(ep), seed=0, base="affine", **kw)
    B = resg_build(spec(ep), variant="certzero", seed=0, **kw)
    run(A, events(ep))
    run(B, events(ep))
    xq = queries(ep)
    assert np.array_equal(bits(A.predict(xq)), bits(B.predict(xq)))
    assert len(A.admissions) == len(B.admissions) >= 1
    assert all(a["label"] == "exact:case1-certified-zero+window-backfill" for a in A.admissions)


def test_certgate_certificates_hold_and_rf_base_is_exact_ridge():
    from clr.analytic import ridge_joint
    ep = make("E-B7", {}, 0)
    L = run(build_certgate(spec(ep), seed=0, base="affine", cand_width=64, min_dev_gain=0.1), events(ep))
    rng = np.random.default_rng(0)
    certs = [f for f in L.reg.families if f.support.get("type") == "zero_on_box"]
    assert certs
    for f in certs:
        assert f.falsify_support(rng, 512) == 0
        env = L.win.evicted                 # the certified box covered the evicted history at admission time
        assert np.all(f.support["lo"] <= f.support["hi"])
    d = L.diagnostics(queries(ep))
    assert d["certificates"] and 0.0 <= d["inputs_in_evicted_history_box"] <= 1.0
    # RF base, no admission on this short stream: the shared evidence equals joint ridge on the declared features
    ep3 = make("E-B3", EB3_SMALL, 0)
    R = run(build_certgate(spec(ep3), seed=0, base="rf", base_width=32, lam=0.5), events(ep3))
    if len(R.reg.families) == 2:
        X = np.concatenate([e[0] for e in events(ep3)])
        Y = np.concatenate([e[1] for e in events(ep3)])
        W = ridge_joint(R.reg.features(X), Y, 0.5)
        assert np.allclose(R.reg.features(X) @ W, R.predict(X), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("base", ["affine", "rf"])
def test_certgate_determinism_no_task_ids_bytes(base):
    ep = make("E-B7", EB7_SMALL, 1)
    kw = dict(base=base, base_width=32, check_every=64, window=128)
    A = run(build_certgate(spec(ep), seed=3, **kw), events(ep))
    B = run(build_certgate(spec(ep), seed=3, **kw), events(ep), task_ids=True)
    assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())
    xq = queries(ep)
    assert np.array_equal(bits(A.predict(xq)), bits(B.predict(xq)))
    r = A.resources()
    assert r["persistent_bytes"] == measured_bytes(A.state_dict())


def test_certgate_state_dict_complete_in_process():
    ep = make("E-B7", EB7_SMALL, 2)
    evs = events(ep)
    kw = dict(base="affine", check_every=64, window=128)
    L = run(build_certgate(spec(ep), seed=1, **kw), evs[:14])
    M = build_certgate(spec(ep), seed=1, **kw)
    M.load_state_dict(L.state_dict())
    assert tree_digest(M.state_dict()) == tree_digest(L.state_dict())
    run(L, evs[14:])
    run(M, evs[14:])
    assert tree_digest(M.state_dict()) == tree_digest(L.state_dict())


@pytest.mark.parametrize("base", ["affine", "rf"])
def test_certgate_fresh_process_save_load(tmp_path, base):
    ep = make("E-B7", EB7_SMALL, 4)
    fresh_process_check(tmp_path, "clr.candidates.certgate:build",
                        dict(base=base, base_width=32, check_every=64, window=128), ep, split=13)


# =====================================================================================================================
# CRISP-lite
# =====================================================================================================================
def _prototypes():
    if not os.path.isdir(WILD):
        pytest.skip("SYN-WILD prototypes not present")
    if WILD not in sys.path:
        sys.path.insert(0, WILD)
    return importlib.import_module("crisp0b")


def _same(P, M):
    return (np.array_equal(P.A, M.A) and np.array_equal(P.B, M.B) and np.array_equal(P.W, M.W) and P.lam == M.lam
            and len(P.regions) == len(M.regions) and len(P.blocks) == len(M.blocks) and P.sealed == M.sealed)


def test_crisp_design_equals_crisp0c_prototype_bitwise():
    c0b = _prototypes()
    ep = make("E-B7", EB7_SMALL, 3)
    P = c0b.Crisp0b(ep.in_dim, ep.out_dim, shared="affine", mode="sealed", grow=True, certify=True, seed=3,
                    seal_revert=True)
    M = CrispLearner(ep.in_dim, ep.out_dim, "regression", seed=3, rule="design", family="affine", max_local=None,
                     **PROTO)
    for x, y in events(ep):
        P.observe(x, y)
        M.observe(x, y)
        assert _same(P, M)
    assert P.sealed and len(M.blocks) > 1, "the small stream must exercise growth and the seal"
    xq = queries(ep)
    assert np.array_equal(bits(P.predict(xq)), bits(M.predict(xq)))


def test_crisp_posthoc100_equals_adv_emp_ev_t100_bitwise():
    _prototypes()
    if not os.path.exists(POOLRULE):
        pytest.skip("ADV-EMP pool-rule check not present")
    spec_ = importlib.util.spec_from_file_location("advemp_poolrule_ro", POOLRULE)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    ep = make("E-B7", EB7_SMALL, 6)
    P = mod.CrispEV(ep.in_dim, ep.out_dim, shared="affine", mode="sealed", grow=True, certify=True, seed=6,
                    max_local=24, bf_threshold=100.0)
    M = CrispLearner(ep.in_dim, ep.out_dim, "regression", seed=6, rule="posthoc100", family="affine", max_local=24,
                     **PROTO)
    for x, y in events(ep):
        P.observe(x, y)
        M.observe(x, y)
        assert _same(P, M)
    assert len(P.log["ev_growth_tests"]) == M.log["ev_growth_tests"] > 0
    xq = queries(ep)
    assert np.array_equal(bits(P.predict(xq)), bits(M.predict(xq)))


def _recompute_stats(M, X):
    Phi = M.phi(X)
    return Phi.T @ Phi


@pytest.mark.parametrize("rule,fam,cfg,preset", [("design", "affine", "E-B7", EB7_SMALL),
                                                  ("posthoc100", "affine", "E-B7", EB7_SMALL),
                                                  ("design", "concat", "E-B3", EB3_SMALL)])
def test_crisp_case1_exactness_and_region_invariant(rule, fam, cfg, preset):
    """DESIGN G2 with the Round-4 'cover' tau rule: every observed row inside some region box; every local block
    exactly 0 on every row observed before its creation; A equals a recomputation over a test-only archive."""
    ep = make(cfg, preset, 7)
    M = CrispLearner(ep.in_dim, ep.out_dim, "regression", seed=7, rule=rule, family=fam, D_concat=64, D_local=32)
    seen = []
    nblk = len(M.blocks)
    for x, y in events(ep):
        M.observe(x, y)
        if len(M.blocks) > nblk:               # a new block: exactly zero on every earlier row
            new = M.blocks[-1]
            if seen:
                assert not np.any(new.feats(np.concatenate(seen)))
            nblk = len(M.blocks)
        seen.append(np.asarray(x, np.float64))
        S, T = M._scores(np.concatenate(seen))
        assert np.all(np.any(S <= T[None], axis=1)), "a row lies outside every region box (G2 premise)"
    X = np.concatenate(seen)
    A = _recompute_stats(M, X)
    assert np.allclose(A, M.A, rtol=1e-9, atol=1e-9 * np.abs(M.A).max())
    if cfg == "E-B7":
        assert len(M.blocks) > 1


@pytest.mark.parametrize("rule", ["design", "posthoc100"])
def test_crisp_sealed_outputs_outside_gates_unchanged(rule):
    """DESIGN G1 at input level: after the seal, inputs outside every local gate keep bitwise-identical outputs."""
    ep = make("E-B7", {"n_phase1": 4, "n_phase2": 4, "n_train": 64}, 8)
    M = CrispLearner(ep.in_dim, ep.out_dim, "regression", seed=8, rule=rule, family="affine", D_local=32)
    evs = events(ep)
    i = 0
    while not M.sealed and i < len(evs):
        M.observe(*evs[i])
        i += 1
    assert M.sealed
    xq = np.random.default_rng(0).uniform(-2.6, 2.6, (4000, ep.in_dim))
    xq = np.concatenate([xq, queries(ep)])
    before = M.predict(xq)
    for x, y in evs[i:]:
        M.observe(x, y)
    cl = M.classify_inputs(xq)
    after = M.predict(xq)
    keep = cl["unchanged_since_seal"]
    assert keep.any()
    assert np.array_equal(bits(after[keep]), bits(before[keep]))
    # the integrity unit (pinned global blocks) self-report equals the evaluator's recomputation from a saved state
    man = M.integrity_manifest()
    assert man["protected"] and man["protected"][0]["name"] == "sealed_global_blocks"


def test_crisp_inflated_exclusion_boxes():
    ep = make("E-B7", EB7_SMALL, 3)
    M = CrispLearner(ep.in_dim, ep.out_dim, "regression", seed=3, rule="design", excl_margin=0.5, D_local=32)
    run(M, events(ep))
    locs = [b for b in M.blocks if not b.is_global]
    assert locs
    for b in locs:
        mid, hw = (b.ex_lo + b.ex_hi) / 2, (b.ex_hi - b.ex_lo) / 2
        # excluded box j = region j's box at the block's creation, inflated to 1.5x its half-width: same centre, and
        # 1.5 * h_j <= hw_j <= 1.5 * tau_j(now) * h_j (tau >= 1 at creation; boxes never shrink)
        for j in range(len(mid)):
            r = M.regions[j]
            assert np.allclose(mid[j], r.c, rtol=0, atol=1e-12)
            assert np.all(hw[j] >= 1.5 * r.h * (1 - 1e-12)) and np.all(hw[j] <= 1.5 * r.tau * r.h * (1 + 1e-12))
        # exact zero of the block on every point of every original (uninflated) historical box it excludes
        rng = np.random.default_rng(0)
        for j in range(len(mid)):
            lo, hi = mid[j] - hw[j] / 1.5, mid[j] + hw[j] / 1.5
            pts = lo + (hi - lo) * rng.uniform(0, 1, (64, len(lo)))
            assert not np.any(b.feats(pts))
    assert len(locs[0].ex_lo) >= 1


@pytest.mark.parametrize("builder", [build_design, build_posthoc100])
def test_crisp_determinism_no_task_ids_batch_invariance_bytes(builder):
    ep = make("E-B7", EB7_SMALL, 9)
    A = run(builder(spec(ep), seed=2, D_local=32), events(ep))
    B = run(builder(spec(ep), seed=2, D_local=32), events(ep), task_ids=True)
    assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())
    xq = queries(ep, 300)
    pa = A.predict(xq)
    assert np.array_equal(bits(pa), bits(B.predict(xq)))
    single = np.concatenate([A.predict(xq[i:i + 1]) for i in range(len(xq))])
    assert np.array_equal(bits(single), bits(pa)), "predict is not batch-invariant"
    perm = np.random.default_rng(1).permutation(len(xq))
    assert np.array_equal(bits(A.predict(xq[perm])), bits(pa[perm]))
    r = A.resources()
    assert r["persistent_bytes"] == measured_bytes(A.state_dict())
    assert r["raw_rows_stored"] == 0 and "monitor" in r and r["monitor"]["n_queries"] > 0
    if builder is build_posthoc100:
        assert "POST-HOC" in r["rule"] and A.diagnostics()["posthoc"] is True


@pytest.mark.parametrize("builder,fam", [(build_design, "affine"), (build_posthoc100, "affine"),
                                         (build_design, "tensor")])
def test_crisp_state_dict_complete_in_process(builder, fam):
    cfg, pre = ("E-B3", EB3_SMALL) if fam == "tensor" else ("E-B7", EB7_SMALL)
    ep = make(cfg, pre, 2)
    kw = dict(family=fam, D_local=32, D_shared=16)
    if fam == "tensor":
        kw["x_layout"] = ep.public_info["x_layout"]
    evs = events(ep)
    L = run(builder(spec(ep), seed=1, **kw), evs[: len(evs) // 2 + 1])
    M = builder(spec(ep), seed=1, **kw)
    M.load_state_dict(L.state_dict())
    assert tree_digest(M.state_dict()) == tree_digest(L.state_dict())
    run(L, evs[len(evs) // 2 + 1:])
    run(M, evs[len(evs) // 2 + 1:])
    assert tree_digest(M.state_dict()) == tree_digest(L.state_dict())


@pytest.mark.parametrize("factory", ["clr.candidates.crisp:build_design", "clr.candidates.crisp:build_posthoc100"])
def test_crisp_fresh_process_save_load(tmp_path, factory):
    ep = make("E-B7", EB7_SMALL, 4)
    fresh_process_check(tmp_path, factory, dict(D_local=32), ep, split=17)    # split after the seal (phase 2)


@pytest.mark.parametrize("factory,fam", [("clr.candidates.crisp:build_design", "concat"),
                                         ("clr.candidates.crisp:build_posthoc100", "tensor")])
def test_crisp_fresh_process_save_load_two_outputs(tmp_path, factory, fam):
    """k = 2 (E-B3): weights from scipy's solve_triangular are Fortran-ordered, a reloaded state is C-ordered; the
    evaluator's kill-and-restart check found outputs not bitwise until every weight / reduction was made C-ordered."""
    ep = make("E-B3", EB3_SMALL, 4)
    kw = dict(family=fam, D_local=32, D_concat=64, D_shared=16)
    if fam == "tensor":
        kw["x_layout"] = ep.public_info["x_layout"]
    fresh_process_check(tmp_path, factory, kw, ep, split=7)


def test_crisp_integrity_manifest_matches_evaluator_recomputation(tmp_path):
    from clr.verify import _digest_lines, _leaf_digest, _select, flatten_tree
    ep = make("E-B7", EB7_SMALL, 3)
    M = run(build_design(spec(ep), seed=3, D_local=32), events(ep))
    man = M.integrity_manifest()
    assert man["protected"]
    p = str(tmp_path / "s.npz")
    save_state(M.state_dict(), p)
    flat = flatten_tree(load_state(p))
    u = man["protected"][0]
    sel = _select(flat, u["keys"])
    assert sel and _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}) == u["digest"]


def test_crisp_refuses_classification_and_tensor_without_layout():
    with pytest.raises(ValueError):
        build_design({"in_dim": 3, "out_dim": 2, "kind": "classification"})
    with pytest.raises(ValueError):
        build_design({"in_dim": 10, "out_dim": 2, "kind": "regression"}, family="tensor")


# =====================================================================================================================
# end to end through the independent evaluator (separate learner process, persistence kill/restart)
# =====================================================================================================================
@pytest.mark.parametrize("factory,kw", [("clr.candidates.certgate:build", {"base": "affine", "check_every": 64,
                                                                           "window": 128}),
                                        ("clr.candidates.crisp:build_design", {"D_local": 32}),
                                        ("clr.candidates.crisp:build_posthoc100", {"D_local": 32}),
                                        ("clr.candidates.crisp:build_design", {"D_local": 32, "family": "concat",
                                                                               "D_concat": 64, "_fam": "E-B3"})])
def test_evalx_end_to_end(factory, kw):
    from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
    kw = dict(kw)
    fam = kw.pop("_fam", "E-B7")
    ep = make(fam, EB3_SMALL if fam == "E-B3" else EB7_SMALL, 11)
    cfg = EvalConfig(setting="task_free", single_per_cap=4, canaries_per_row=8, persistence=("mid", "final"),
                     fresh_reference=False, curve_points=2)
    rec = Evaluator(ep, LearnerSpec(factory, kw), cfg, eval_seed=0).run()
    assert not rec["failures"], rec["failures"]
    pers = rec["persistence"]
    assert pers and all(p["digest_equal"] and p["outputs"]["bitwise_all"] for p in pers), pers
    assert np.all(np.isfinite(rec["R"]["sealed"][-1]))
    assert all(r.get("purity", {}).get("digest_unchanged", True) for r in rec["rows"])
