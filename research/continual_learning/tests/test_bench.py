"""Tests for the decisive benchmark generators clr.bench (E-B1 ... E-B12; owner BENCH).

Run: PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/test_bench.py

Covered: determinism from (config, seed); no private fields in public training events (schema, label-column scan,
an indistinguishability check for the E-B5 control, the evalx leakage audit when available); split disjointness and
seed-range disjointness; separability (privileged oracle / joint upper bound vs trivial lower bound); family-specific
certificates (E-B1 rank and exactness, E-B2 bounds, E-B5 ambiguity, E-B7 non-representability, E-B10 levels).
"""
import numpy as np
import pytest

from clr.bench import FAMILIES, IMAGE_FAMILIES, contract
from clr.bench import eb02_capacity, eb05_context_conflict, eb10_continual_rl

# small configurations so the whole module runs in seconds
SMALL = {
    "E-B1": dict(d_in=24, n_tasks=10, n_low_tasks=3, n_train=24, n_eval=48),
    "E-B2": dict(n_tasks=8, facts_per_task=20, d_key=16),
    "E-B3": dict(n_tasks=8, n_eval=48),
    "E-B4": dict(n_tasks=12, n_pool_assignments=6, n_eval=48),
    "E-B5": dict(n_train=1200, n_eval=96),
    "E-B6": dict(phase_len=320, n_eval=64),
    "E-B7": dict(n_phase1=4, n_phase2=3, n_train=64, n_eval=64),
    "E-B8": dict(n_shifts=60, n_eval=16),
    "E-B9": dict(n_train_variants=6, n_tasks=8, n_train=80, n_novel=2, n_novelslot=2, n_eval=64),
    "E-B10": dict(n_variants=3, n_tasks=4, n_train=96, n_eval=64),
    "E-B11": dict(base_config=dict(n_tasks=12, n_pool_assignments=6, n_eval=48)),
    "E-B12": dict(base_config=dict(n_tasks=12, n_pool_assignments=6, n_eval=48)),
}
# synthetic families only; the R8 image families (E-B13..E-B15: uint8 / float32 inputs from local dataset caches, no
# oracle) are tested in tests/test_r8_vision.py
FAMS = sorted((f for f in FAMILIES if f not in IMAGE_FAMILIES), key=lambda f: int(f.split("B")[1]))
_CACHE: dict = {}


def episode(fam, seed=3, **over):
    key = (fam, seed, tuple(sorted(over.items())))
    if key not in _CACHE:
        _CACHE[key] = FAMILIES[fam].make({**SMALL[fam], **over}, seed)
    return _CACHE[key]


def test_registry_complete():
    assert FAMS == [f"E-B{k}" for k in range(1, 13)]
    assert sorted(FAMILIES, key=lambda f: int(f.split("B")[1])) == [f"E-B{k}" for k in range(1, 16)]
    for f, m in FAMILIES.items():
        for attr in ("FAMILY", "VERSION", "DEFAULTS", "KNOBS", "PRESETS", "make"):
            assert hasattr(m, attr), (f, attr)
        assert m.__doc__ and "Hidden structure" in m.__doc__ or f in ("E-B11", "E-B12"), f
        assert set(m.KNOBS) <= set(m.DEFAULTS), (f, set(m.KNOBS) - set(m.DEFAULTS))


# ---------------------------------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fam", FAMS)
def test_determinism(fam):
    a = FAMILIES[fam].make(SMALL[fam], 5)
    b = FAMILIES[fam].make(SMALL[fam], 5)
    c = FAMILIES[fam].make(SMALL[fam], 6)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    for ea, eb in zip(a.train_events, b.train_events):
        assert np.array_equal(ea["x"], eb["x"]) and np.array_equal(ea["y"], eb["y"])
    assert a.boundaries == b.boundaries
    assert [x.capability_id for x in a.capabilities] == [x.capability_id for x in b.capabilities]


def test_presets_resolve_and_unknown_key_rejected():
    for f, m in FAMILIES.items():
        for name, pre in m.PRESETS.items():
            contract.resolve(m.DEFAULTS, pre)
    with pytest.raises(KeyError):
        FAMILIES["E-B1"].make({"no_such_knob": 1}, 0)


def test_split_streams_are_independent_of_each_other():
    """Changing the evaluation-split size must not change the training stream (named independent RNG streams)."""
    a = FAMILIES["E-B4"].make({**SMALL["E-B4"], "n_eval": 48}, 2)
    b = FAMILIES["E-B4"].make({**SMALL["E-B4"], "n_eval": 80}, 2)
    for ea, eb in zip(a.train_events, b.train_events):
        assert np.array_equal(ea["x"], eb["x"]) and np.array_equal(ea["y"], eb["y"])


# ---------------------------------------------------------------------------------------------------------------------
# No private-field leakage into public training events
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fam", FAMS)
def test_public_events_schema(fam):
    ep = episode(fam)
    assert contract.check_public_events(ep) == []
    for e in ep.train_events:
        assert set(e) == {"x", "y"}
        assert e["x"].dtype == np.float64
    pv = ep.public_view()
    assert "private" not in pv and "capabilities" not in pv
    for k in pv["public_info"]:
        assert not any(p in k.lower() for p in ("regime", "mech_id", "seed", "variant", "phase", "oracle"))


def _label_columns_absent(X, labels):
    """No input column equals (an affine image of) a hidden per-sample label sequence."""
    lab = np.asarray(labels, float)
    if lab.std() == 0:
        return True
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.std() == 0:
            continue
        r = np.corrcoef(col, lab)[0, 1]
        if abs(r) > 0.999:
            return False
    return True


def test_regime_labels_not_in_inputs_eb5_eb6():
    for lv in ("noisy", "history", "indistinguishable"):
        ep = episode("E-B5", level=lv)
        X = np.concatenate([e["x"] for e in ep.train_events])
        assert _label_columns_absent(X, ep.private["train_regimes"]), lv
    ep = episode("E-B6")
    X = np.concatenate([e["x"] for e in ep.train_events])
    lab = np.concatenate([np.full(r[1] - r[0], i) for i, r in enumerate(ep.private["phase_ranges"])])
    ev_lab = np.repeat(lab, [len(e["x"]) for e in ep.train_events])
    assert _label_columns_absent(X, ev_lab)


def test_indistinguishable_control_carries_no_regime_information():
    """E-B5 control: a classifier from the public input to the hidden regime is at chance on held-out data."""
    ep = FAMILIES["E-B5"].make({"level": "indistinguishable", "n_train": 6000}, 11)
    X = np.concatenate([e["x"] for e in ep.train_events])
    r = ep.private["train_regimes"]
    Z = np.concatenate([X, X ** 2, np.ones((len(X), 1))], 1)
    tr, te = slice(0, 4000), slice(4000, None)
    w = np.linalg.lstsq(Z[tr], 2.0 * r[tr] - 1, rcond=None)[0]
    acc = float(((Z[te] @ w > 0) == (r[te] == 1)).mean())
    assert abs(acc - 0.5) < 0.05, acc
    # whereas with a noisy cue the same probe decodes the regime well above chance
    ep2 = FAMILIES["E-B5"].make({"level": "noisy", "n_train": 6000}, 11)
    X2 = np.concatenate([e["x"] for e in ep2.train_events])
    r2 = ep2.private["train_regimes"]
    Z2 = np.concatenate([X2, X2 ** 2, np.ones((len(X2), 1))], 1)
    w2 = np.linalg.lstsq(Z2[tr], 2.0 * r2[tr] - 1, rcond=None)[0]
    assert float(((Z2[te] @ w2 > 0) == (r2[te] == 1)).mean()) > 0.8


def test_mechanism_ids_not_in_inputs_eb4_eb9_eb10():
    ep = episode("E-B4")
    X = np.concatenate([e["x"] for e in ep.train_events])
    seq = ep.private["task_sequence"]
    pool = ep.private["pool"]
    n_per_task = SMALL["E-B4"].get("n_train", FAMILIES["E-B4"].DEFAULTS["n_train"])
    for j in range(FAMILIES["E-B4"].DEFAULTS["n_slots"]):
        lab = np.repeat([pool[i][j] for i in seq], n_per_task)
        assert _label_columns_absent(X, lab)
    for L in (2, 3, 4, 5):          # level 1 declares ids publicly by design
        ep = episode("E-B10", level=L)
        assert "declared_ids_in_observation" not in ep.public_info
        if L >= 3:
            assert "declared_structure_adjacency" not in ep.public_info
    ep1 = episode("E-B10", level=1)
    assert ep1.public_info.get("_declared_privileged") is True


def test_evalx_leakage_audit_if_available():
    leakage = pytest.importorskip("clr.evalx.leakage")
    for fam in FAMS:
        rep = leakage.audit_episode(episode(fam))
        assert not rep["overlap_flag"], fam
        assert not rep.get("surrogate_flag"), fam


# ---------------------------------------------------------------------------------------------------------------------
# Split disjointness and seed policy
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fam", FAMS)
def test_split_disjointness(fam):
    ep = episode(fam)
    assert contract.check_splits(ep) == []
    assert contract.check_episode(ep) == []
    for c in ep.capabilities:
        assert "sealed" in c.splits and "dev_anchor" in c.splits


def test_protected_split_is_training_data_and_declared():
    ep = episode("E-B3")
    assert ep.overlap_allowed_splits == ["protected"]
    train = {r.tobytes() for e in ep.train_events for r in e["x"]}
    c = ep.capabilities[0]
    assert all(r.tobytes() in train for r in c.splits["protected"][0])
    ep.overlap_allowed_splits = []                    # without the declaration the overlap is a violation
    assert any("also in training" in b for b in contract.check_splits(ep))
    ep.overlap_allowed_splits = ["protected"]


def test_seed_roles_disjoint():
    assert contract.seed_role(0) == "dev" and contract.seed_role(2 ** 31 - 1) == "dev"
    assert contract.seed_role(2 ** 32) == "sealed"
    for bad in (-1, 2 ** 31, 2 ** 32 - 1, 2 ** 62):
        with pytest.raises(ValueError):
            contract.seed_role(bad)
    s = contract.sealed_seed(b"not-a-real-salt", "E-B4", 0)
    assert contract.seed_role(s) == "sealed"
    ep = FAMILIES["E-B4"].make(SMALL["E-B4"], s)
    assert ep.seed_role == "sealed" and contract.check_episode(ep) == []


def test_novel_capabilities_never_trained():
    ep = episode("E-B4")
    trained = {tuple(ep.private["pool"][i]) for i in ep.private["task_sequence"]}
    pairs = {(j, a[j]) for a in trained for j in range(len(next(iter(trained))))}
    for c in ep.capabilities:
        if c.learned_at is None:
            a = tuple(c.private["assignment"])
            assert a not in trained
            known = all((j, a[j]) in pairs for j in range(len(a)))
            assert known == (c.private["novel"] == "novel")
    ep9 = episode("E-B9")
    tv = set(ep9.private["train_variants"])
    pools = ep9.private["pools"]
    assert not (set(pools["dev"]) & set(pools["sealed"]))
    for p in pools.values():
        assert not (set(p) & tv)


# ---------------------------------------------------------------------------------------------------------------------
# Separability: privileged oracle / joint upper bound vs trivial lower bound
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fam", FAMS)
def test_separability_oracle_vs_trivial(fam):
    ep = episode(fam)
    ref = contract.reference_scores(ep, "sealed")
    orc = np.mean([v["oracle"] for v in ref.values()])
    triv = np.mean([v["trivial"] for v in ref.values()])
    assert orc > 0.9, (fam, orc)
    assert orc - triv > 0.5, (fam, orc, triv)


def test_joint_least_squares_is_exact_on_eb1_span():
    """E-B1 joint upper bound: minimum-norm least squares on ALL training data recovers W* on the span, including the
    late low-energy directions (noise = 0), while the trivial predictor does not."""
    ep = episode("E-B1")
    X = np.concatenate([e["x"] for e in ep.train_events])
    Y = np.concatenate([e["y"] for e in ep.train_events])
    W = np.linalg.lstsq(X, Y, rcond=1e-12)[0]
    span = ep.capability("span")
    xs, ys = span.splits["sealed"]
    assert contract.score("regression", xs @ W, ys) > 0.999
    assert contract.score("regression", contract.trivial_predict(ep, xs), ys) < 0.05
    assert ep.private["rank_after_task"][-1] == ep.private["total_rank"] == np.linalg.matrix_rank(X, tol=1e-9)
    low = [c for c in ep.capabilities if c.private.get("low_energy_task")]
    assert low and all(contract.score("regression", c.splits["sealed"][0] @ W, c.splits["sealed"][1]) > 0.999
                       for c in low)
    # heavy ridge shrinkage loses the low-energy directions (what the family is designed to expose)
    Wr = np.linalg.solve(X.T @ X + 1.0 * np.eye(X.shape[1]), X.T @ Y)
    assert np.mean([contract.score("regression", c.splits["sealed"][0] @ Wr, c.splits["sealed"][1])
                    for c in low]) < 0.5


def test_eb2_bounds():
    b = eb02_capacity
    assert b.linear_projection_r2_bound(100, 1000) == pytest.approx(0.1)
    accs = [b.fano_max_accuracy(bits, 1000, 10) for bits in (100, 1000, 2000, 3000, 4000)]
    assert all(a1 <= a2 + 1e-12 for a1, a2 in zip(accs, accs[1:]))
    assert b.fano_max_accuracy(1000 * np.log2(10) + 1, 1000, 10) == 1.0
    assert b.fano_max_accuracy(0, 1000, 10) == pytest.approx(0.1, abs=1e-6)
    assert b.cover_separable_prob(20, 10) == pytest.approx(0.5, abs=1e-9)     # N = 2D -> 1/2
    assert b.cover_separable_prob(5, 10) == 1.0
    ep = episode("E-B2")
    ref = contract.reference_scores(ep, "sealed")
    assert np.mean([v["bayes"] for v in ref.values()]) > 0.95          # lookup memory solves it
    assert np.mean([v["trivial"] for v in ref.values()]) < 0.3          # chance-level majority class


def test_eb5_ambiguity_levels():
    """Bayes (public information only) sits between trivial and oracle, and the gap to the oracle grows as the
    regime becomes less observable; the indistinguishable control equals the prior-mixture predictor."""
    gaps = {}
    for lv in eb05_context_conflict.LEVELS:
        ep = FAMILIES["E-B5"].make({**SMALL["E-B5"], "level": lv}, 4)
        ref = contract.reference_scores(ep, "sealed")
        o = np.mean([v["oracle"] for v in ref.values()])
        b = np.mean([v["bayes"] for v in ref.values()])
        t = np.mean([v["trivial"] for v in ref.values()])
        assert b <= o + 1e-9 and b >= t - 0.05, lv
        gaps[lv] = o - b
    assert gaps["observable"] < 1e-6
    assert gaps["indistinguishable"] > 0.4
    assert gaps["missing"] > gaps["noisy"]


def test_eb6_revision_fields():
    ep = episode("E-B6")
    sched = ep.private["schedule"]
    assert len(ep.boundaries) == len(sched) - 1
    for p, c in enumerate(ep.capabilities):
        assert c.valid_until == c.learned_at
        assert c.private["regime"] == sched[p]
        assert c.private["recurrence"] == (sched.index(sched[p]) != p)
    assert ep.protocol["prequential"] is True


def test_eb7_initial_map_cannot_represent_phase2():
    ep = FAMILIES["E-B7"].make({}, 0)
    assert ep.public_info["initial_feature_map"]["kind"] == "affine"
    assert ep.private["f0_ceiling_phase1_mean"] > 0.9
    assert ep.private["f0_ceiling_phase2_mean"] < 0.6
    ref = contract.reference_scores(ep, "sealed")
    assert np.mean([v["oracle"] for k, v in ref.items() if k.startswith("phase2")]) > 0.95
    # history_mode="zero": the new relationship is exactly zero on every phase-1 training input
    X1 = np.concatenate([e["x"] for e in ep.train_events[:ep.boundaries[ep.config["n_phase1"] - 1]]])
    assert np.abs(X1).max() <= ep.config["r1"] + 1e-12


def test_eb8_horizon_types_and_fresh_tasks():
    ep = FAMILIES["E-B8"].make({"n_shifts": 400, "n_eval": 8}, 1)
    types = set(ep.private["task_type"])
    assert {"repeat", "delayed", "novel", "new_mech"} <= types
    for f in ep.protocol["fresh_tasks"]:
        s, e = f["events"]
        assert 0 <= s < e <= len(ep.train_events)
    assert len(ep.capabilities) <= 400


def test_eb10_levels_and_control_stream():
    dims = {}
    for L in eb10_continual_rl.LEVELS:
        ep = episode("E-B10", level=L)
        dims[L] = ep.in_dim
        assert ep.protocol["interactive"]["env_steps_per_task"] > 0
        cs = eb10_continual_rl.control_stream(ep)
        assert len(cs.tasks) == ep.config["ctrl_tasks"] and cs.unseen
        assert all(len(t.ctx) == cs.family.context_dim("codes") or cs.context in ("ids", "none") for t in cs.tasks)
    n, m, M, cd = 6, 2, FAMILIES["E-B10"].DEFAULTS["n_mech"], 3
    assert dims == {1: n + m + n * M, 2: n + m + (n + m), 3: n + m + n * cd, 4: n + m + n * cd + (n + m),
                    5: n + m + 2 * (n + m)}


def test_eb11_eb12_protocols():
    e11 = episode("E-B11")
    r = e11.protocol["restart"]
    assert r["restart_at"] == sorted(r["restart_at"]) and r["restart_at"][-1] == len(e11.train_events) - 1
    assert r["retrieval"].startswith("disabled")
    e12 = episode("E-B12")
    m = e12.protocol["memory"]
    assert m["budgets_bytes"] == sorted(m["budgets_bytes"]) and "optimizer_state" in m["accounted"]
    assert e11.family == "E-B11" and e12.family == "E-B12"


def test_evalx_evaluator_consumes_bench_episode():
    """Integration: the independent evaluator (clr.evalx, v1.2) runs a bench episode end to end in a separate learner
    process without failures (skipped when evalx is unavailable)."""
    ev_mod = pytest.importorskip("clr.evalx.evaluator")
    ep = FAMILIES["E-B4"].make(dict(n_tasks=6, n_pool_assignments=4, n_eval=24, n_novel=1), 7)
    ev = ev_mod.Evaluator(ep, ev_mod.LearnerSpec("clr.evalx.learners:build",
                                                 {"key": "analytic", "width": 64, "lam": 1.0}),
                          ev_mod.EvalConfig(isolation="process", persistence=("final",), fresh_reference=False,
                                            canaries_per_row=4, single_per_cap=2), eval_seed=1)
    res = ev.run()
    assert not res.get("failures")
    assert "R" in res
