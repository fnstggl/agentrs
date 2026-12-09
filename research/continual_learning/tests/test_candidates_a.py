"""IMPL-A tests: VCEN V0+/V1 (clr.candidates.vcen) and REX-0/REX-C (clr.candidates.rex).

Covered for each learner: determinism, save -> load in a FRESH process (bitwise at reload and after continued
training), no use of task ids / boundaries (task_id and end_task leave the state digest unchanged), state_dict
completeness (a reloaded learner continues bit-identically), plus component tests (NIG log marginal vs brute force,
exact-mode order invariance, low-energy recovery, routability logging, integrity manifest vs evaluator recomputation;
REX budget rule, held-out validation slice, LOO formula, retraction, destructive-candidate gate, byte budget, REX-C
spawn / re-activation / no false spawn) and one end-to-end clr.evalx run per package.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from clr.candidates.rex import budget_rule, build_rex0, build_rexc
from clr.candidates.rex.readout import Readout, weighted_loo
from clr.candidates.vcen import build_v0p, build_v0p_schema, build_v1, build_v1_schema
from clr.candidates.vcen.schema import parse_layout
from clr.candidates.vcen.substrate import lam_vector, log_marginal
from clr.verify import load_state, save_state, tree_digest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


# =====================================================================================================================
# helpers
# =====================================================================================================================
def regime_stream(seed=0, d=3, k=1, regimes="AB", n_ev=24, b=8, noise=0.02):
    """Events of a piecewise-stationary regression stream: regime r has its own random tanh map of x ~ N(0, I)."""
    rng = np.random.default_rng(seed)
    maps = {r: (rng.standard_normal((d, 6)), rng.standard_normal((6, k))) for r in sorted(set(regimes))}
    evs = []
    for r in regimes:
        W1, W2 = maps[r]
        for _ in range(n_ev):
            x = rng.standard_normal((b, d))
            y = np.tanh(x @ W1) @ W2 + noise * rng.standard_normal((b, k))
            evs.append((x, y))
    return evs, maps


def spec(d, k, kind="regression"):
    return {"in_dim": d, "out_dim": k, "kind": kind}


def run(L, evs):
    for x, y in evs:
        L.observe(x, y)
    return L


VCEN_SMALL = dict(D_rf=16, b0=1e-2)
REX_SMALL = dict(H=8, M=200, commit_every=10, steps=1)


def fresh_process_check(tmp_path, factory: str, kw: dict, d: int, k: int, evs_a, evs_b, xq):
    """Train on evs_a, save; a FRESH interpreter loads, predicts, continues on evs_b, predicts; compare bitwise with
    the in-process learner."""
    mod, fn = factory.split(":")
    import importlib
    L = getattr(importlib.import_module(mod), fn)(spec(d, k), seed=5, **kw)
    run(L, evs_a)
    p = str(tmp_path / "state.npz")
    save_state(L.state_dict(), p)
    np.save(tmp_path / "xq.npy", xq)
    np.save(tmp_path / "xb.npy", np.stack([e[0] for e in evs_b]))
    np.save(tmp_path / "yb.npy", np.stack([e[1] for e in evs_b]))
    p0 = L.predict(xq)
    run(L, evs_b)
    p1 = L.predict(xq)
    script = f"""
import json, numpy as np, importlib
from clr.verify import load_state
f = getattr(importlib.import_module({mod!r}), {fn!r})
L = f({json.dumps(spec(d, k))}, seed=5, **json.loads({json.dumps(json.dumps(kw))}))
L.load_state_dict(load_state({p!r}))
xq = np.load({str(tmp_path / 'xq.npy')!r})
np.save({str(tmp_path / 'q0.npy')!r}, L.predict(xq))
for x, y in zip(np.load({str(tmp_path / 'xb.npy')!r}), np.load({str(tmp_path / 'yb.npy')!r})):
    L.observe(x, y)
np.save({str(tmp_path / 'q1.npy')!r}, L.predict(xq))
"""
    env = dict(os.environ, PYTHONPATH=SRC, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    q0, q1 = np.load(tmp_path / "q0.npy"), np.load(tmp_path / "q1.npy")
    assert np.array_equal(q0.view(np.uint64), p0.view(np.uint64)), "reload not bitwise"
    assert np.array_equal(q1.view(np.uint64), p1.view(np.uint64)), "continued training not bitwise after reload"


# =====================================================================================================================
# VCEN
# =====================================================================================================================
def test_vcen_schema_parses_every_bench_layout():
    cases = {"[x(4), e(6)]": 10, "[x(5), e(64)]": 69, "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]": 21,
             "[s(6), a(2), ctx(18)]": 26}
    for lay, d in cases.items():
        sc = parse_layout(lay, d)
        cols = sum(b - a for a, b in sc.mech) + sum(b - a for a, b in sc.slot_x) + \
            sum(b - a for a, b in sc.slot_cue) + (0 if sc.e is None else sc.e[1] - sc.e[0]) + \
            (0 if sc.cue is None else sc.cue[1] - sc.cue[0])
        assert cols == d and sc.declared
    with pytest.raises(ValueError):
        parse_layout("[x(4), e(6)]", 11)


def test_vcen_main_factories_refuse_layout():
    with pytest.raises(ValueError):
        build_v1(spec(10, 1), layout="[x(4), e(6)]")
    with pytest.raises(ValueError):
        build_v0p(spec(10, 1), layout="[x(4), e(6)]")
    L = build_v1_schema(spec(10, 1), layout="[x(4), e(6)]", D_rf=8, D_rf_tensor=4)
    assert "schema" in L.name and "schema-free" not in L.name
    assert build_v0p_schema(spec(21, 3), layout="[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]", D_rf=8).slots


def test_nig_log_marginal_matches_brute_force_student_t():
    from scipy import stats as sst
    rng = np.random.default_rng(0)
    n, D = 12, 5
    Z = rng.standard_normal((n, D))
    y = Z @ rng.standard_normal(D) + 0.3 * rng.standard_normal(n)
    sl = [slice(0, 2), slice(2, 5)]
    lam = lam_vector(sl, [0.5, 3.0])
    a0, b0 = 1.5, 0.7
    lm, _ = log_marginal(Z.T @ Z, (Z.T @ y)[:, None], np.array([y @ y]), float(n), lam, a0, b0)
    cov = (b0 / a0) * (np.eye(n) + Z @ np.diag(1.0 / lam) @ Z.T)
    ref = sst.multivariate_t(loc=np.zeros(n), shape=cov, df=2 * a0).logpdf(y)
    assert abs(lm - ref) <= 1e-9 * max(1.0, abs(ref))


def test_vcen_v0p_recovers_low_energy_direction():
    """E-B1-like: noise-free linear map; one input column has variance 1e-6 (late, low-energy). Evidence-optimal
    per-family priors (b0 small, ADV-MATH O7) recover it; a fixed lam = 1 ridge would not."""
    rng = np.random.default_rng(1)
    d = 6
    Wt = rng.standard_normal((d, 1))
    L = build_v0p(spec(d, 1), seed=0, D_rf=8, b0=1e-9)
    for t in range(12):
        x = rng.standard_normal((16, d))
        x[:, -1] *= 1e-3
        L.observe(x, x @ Wt)
    probe = np.zeros((1, d))
    probe[0, -1] = 1.0
    assert abs(float(L.predict(probe)[0, 0]) - float(Wt[-1, 0])) < 1e-3 * max(1.0, abs(float(Wt[-1, 0])))
    lam = L.slots[0]["version"].lam_f
    assert lam[0] <= 1e-6                                   # affine family: evidence drives lambda toward the floor


def test_vcen_exact_mode_order_invariant_bitwise():
    rng = np.random.default_rng(2)
    evs = [(rng.standard_normal((6, 3)), rng.standard_normal((6, 1))) for _ in range(5)]
    kw = dict(D_rf=6, b0=1e-2, accumulation="exact", prior_growth=1.0)
    A = run(build_v0p(spec(3, 1), seed=1, **kw), evs)
    B = run(build_v0p(spec(3, 1), seed=1, **kw), evs[::-1])
    va, vb = A.slots[0]["version"], B.slots[0]["version"]
    assert np.array_equal(va.ev.S.view(np.uint64), vb.ev.S.view(np.uint64))
    assert va.lam_f == vb.lam_f
    xq = rng.standard_normal((7, 3))
    assert np.array_equal(A.predict(xq).view(np.uint64), B.predict(xq).view(np.uint64))
    # canonical predictions are batch invariant bitwise
    pa = A.predict(xq)
    ps = np.concatenate([A.predict(xq[i:i + 1]) for i in range(len(xq))])
    assert np.array_equal(pa.view(np.uint64), ps.view(np.uint64))


def test_vcen_determinism_and_no_task_ids():
    evs, _ = regime_stream(0, regimes="AB")
    xq = np.random.default_rng(9).standard_normal((20, 3))
    A = run(build_v1(spec(3, 1), seed=3, **VCEN_SMALL), evs)
    B = build_v1(spec(3, 1), seed=3, **VCEN_SMALL)
    for i, (x, y) in enumerate(evs):
        B.observe(x, y, task_id=i // 24)                    # a granted task id must be ignored
        B.end_task(i // 24)                                 # and so must boundaries
    assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())
    assert np.array_equal(A.predict(xq), B.predict(xq))
    d0 = tree_digest(A.state_dict())
    A.predict(xq)
    A.integrity_manifest()
    A.diagnostics()
    assert tree_digest(A.state_dict()) == d0                # inference never mutates the state


def test_vcen_v1_versions_regimes_in_stream_mode_and_not_on_stationary():
    evs, _ = regime_stream(4, regimes="ABAB", n_ev=30, b=16, d=2)
    L = run(build_v1(spec(2, 1), seed=0, query_mode="stream", D_rf=32, b0=1e-2), evs)
    e = L.slots[0]["engine"]
    assert 2 <= e.K() <= 3, e.decisions
    assert e.decisions["recurrence"] >= 1
    stat, _ = regime_stream(5, regimes="AAAA", n_ev=30, b=16, d=2)
    L2 = run(build_v1(spec(2, 1), seed=0, query_mode="stream", D_rf=32, b0=1e-2), stat)
    assert L2.slots[0]["engine"].K() == 1, L2.slots[0]["engine"].decisions
    for r in e.route_log:                                   # every routability decision is logged as a heuristic
        assert r["rule"].startswith("HYP") and "routable" in r


def test_vcen_fresh_process_save_load_v1(tmp_path):
    evs, _ = regime_stream(6, regimes="ABA", n_ev=12)
    xq = np.random.default_rng(1).standard_normal((15, 3))
    fresh_process_check(tmp_path, "clr.candidates.vcen:build_v1", dict(VCEN_SMALL, query_mode="stream"), 3, 1,
                        evs[:20], evs[20:], xq)


def test_vcen_fresh_process_save_load_v0p(tmp_path):
    evs, _ = regime_stream(7, regimes="AB", n_ev=10, k=2)
    xq = np.random.default_rng(2).standard_normal((15, 3))
    fresh_process_check(tmp_path, "clr.candidates.vcen:build_v0p", VCEN_SMALL, 3, 2, evs[:8], evs[8:], xq)


def test_vcen_state_dict_complete_and_load_refuses_other_config():
    evs, _ = regime_stream(8, regimes="AB", n_ev=10)
    A = run(build_v1(spec(3, 1), seed=2, **VCEN_SMALL), evs[:12])
    sd = A.state_dict()
    B = build_v1(spec(3, 1), seed=2, **VCEN_SMALL)
    B.load_state_dict(sd)
    assert tree_digest(B.state_dict()) == tree_digest(sd)
    run(A, evs[12:])
    run(B, evs[12:])
    assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())
    with pytest.raises(ValueError):
        build_v1(spec(3, 1), seed=2, D_rf=8).load_state_dict(sd)


def test_vcen_integrity_manifest_matches_evaluator_recomputation(tmp_path):
    from clr.verify import _digest_lines, _leaf_digest, _select, flatten_tree
    evs, _ = regime_stream(4, regimes="ABAB", n_ev=30, b=16, d=2)
    L = run(build_v1(spec(2, 1), seed=0, query_mode="stream", D_rf=32, b0=1e-2), evs)
    man = L.integrity_manifest()
    assert any(u["name"].startswith("slot0.uid") for u in man["protected"])       # sealed snapshots exist
    p = str(tmp_path / "s.npz")
    save_state(L.state_dict(), p)
    flat = flatten_tree(load_state(p))
    for u in man["protected"]:
        sel = _select(flat, u["keys"])
        assert _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}) == u["digest"]
    v = L.slots[0]["engine"].mods[0]
    v.snapshots[0]["W"][0, 0] = np.nextafter(v.snapshots[0]["W"][0, 0], np.inf)    # 1-ulp tamper
    man2 = L.integrity_manifest()
    d1 = {u["name"]: u["digest"] for u in man["protected"]}
    d2 = {u["name"]: u["digest"] for u in man2["protected"]}
    assert d1["slot0.uid0.snap0"] != d2["slot0.uid0.snap0"]


# =====================================================================================================================
# REX
# =====================================================================================================================
def test_rex_budget_rule_keeps_skip_and_monotone_kmax():
    prev = 0
    for B in [int(2 ** (e / 4)) for e in range(56, 92)]:            # ~16 KiB .. ~8 MiB
        r = budget_rule(21, 3, B, "rexc")
        if r is None:
            continue
        assert r["skip"] is True
        assert r["K_max"] >= prev
        prev = r["K_max"]
        assert r["M"] >= 32
    for B in (96 * 1024, 128 * 1024):                                 # ADV-EMP O3(a): E-B1 dims keep the skip
        r1 = budget_rule(64, 3, B, "rex0")
        assert r1 is not None and r1["skip"]


def test_rex_loo_formula_and_retraction():
    rng = np.random.default_rng(0)
    Z, T, w = rng.standard_normal((30, 6)), rng.standard_normal((30, 2)), rng.uniform(0.5, 2.0, 30)
    lam = np.full(6, 0.3)
    A, B = (Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ T
    loo = weighted_loo(Z[:5], T[:5], w[:5], A, B, lam)
    for i in range(5):
        m = np.arange(30) != i
        Ai, Bi = (Z[m] * w[m, None]).T @ Z[m], (Z[m] * w[m, None]).T @ T[m]
        Wi = np.linalg.solve(Ai + np.diag(lam), Bi)
        assert abs(float(np.mean((Z[i] @ Wi - T[i]) ** 2)) - loo[i]) <= 1e-10
    R = Readout(6, 2, lam)
    R.add(Z, T)
    A0 = R.A.copy()
    R.add(Z[:7], T[:7])
    R.add(Z[:7], T[:7], sign=-1.0)
    assert np.max(np.abs(R.A - A0)) <= 1e-12 * max(1.0, np.abs(A0).max())


def test_rex_validation_slice_never_in_gradient_steps():
    rng = np.random.default_rng(3)
    L = build_rex0(spec(3, 1), seed=0, **REX_SMALL)
    seen = []
    orig = L.work.forward

    def spy(x, collect=False):
        seen.append(x.detach().numpy()[:, 0].copy())
        return orig(x, collect)
    L.work.forward = spy
    row = 0
    for _ in range(40):
        x = rng.standard_normal((8, 3)).astype(np.float32)
        x[:, 0] = np.arange(row, row + 8)                             # column 0 = arrival index
        row += 8
        L.observe(x, rng.standard_normal((8, 1)))
    trained = np.concatenate(seen)
    assert len(trained) > 0 and not np.any(np.mod(np.round(trained), 5) == 0)


def test_rex_determinism_no_task_ids_and_byte_budget(tmp_path):
    evs, _ = regime_stream(1, regimes="ABAB", n_ev=20, b=16)
    xq = np.random.default_rng(3).standard_normal((10, 3))
    from clr.candidates.rex import build_rex0_design, build_rexc_design
    for build in (build_rex0, build_rexc, build_rex0_design, build_rexc_design):
        A = run(build(spec(3, 1), seed=4, budget_bytes=96 * 1024, commit_every=10), evs)
        B = build(spec(3, 1), seed=4, budget_bytes=96 * 1024, commit_every=10)
        for i, (x, y) in enumerate(evs):
            B.observe(x, y, task_id=i // 20)
            B.end_task(i // 20)
        assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())
        assert np.array_equal(A.predict(xq), B.predict(xq))
        d0 = tree_digest(A.state_dict())
        A.predict(xq), A.integrity_manifest(), A.diagnostics(), A.resources()
        assert tree_digest(A.state_dict()) == d0
        p = str(tmp_path / f"{build.__name__}.npz")
        save_state(A.state_dict(), p)
        assert os.path.getsize(p) <= 96 * 1024, os.path.getsize(p)


def test_rex_gate_rejects_destructive_candidates():
    """Negative control: a candidate whose last hidden layer is dead (phi = 0) loses the nonlinear features; both the
    repaired and the design gate must reject it; gate 'off' accepts it."""
    import torch
    evs, _ = regime_stream(2, regimes="A", n_ev=40, b=16, noise=0.01)
    for gate in ("repaired", "design", "off"):
        for t in range(3):
            L = run(build_rex0(spec(3, 1), seed=t, H=16, psi=False, M=400, commit_every=0, steps=2, gate=gate), evs)
            before = L.version
            with torch.no_grad():
                L.work.layers[1].bias.fill_(-1e6)
            L._try_commit()
            if gate == "off":
                assert L.version == before + 1
            else:
                assert L.version == before and L.gate_tail[-1]["accept"] is False, L.gate_tail[-1]


def test_rexc_spawns_reactivates_and_does_not_spawn_on_stationary():
    evs, _ = regime_stream(4, regimes="ABAB", n_ev=30, b=16, d=2)
    L = run(build_rexc(spec(2, 1), seed=0, H=16, M=1200, K_max=4, commit_every=0), evs)
    assert L.log["spawns"] >= 1 and L.log["reactivations"] >= 1, L.log
    assert len(L.ctx) <= 3
    stat, _ = regime_stream(5, regimes="AAAA", n_ev=30, b=16, d=2)
    L2 = run(build_rexc(spec(2, 1), seed=0, H=16, M=1200, K_max=4, commit_every=0), stat)
    assert L2.log["spawns"] == 0, L2.log


def test_rexc_kmax_refuse_never_overwrites_a_readout():
    """K_max = 2 and three regimes (E-B6 ABC, dev seed 0): under the repaired policy the third regime is refused —
    its detection-delay events are retracted and from the refusal on it is absorbed by NO readout (both readouts stay
    bit-identical); the design policy merge-evicts instead (logged as an irreversible loss)."""
    from clr.bench import make
    from clr.candidates.rex import build_rexc_design
    ep = make("E-B6", {"schedule": "ABC", "phase_len": 960}, 0)
    evs = [(e["x"], e["y"]) for e in ep.train_events]
    L = build_rexc(spec(ep.in_dim, ep.out_dim), seed=0, H=16, M=1500, K_max=2, commit_every=0)
    snap = None
    for x, y in evs:
        L.observe(x, y)
        if snap is None and L.log["over_capacity_refusals"]:
            snap = [r.W.copy() for r in L.ctx]
    assert snap is not None and L.log["unabsorbed_events"] >= 1, L.log
    assert L.log["merge_evictions"] == 0 and len(L.ctx) == 2
    assert all(np.array_equal(a, r.W) for a, r in zip(snap, L.ctx))
    D = run(build_rexc_design(spec(ep.in_dim, ep.out_dim), seed=0, H=16, M=1500, K_max=2, commit_every=0), evs)
    assert D.log["merge_evictions"] >= 1 and D.log["merge_evictions"] == D.log["irreversible_losses"]


def test_rex_fresh_process_save_load(tmp_path):
    evs, _ = regime_stream(9, regimes="ABA", n_ev=14, b=16)
    xq = np.random.default_rng(4).standard_normal((12, 3))
    fresh_process_check(tmp_path, "clr.candidates.rex:build_rexc", dict(H=16, M=300, K_max=3, commit_every=10),
                        3, 1, evs[:25], evs[25:], xq)


def test_rex_state_dict_complete():
    evs, _ = regime_stream(3, regimes="AB", n_ev=20, b=16)
    A = run(build_rexc(spec(3, 1), seed=1, H=8, M=150, K_max=3, commit_every=7), evs[:23])
    B = build_rexc(spec(3, 1), seed=1, H=8, M=150, K_max=3, commit_every=7)
    B.load_state_dict(A.state_dict())
    run(A, evs[23:])
    run(B, evs[23:])
    assert tree_digest(A.state_dict()) == tree_digest(B.state_dict())


# =====================================================================================================================
# end to end through the independent evaluator (separate learner process, persistence kill/restart)
# =====================================================================================================================
@pytest.mark.parametrize("factory,kw", [("clr.candidates.vcen:build_v1", {"D_rf": 16, "b0": 0.01}),
                                        ("clr.candidates.rex:build_rex0", {"H": 8, "M": 200, "commit_every": 10})])
def test_evalx_end_to_end(factory, kw):
    from clr.evalx.episodes import stream_episode
    from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
    ep = stream_episode(0, "mechanism_regression", {"n_tasks": 3, "in_dim": 4, "n_train": 48}, batch_size=16)
    cfg = EvalConfig(setting="task_free", single_per_cap=4, canaries_per_row=8, persistence=("final",),
                     fresh_reference=False, curve_points=2)
    rec = Evaluator(ep, LearnerSpec(factory, kw), cfg, eval_seed=0).run()
    assert not rec["failures"], rec["failures"]
    pers = rec["persistence"]
    assert pers and all(p["digest_equal"] and p["outputs"]["bitwise_all"] for p in pers), pers
    assert np.all(np.isfinite(rec["R"]["sealed"][-1]))
