"""Cross-implementation test of the Phase 3 primary-contrast decision (draft 1.4.2-1.4.4; the lead's instruction,
2026-12-09). Two independent transcriptions of the draft text must agree on WS-STAT's shared fixtures:
* WS-P3B: experiments/discovery/phase3/contrast.py (`evaluate_family`, written from the draft, not from STAT's code);
* WS-STAT: crucible6.statval.p3_contrast.evaluate_family (origin/c6/stat-1 at STAT_COMMIT until it is merged).
Comparison policy (the fixture file's, with the lead's clarification): verdict, floor, learns_*, *_pass and seed
counts exactly; p-values within 5 / (B + 1) (exact agreement expected under the tie ruling, and reported);
estimates and CI bounds within 1e-9. Decisions on CIs are strict in both. Both implementations follow the lead's
tie ruling (fsum over checkpoints ascending; ties within 1e-12 inclusive).

Before the merge, STAT's module and fixture are read from the pinned commit with `git show` (skipped when the
commit is not in the local object store). A disagreement is never resolved by aligning one side to the other: the
failure lists the differing fields."""
from __future__ import annotations

import gzip
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))

import contrast as CT  # noqa: E402

STAT_COMMIT = "e43ed56cc"               # origin/c6/stat-1, the lead's cross-test target (tie ruling applied)
STAT_MODULE = "crucible6/src/crucible6/statval/p3_contrast.py"
STAT_FIXTURE = "crucible6/tests/data/statval_p3_contrast_fixtures.json.gz"
EXACT = ("verdict", "floor", "learns_cam", "learns_x", "directional_pass", "nd_pass", "seeds_cam_above",
         "seeds_x_above")


def _git_show(rel: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(C6), "show", f"{STAT_COMMIT}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


@pytest.fixture(scope="module")
def stat(tmp_path_factory):
    """(WS-STAT's module, its fixture dict): in-tree when merged, else from the pinned commit."""
    tree_mod = C6 / STAT_MODULE.split("crucible6/", 1)[1]
    tree_fx = C6 / STAT_FIXTURE.split("crucible6/", 1)[1]
    if tree_mod.exists() and tree_fx.exists():
        mod = importlib.import_module("crucible6.statval.p3_contrast")
        fx = json.loads(gzip.decompress(tree_fx.read_bytes()))
        return mod, fx, "in-tree"
    src, raw = _git_show(STAT_MODULE), _git_show(STAT_FIXTURE)
    if src is None or raw is None:
        pytest.skip(f"WS-STAT's module / fixture are neither in-tree nor at {STAT_COMMIT} (fetch origin/c6/stat-1)")
    d = tmp_path_factory.mktemp("stat")
    (d / "p3_contrast.py").write_bytes(src)
    import crucible6.statval                                           # its package (relative imports resolve)
    spec = importlib.util.spec_from_file_location(f"crucible6.statval.p3_contrast_{STAT_COMMIT}", d / "p3_contrast.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, json.loads(gzip.decompress(raw)), STAT_COMMIT


def _y(case, fx):
    return {t: {a: np.asarray(v, np.float64) / fx["scale"] for a, v in arms.items()}
            for t, arms in case["y_counts"].items()}


def _compare(mine: dict, theirs: dict, B: int) -> tuple:
    bad, exact_p = [], True
    ptol = 5.0 / (B + 1)
    for k in sorted(set(mine) | set(theirs)):
        if k not in mine or k not in theirs:
            bad.append(f"{k}: present on one side only")
            continue
        a, b = mine[k], theirs[k]
        for f in sorted(set(a) | set(b)):
            if f not in a or f not in b:
                bad.append(f"{k}.{f}: field on one side only (P3B {f in a}, STAT {f in b})")
                continue
            x, y = a[f], b[f]
            if f in EXACT:
                if x != y:
                    bad.append(f"{k}.{f}: P3B {x!r} vs STAT {y!r}")
            elif "p_" in f:
                if abs(float(x) - float(y)) > ptol:
                    bad.append(f"{k}.{f}: P3B {x!r} vs STAT {y!r} (> 5/(B+1))")
                exact_p &= float(x) == float(y)
            elif abs(float(x) - float(y)) > 1e-9:
                bad.append(f"{k}.{f}: P3B {x!r} vs STAT {y!r} (> 1e-9)")
    return bad, exact_p


def test_fixture_file_is_the_agreed_api(stat):
    _, fx, _ = stat
    assert fx["api"] == "crucible6.statval.p3_contrast.evaluate_family" and fx["suffix"] == ""
    assert fx["resamples"] == 10_000 and len(fx["cases"]) == 8
    verdicts = {e["verdict"] for c in fx["cases"] for e in c["expected"].values()}
    assert verdicts >= {"NOT_ANSWERED", "FASTER", "SLOWER", "INCONCLUSIVE", "NO_DIFFERENT", "FASTER_WITHIN",
                        "SLOWER_WITHIN"}


AUC_FIELDS = ("auc:est", "ci95_lo", "ci95_hi")        # the only fields lambda enters directly


@pytest.mark.parametrize("i", range(8))
def test_with_the_drafts_printed_lambda_the_two_transcriptions_agree_exactly(stat, i):
    """Same lambda (the vector printed in draft 1.4): every field agrees under the policy and every p-value exactly,
    against the fixture and against STAT's module run live."""
    import protocol as PR
    mod, fx, origin = stat
    case = fx["cases"][i]
    y = _y(case, fx)
    mine = CT.evaluate_family(y, case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"],
                              lam=PR.LAMBDA_PRINTED)
    bad, exact = _compare(mine, case["expected"], fx["resamples"])
    assert not bad, f"[{case['name']}] P3B vs STAT fixture ({origin}):\n" + "\n".join(bad)
    live = mod.evaluate_family(y, case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"])
    bad2, exact2 = _compare(mine, {k: {f: v for f, v in r.items() if f in mine.get(k, {})} for k, r in live.items()},
                            fx["resamples"])
    assert not bad2, f"[{case['name']}] P3B vs STAT module ({origin}):\n" + "\n".join(bad2)
    assert exact and exact2, f"[{case['name']}] p-values agree within 5/(B+1) but not exactly"
    for k in mine:                                       # and bit for bit, beyond the 1e-9 policy
        assert all(mine[k][f] == case["expected"][k][f] for f in mine[k]), k


@pytest.mark.parametrize("i", range(8))
def test_with_this_builds_exact_lambda_only_the_auc_estimates_move(stat, i):
    """THE DISAGREEMENT (reported, not aligned): this build reads draft 1.4's "lambda is the trapezoid rule on
    log10(n) over [log10 1e5, log10 3e6], normalised to sum 1" as the exact weights (0.161504, 0.338496, ...);
    WS-STAT uses the printed vector "lambda = (0.1615, 0.3385, 0.3385, 0.1615)". On every fixture the verdicts,
    the floor, the conditions, the seed counts, every p-value and every per-checkpoint number agree exactly; the AUC
    estimate and its CI move by at most 1e-6 (beyond the 1e-9 policy). The lead rules which lambda is registered."""
    mod, fx, _ = stat
    case = fx["cases"][i]
    mine = CT.evaluate_family(_y(case, fx), case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"])
    for k, e in case["expected"].items():
        for f, v in e.items():
            if f in AUC_FIELDS:
                assert abs(mine[k][f] - v) < 1e-6, (k, f, mine[k][f], v)
            else:
                assert mine[k][f] == v, (k, f, mine[k][f], v)
