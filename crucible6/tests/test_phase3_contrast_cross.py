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
            if isinstance(x, (dict, list)) or isinstance(y, (dict, list)):
                if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True):
                    bad.append(f"{k}.{f}: structured values differ")
                continue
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
                              lam=PR.LAMBDA_PRINTED, rule="r2")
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
    mine = CT.evaluate_family(_y(case, fx), case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"],
                              rule="r2")
    for k, e in case["expected"].items():
        for f, v in e.items():
            if f in AUC_FIELDS:
                assert abs(mine[k][f] - v) < 1e-6, (k, f, mine[k][f], v)
            else:
                assert mine[k][f] == v, (k, f, mine[k][f], v)



# ------------------------------------------------------------------------------------------------ D6-109 (fixtures v3)
STAT_COMMIT_V3 = "801785793"            # origin/c6/stat-1: evaluate_family = the final rule (API v3; D6-108 + D6-109)
FLAGS_V3 = ("verdict", "floor", "learns_cam", "learns_x", "S")


@pytest.fixture(scope="module")
def stat_v3(tmp_path_factory):
    """(WS-STAT's v3 module, its v3 fixtures): in-tree when merged (api_version v3), else from STAT_COMMIT_V3."""
    tree_fx = C6 / "tests" / "data" / "statval_p3_contrast_fixtures.json.gz"
    if tree_fx.exists():
        fx = json.loads(gzip.decompress(tree_fx.read_bytes()))
        if str(fx.get("api_version", "")).endswith("/v3"):
            yield importlib.import_module("crucible6.statval.p3_contrast"), fx, "in-tree"
            return
    files = {}
    for name in ("p3_contrast", "p4_rule"):          # p3_contrast.evaluate_family imports p4_rule (and vice versa)
        r = subprocess.run(["git", "-C", str(C6), "show", f"{STAT_COMMIT_V3}:crucible6/src/crucible6/statval/"
                            f"{name}.py"], capture_output=True)
        files[name] = r
    q = subprocess.run(["git", "-C", str(C6), "show", f"{STAT_COMMIT_V3}:{STAT_FIXTURE}"], capture_output=True)
    if q.returncode or any(r.returncode for r in files.values()):
        pytest.skip(f"WS-STAT's v3 module / fixtures are neither in-tree nor at {STAT_COMMIT_V3}")
    d = tmp_path_factory.mktemp("stat_v3")
    import crucible6.statval as SV
    mods = {}
    for name, r in files.items():                    # registered under their own names for the module's lifetime
        (d / f"{name}.py").write_bytes(r.stdout)
        spec = importlib.util.spec_from_file_location(f"crucible6.statval.{name}", d / f"{name}.py")
        mods[name] = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mods[name]
        setattr(SV, name, mods[name])
    for name in ("p3_contrast", "p4_rule"):
        mods[name].__spec__.loader.exec_module(mods[name])
    yield mods["p3_contrast"], json.loads(gzip.decompress(q.stdout)), STAT_COMMIT_V3
    for name in mods:
        sys.modules.pop(f"crucible6.statval.{name}", None)
        if hasattr(SV, name):
            delattr(SV, name)


def _as_v3(mine: dict) -> dict:
    """This build's records (contrast.evaluate_family, rule d6-109) in the fixture's field names."""
    out = {}
    for k, r in mine.items():
        ps = r["per_seed"]
        v = {"S": len(ps["cam"]["auc"]["per_seed"]), "d": r["auc:est"], "ci_lo": r["agreement_lo"],
             "ci_hi": r["agreement_hi"], "p_dir": r["p_two"], "p_dir_holm": r["p_two_holm"],
             "auc:p_tost": r["auc:p_tost"], "p_nd": r["p_nd"], "p_nd_holm": r["p_nd_holm"], "floor": r["floor"],
             "learns_cam": r["learns_cam"], "learns_x": r["learns_x"], "verdict": r["verdict"],
             "cam_seed_sd": ps["cam"]["auc"]["sd"], "x_seed_sd": ps["x"]["auc"]["sd"]}
        for i in range(1, 5):
            v[f"k{i}:d"] = r[f"k{i}:est"]
            v[f"k{i}:p_tost"] = r[f"k{i}:p_tost"]
        out[k] = v
    return out


def _compare_v3(mine: dict, theirs: dict) -> list:
    bad = []
    for k in sorted(set(mine) | set(theirs)):
        if k not in mine or k not in theirs:
            bad.append(f"{k}: present on one side only")
            continue
        for f, y in theirs[k].items():
            if f == "m_star":
                continue
            if f not in mine[k]:
                bad.append(f"{k}.{f}: no P3B field")
                continue
            x = mine[k][f]
            if f in FLAGS_V3 or f.startswith("p_") or f.endswith("p_tost"):
                if x != y:
                    bad.append(f"{k}.{f}: P3B {x!r} vs STAT {y!r} (exact)")
            elif not (x == y or abs(float(x) - float(y)) <= 1e-9):
                bad.append(f"{k}.{f}: P3B {x!r} vs STAT {y!r} (> 1e-9)")
    return bad


def test_v3_fixture_file_is_the_agreed_api(stat_v3):
    _, fx, _ = stat_v3
    assert fx["api_version"] == "statval-p3-contrast/v3" and len(fx["cases"]) == 8
    assert {e["verdict"] for c in fx["cases"] for e in c["expected"].values()} >= {
        "NOT_ANSWERED", "FASTER", "SLOWER", "INCONCLUSIVE", "NO_DIFFERENT", "FASTER_WITHIN", "SLOWER_WITHIN"}


@pytest.mark.parametrize("i", range(8))
def test_d6_109_rule_against_statval_fixtures_v3(stat_v3, i):
    """The final rule (D6-109) against WS-STAT's v3 fixtures and module (S = 6 and S = 5): verdicts, flags, S and
    every p-value EXACTLY (counts over C(2S, S) and 2^S); estimates, agreement-interval bounds and spreads within 1e-9."""
    mod, fx, origin = stat_v3
    case = fx["cases"][i]
    y = _y(case, fx)
    mine = _as_v3(CT.evaluate_family(y, case["m_star"], rule="d6-109"))
    bad = _compare_v3(mine, case["expected"])
    assert not bad, f"[{case['name']}] P3B vs STAT v3 fixture ({origin}):\n" + "\n".join(bad)
    live = mod.evaluate_family(y, case["m_star"])
    bad2 = _compare_v3(mine, live)
    assert not bad2, f"[{case['name']}] P3B vs STAT v3 module ({origin}):\n" + "\n".join(bad2)
