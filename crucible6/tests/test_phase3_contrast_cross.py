"""Cross-implementation tests of the Phase 3 contrast decision: two independent transcriptions of the draft text must
agree on WS-STAT's shared fixtures (the lead's instruction, 2026-12-09):
* WS-P3B: experiments/discovery/phase3/contrast.py (`evaluate_family`, written from the draft, not from STAT's code);
* WS-STAT: crucible6.statval.p3_contrast.

PINNED (D6-111 R3; REV_PHASE3_FINAL A2): every WS-STAT module and fixture is read from a FIXED commit with
`git show`, whatever is in the tree (the merged tree's in-tree fixture is v3, and WS-STAT renamed v2), and loaded as a
private package `crucible6._statpin_<version>` so that versions never shadow one another or the in-tree module. Only
when a pinned commit is not in the local object store, the in-tree file of the same name is used if its api_version
and entry point match. The pins:
* v1 (e43ed56cc; `evaluate_family`, fixtures `statval_p3_contrast_fixtures.json.gz`): draft revision 2's bootstrap
  rule with the PRINTED lambda. This build's rule "r2" with LAMBDA_PRINTED must agree bit for bit.
* v2 (bcd7673bc; `evaluate_family_bootstrap_v2`, fixtures `statval_p3_contrast_fixtures_v2.json.gz`): the same rule
  with the EXACT trapezoid lambda (the lead's ruling). This build's rule "r2" with its default lambda must agree bit for
  bit. The r2 rule is not registered (D6-109 replaced it); these tests keep the D6-108 swappable component and the
  shared machinery (gains, fsum lambda, Holm, TOSTs, floor plumbing) checked against a second transcription.
* v3 (801785793; `evaluate_family`, fixtures `statval_p3_contrast_fixtures.json.gz` of that commit): the REGISTERED
  rule (D6-109): verdicts, flags, S and every p-value exactly; estimates and bounds within 1e-9; also re-run with the
  registered m* table (REV_PHASE3_FINAL A1 / draft 5.5).
A disagreement is never resolved by aligning one side to the other: the failure lists the differing fields."""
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
import protocol as PR  # noqa: E402

STAT = "crucible6/src/crucible6/statval"
DATA = "crucible6/tests/data"
PINS = {
    "v1": {"commit": "e43ed56cc", "fixture": "statval_p3_contrast_fixtures.json.gz",
           "api_version": "statval-p3-contrast/v1", "fn": "evaluate_family"},
    "v2": {"commit": "bcd7673bc", "fixture": "statval_p3_contrast_fixtures_v2.json.gz",
           "api_version": "statval-p3-contrast/v2", "fn": "evaluate_family_bootstrap_v2"},
    "v3": {"commit": "801785793", "fixture": "statval_p3_contrast_fixtures.json.gz",
           "api_version": "statval-p3-contrast/v3", "fn": "evaluate_family"},
}
EXACT = ("verdict", "floor", "learns_cam", "learns_x", "directional_pass", "nd_pass", "seeds_cam_above",
         "seeds_x_above")


def _git_show(commit: str, rel: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(C6), "show", f"{commit}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _pinned(tmp_path_factory, ver: str):
    """(WS-STAT's entry point of version `ver`, its fixture dict, origin, package name)."""
    import crucible6  # noqa: F401
    pin = PINS[ver]
    files = {n: _git_show(pin["commit"], f"{STAT}/{n}.py") for n in ("p3_contrast", "p4_rule")}
    raw = _git_show(pin["commit"], f"{DATA}/{pin['fixture']}")
    if files["p3_contrast"] is not None and raw is not None:
        pkg = f"crucible6._statpin_{ver}"
        d = tmp_path_factory.mktemp(f"statpin_{ver}") / "pkg"
        d.mkdir()
        (d / "__init__.py").write_text("")
        for n, b in files.items():
            if b is not None:
                (d / f"{n}.py").write_bytes(b)
        spec = importlib.util.spec_from_file_location(pkg, d / "__init__.py", submodule_search_locations=[str(d)])
        sys.modules[pkg] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[pkg])
        mod = importlib.import_module(f"{pkg}.p3_contrast")       # relative imports: ..evalx -> crucible6.evalx
        fx = json.loads(gzip.decompress(raw))
        assert fx["api_version"] == pin["api_version"], (ver, fx["api_version"])
        return getattr(mod, pin["fn"]), fx, pin["commit"], pkg
    tree_fx = C6 / "tests" / "data" / pin["fixture"]                  # a clone without the pinned commit
    if tree_fx.exists():
        fx = json.loads(gzip.decompress(tree_fx.read_bytes()))
        mod = importlib.import_module("crucible6.statval.p3_contrast")
        if fx.get("api_version") == pin["api_version"] and hasattr(mod, pin["fn"]):
            return getattr(mod, pin["fn"]), fx, "in-tree", None
    pytest.skip(f"WS-STAT {ver} is neither at {pin['commit']} nor in-tree (fetch origin/c6/stat-1)")


def _release(pkg):
    for name in [m for m in sys.modules if pkg and (m == pkg or m.startswith(pkg + "."))]:
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def stat_v1(tmp_path_factory):
    fn, fx, origin, pkg = _pinned(tmp_path_factory, "v1")
    yield fn, fx, origin
    _release(pkg)


@pytest.fixture(scope="module")
def stat_v2(tmp_path_factory):
    fn, fx, origin, pkg = _pinned(tmp_path_factory, "v2")
    yield fn, fx, origin
    _release(pkg)


@pytest.fixture(scope="module")
def stat_v3(tmp_path_factory):
    fn, fx, origin, pkg = _pinned(tmp_path_factory, "v3")
    yield fn, fx, origin
    _release(pkg)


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


@pytest.mark.parametrize("ver", ["v1", "v2"])
def test_r2_fixture_files_are_the_agreed_apis(request, ver):
    _, fx, _ = request.getfixturevalue(f"stat_{ver}")
    assert fx["api_version"] == PINS[ver]["api_version"] and fx["suffix"] == ""
    assert fx["resamples"] == 10_000 and len(fx["cases"]) == 8
    verdicts = {e["verdict"] for c in fx["cases"] for e in c["expected"].values()}
    assert verdicts >= {"NOT_ANSWERED", "FASTER", "SLOWER", "INCONCLUSIVE", "NO_DIFFERENT", "FASTER_WITHIN",
                        "SLOWER_WITHIN"}
    if ver == "v2":
        assert [float(x) for x in fx["lambda"]] == list(PR.LAMBDA)        # the exact weights, bit for bit


def _r2_case(stat, i, lam):
    fn, fx, origin = stat
    case = fx["cases"][i]
    y = _y(case, fx)
    mine = CT.evaluate_family(y, case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"], lam=lam, rule="r2")
    bad, exact = _compare(mine, case["expected"], fx["resamples"])
    assert not bad, f"[{case['name']}] P3B vs STAT fixture ({origin}):\n" + "\n".join(bad)
    live = fn(y, case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"])
    bad2, exact2 = _compare(mine, {k: {f: v for f, v in r.items() if f in mine.get(k, {})} for k, r in live.items()},
                            fx["resamples"])
    assert not bad2, f"[{case['name']}] P3B vs STAT module ({origin}):\n" + "\n".join(bad2)
    assert exact and exact2, f"[{case['name']}] p-values agree within 5/(B+1) but not exactly"
    for k in mine:                                       # and bit for bit, beyond the 1e-9 policy
        assert all(mine[k][f] == case["expected"][k][f] for f in mine[k]), k


@pytest.mark.parametrize("i", range(8))
def test_r2_with_the_printed_lambda_agrees_exactly_with_v1(stat_v1, i):
    """Rule r2 with the vector printed in draft revision 2 (WS-STAT v1, pinned at e43ed56cc): every field and every
    p-value agree bit for bit, against the fixture and against STAT's module run live."""
    _r2_case(stat_v1, i, PR.LAMBDA_PRINTED)


@pytest.mark.parametrize("i", range(8))
def test_r2_with_the_exact_lambda_agrees_exactly_with_v2(stat_v2, i):
    """Rule r2 with this build's default (exact) lambda against WS-STAT v2 (exact lambda; pinned at bcd7673bc,
    `evaluate_family_bootstrap_v2`): bit for bit. (Until the lead's lambda ruling, v1 was the only target and the
    AUC estimates moved by <= 1e-6 under the exact weights; v2 settles that disagreement.)"""
    _r2_case(stat_v2, i, None)


# ------------------------------------------------------------------------------------------------ D6-109 (fixtures v3)
FLAGS_V3 = ("verdict", "floor", "learns_cam", "learns_x", "S")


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
    fn, fx, origin = stat_v3
    case = fx["cases"][i]
    y = _y(case, fx)
    mine = _as_v3(CT.evaluate_family(y, case["m_star"], rule="d6-109"))
    bad = _compare_v3(mine, case["expected"])
    assert not bad, f"[{case['name']}] P3B vs STAT v3 fixture ({origin}):\n" + "\n".join(bad)
    bad2 = _compare_v3(mine, fn(y, case["m_star"]))
    assert not bad2, f"[{case['name']}] P3B vs STAT v3 module ({origin}):\n" + "\n".join(bad2)


@pytest.mark.parametrize("i", range(8))
def test_d6_109_rule_with_the_registered_m_star_against_statval_v3(stat_v3, i):
    """The same families with the REGISTERED per-type m* table (protocol.M_STAR_BY_TYPE) on both sides, against
    STAT's v3 module run live (REV_PHASE3_FINAL A1, draft 5.5)."""
    fn, fx, origin = stat_v3
    y = _y(fx["cases"][i], fx)
    mine = _as_v3(CT.evaluate_family(y, PR.M_STAR_BY_TYPE, rule="d6-109"))
    bad = _compare_v3(mine, fn(y, dict(PR.M_STAR_BY_TYPE)))
    assert not bad, f"[{fx['cases'][i]['name']}] P3B vs STAT v3 module, registered m* ({origin}):\n" + "\n".join(bad)
