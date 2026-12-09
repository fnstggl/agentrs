"""WS-REV2 (REV_PHASE3_FINAL): two cross-checks of the build's contrast (experiments/discovery/phase3/contrast.py,
rule d6-109) against WS-STAT's final rule (statval.p3_contrast.evaluate_family, API v3) that the committed cross-test
does not make:
(1) the 8 v3 fixture families re-run with the REGISTERED m* table (protocol.M_STAR_BY_TYPE) instead of the fixtures'
    own m* (draft 5.5 says the cross-test covers m*(S = 6));
(2) 300 new random F1 families (S = 6, W = 64; homogeneous and bimodal "click" seeds, the generators of
    click_family_sim.py) with the registered m*.
Compared exactly: verdict, floor, learns_cam / learns_x, p_dir, p_nd, every p_TOST and Holm p; within 1e-9: d,
agreement bounds, per-seed SDs.

usage: python cross_check_extra.py"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
sys.path.insert(0, str(C6 / "src"))
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))
sys.path.insert(0, str(HERE))
import contrast as CT  # noqa: E402
import protocol as PR  # noqa: E402
from crucible6.statval import p3_contrast as P3  # noqa: E402
import click_family_sim as CS  # noqa: E402

EXACT = ("verdict", "floor", "learns_cam", "learns_x", "S")


def mine_v3(y, ms):
    out = {}
    for k, r in CT.evaluate_family(y, ms, rule="d6-109").items():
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


def compare(a, b):
    bad = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            bad.append(f"{k}: one side only")
            continue
        for f, y in b[k].items():
            if f == "m_star" or f not in a[k]:
                continue
            x = a[k][f]
            if f in EXACT or f.startswith("p_") or f.endswith("p_tost"):
                if x != y:
                    bad.append(f"{k}.{f}: {x!r} vs {y!r}")
            elif not (x == y or abs(float(x) - float(y)) <= 1e-9):
                bad.append(f"{k}.{f}: {x!r} vs {y!r}")
    return bad


def main():
    ms = PR.M_STAR_BY_TYPE
    fx = json.loads(gzip.decompress((C6 / "tests" / "data" / "statval_p3_contrast_fixtures.json.gz").read_bytes()))
    assert fx["api_version"].endswith("/v3")
    res = {"fixtures_registered_mstar": {}, "random_families": {}}
    for case in fx["cases"]:
        y = {t: {a: np.asarray(v, np.float64) / fx["scale"] for a, v in arms.items()}
             for t, arms in case["y_counts"].items()}
        a, b = mine_v3(y, ms), P3.evaluate_family(y, ms)
        bad = compare(a, b)
        res["fixtures_registered_mstar"][case["name"]] = {"agree": not bad, "problems": bad[:5],
                                                          "verdicts": sorted({v["verdict"] for v in a.values()})}
    rs = np.random.default_rng(20261210)
    n_ok = n = 0
    verdicts = {}
    for i in range(300):
        cam_spec = ("h",) if i % 3 else ("click", 1 / 3, 3.0)
        x_spec = ("click", 1 / 3, 3.0) if i % 3 == 1 else ("h",)
        y = {"intake": {"cam": CS.arm(rs, cam_spec, 0.30)[0]}}
        for X in PR.COMPETITORS:
            y["intake"][X] = CS.arm(rs, x_spec, 0.30)[0]
        a, b = mine_v3(y, ms), P3.evaluate_family(y, ms)
        bad = compare(a, b)
        n += 1
        n_ok += not bad
        for v in a.values():
            verdicts[v["verdict"]] = verdicts.get(v["verdict"], 0) + 1
        if bad and "first_problem" not in res["random_families"]:
            res["random_families"]["first_problem"] = bad[:5]
    res["random_families"].update({"families": n, "agree": n_ok, "verdict_counts": verdicts})
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
