"""WS-REV2 (REV_PHASE3_FINAL): F1 family directional error of the REGISTERED implementation
(experiments/discovery/phase3/contrast.evaluate_family, protocol.M_STAR_BY_TYPE, S = 6, W = 64, 8 agent-episodes per
world) when one arm's seeds are BIMODAL ("a seed either clicks or does not") and the other arms' seeds are homogeneous,
at EQUAL expected learning (truth delta = 0 for every contrast). Synthetic per-(seed, world) caused rates; NOT the
Family A v2 banks.

Arm model: per seed s a competence c_s; y[s, w, k] ~ Binomial(8, base + c_s * scale * profile_k) / 8 with
profile = (0, 0.5, 0.8, 1, 1) over (g0, g1..g4) and base 0.02 (k = 0 is the initial-weights table).
* homogeneous: c_s = 1 for every seed;
* click(q, c): c_s = c with probability q, else 0 (E[c_s] = q c = 1, so the expected gain equals the homogeneous arm's).

usage: python click_family_sim.py <scenario> <n> <out json>   (scenarios below)"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

C6 = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))
sys.path.insert(0, str(C6 / "src"))
import contrast as CT  # noqa: E402
import protocol as PR  # noqa: E402

PROFILE = np.array([0.0, 0.5, 0.8, 1.0, 1.0])
SCEN = {   # name: (cam spec, competitor spec, scale)
    "control_homogeneous": (("h",), ("h",), 0.30),
    "cam_click_q1/3": (("click", 1 / 3, 3.0), ("h",), 0.30),
    "competitors_click_q1/3": (("h",), ("click", 1 / 3, 3.0), 0.30),
    "cam_click_q1/4": (("click", 1 / 4, 4.0), ("h",), 0.24),
}
DIRECTIONAL = {"FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN"}


def arm(rs, spec, scale, S=6, W=64):
    if spec[0] == "h":
        c = np.ones(S)
    else:
        c = np.where(rs.random(S) < spec[1], spec[2], 0.0)
    p = np.clip(0.02 + c[:, None, None] * scale * PROFILE[None, None, :], 0.0, 1.0)
    return rs.binomial(8, np.broadcast_to(p, (S, W, 5))) / 8.0, int((c > 0).sum())


def cp(k, n, a=0.05):
    def pmf(j, p):
        if p <= 0.0 or p >= 1.0:
            return float((j == 0 and p <= 0.0) or (j == n and p >= 1.0))
        return math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p)
                        + (n - j) * math.log1p(-p))

    def solve(f, target, inc):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (f(mid) < target) == inc:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else solve(lambda p: 1 - math.fsum(pmf(j, p) for j in range(k)), a / 2, True)
    hi = 1.0 if k == n else solve(lambda p: math.fsum(pmf(j, p) for j in range(k + 1)), a / 2, False)
    return lo, hi


def main():
    name, n, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    cam_spec, x_spec, scale = SCEN[name]
    rs = np.random.default_rng([20261209, sum(name.encode())])
    fam_dir = 0
    x0 = {}
    labelled = directional = 0
    by_k = {}
    t0 = time.time()
    for i in range(n):
        cam, kc = arm(rs, cam_spec, scale)
        y = {"intake": {"cam": cam}}
        for X in PR.COMPETITORS:
            y["intake"][X], _ = arm(rs, x_spec, scale)
        r = CT.evaluate_family(y, PR.M_STAR_BY_TYPE)
        v = {k: rec["verdict"] for k, rec in r.items()}
        anyd = any(x in DIRECTIONAL for x in v.values())
        fam_dir += anyd
        first = v["intake/cam-vs-ppo"]
        x0[first] = x0.get(first, 0) + 1
        for rec in r.values():
            if rec["verdict"] in DIRECTIONAL:
                directional += 1
                labelled += bool(rec["shape_sensitive"])
        b = by_k.setdefault(kc, [0, 0])
        b[0] += 1
        b[1] += anyd
    lo, hi = cp(fam_dir, n)
    res = {"scenario": name, "n": n, "family_directional_pct": round(100 * fam_dir / n, 2),
           "family_directional_cp95": [round(100 * lo, 2), round(100 * hi, 2)],
           "x0_verdicts": x0, "directional_records": directional,
           "labelled_shape_sensitive_among_directional_pct": round(100 * labelled / max(directional, 1), 1),
           "by_cam_clicking_seeds": {str(k): {"families": v[0], "family_directional": v[1]}
                                     for k, v in sorted(by_k.items())},
           "m_star": PR.M_STAR_BY_TYPE["intake"], "cpu_s": round(time.process_time(), 1),
           "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(res, sort_keys=True))
    out.write_text(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
