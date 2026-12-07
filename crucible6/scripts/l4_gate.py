"""L4 development-pilot gate (EL_L4_proposal.md section 6, frozen at 1a1cfc7ce): paired world-level bootstrap of
PT-FT - SCRATCH and PT-FT - PERM-FT at the final budget, per development seed. DEVELOPMENT DATA ONLY."""
import json
import sys
from pathlib import Path

import numpy as np

MARGIN, RESAMPLES = 10.0, 10_000


def final(run: Path):
    rows = [json.loads(x) for x in (run / "eval.jsonl").read_text().splitlines()]
    r = max(rows, key=lambda x: x["steps"])
    return r, np.asarray(r["world_net_chem"]), rows


def boot(d, seed):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (RESAMPLES, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main(base: Path, seeds=(0, 2)):
    out = {"margin": MARGIN, "resamples": RESAMPLES, "seeds": {}}
    ok_all = True
    for s in seeds:
        pt, wpt, rows_pt = final(base / f"ft-ptft-s{s}")
        sc, wsc, rows_sc = final(base / f"ft-scratch-s{s}")
        pm, wpm, rows_pm = final(base / f"ft-permft-s{s}")
        res = {"steps": pt["steps"], "ptft": pt["net_chem"], "scratch": sc["net_chem"], "permft": pm["net_chem"]}
        for name, w, k in (("vs_scratch", wsc, 1), ("vs_permft", wpm, 2)):
            d = wpt - w
            ci = boot(d, 1000 * s + k)
            res[name] = {"delta": float(d.mean()), "ci95": ci, "pass": bool(d.mean() >= MARGIN and ci[0] > 0)}
            ok_all &= res[name]["pass"]
        auc = {}
        for arm, rows in (("ptft", rows_pt), ("scratch", rows_sc), ("permft", rows_pm)):
            auc[arm] = float(np.mean([r["net_chem"] for r in sorted(rows, key=lambda x: x["steps"])]))
        res["auc_mean_over_evals"] = auc
        res["negative_transfer_vs_scratch"] = bool(boot(wpt - wsc, 7)[1] < 0)
        out["seeds"][str(s)] = res
    out["gate"] = "PASS" if ok_all else "FAIL"
    print(json.dumps(out, indent=1))
    (base / "gate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
