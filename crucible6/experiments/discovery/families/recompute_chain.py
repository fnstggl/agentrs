"""Recompute the OPTIMISTIC staged chain of a D-F calibration record from its stored direct and conditional summaries
(no new rollouts), with the current factor definition (``calib_def._first_event`` / ``_next_event``). Used once in R1
round 2: F-hearth's record in DEF-r4 named its second factor P(law0 | built) instead of P(law2 | built).

    python experiments/discovery/families/recompute_chain.py /workspace/crucible6-runs/fam/calib-def/DEF-r4/F-hearth.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(path):
    from crucible6.discovery import calibration as CAL
    from crucible6.gen.disc import calib_def as CD
    import calibrate_def as DRV
    p = Path(path)
    cal = json.loads(p.read_text())
    rec0 = json.loads((p.parent / (p.stem + ".records.json")).read_text())[0]
    stages = sorted(cal["conditional"], key=lambda k: (k != "built", k))      # _staged_ef's order
    factors = [(CD._first_event(stages[0], rec0), "start")] + [(CD._next_event(stages, i, rec0), st)
                                                               for i, st in enumerate(stages)]
    old = {pol: cal["chain"].get(pol, {}).get("factors") for pol in cal["chain"]}
    for pol in ("uniform", "random_survival"):
        ce = CAL.chain_estimate({pol: cal["direct"]["composite"][pol]}, cal["conditional"], pol, factors)
        Lbar = cal["direct"]["composite"][pol]["mean_transitions_per_episode"]
        pq = ce["p_success_per_episode"]
        ce["label"] = "OPTIMISTIC chained estimate (staged states from the privileged plan); never an observed rate"
        ce["expected_transitions_to_first_success"] = (Lbar / pq) if pq > 0 else None
        obs = cal["direct"]["composite"][pol]["primary"]
        ce["best_estimate"] = ({"source": "observed (direct)", "q": obs["q"],
                                "transitions_to_first": (Lbar / obs["q"]) if obs["q"] > 0 else None}
                               if obs["episodes"] > 0 else
                               {"source": "chained (optimistic: an UPPER estimate of q)", "q": pq,
                                "transitions_to_first": ce["expected_transitions_to_first_success"],
                                "observed_q_upper_95": obs["ci95"][1]})
        cal["chain"][pol] = ce
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    cal.setdefault("provenance", {})["chain_recomputed"] = {"at": head, "previous_factors": old,
                                                            "note": "recomputed from the stored summaries; no rollouts"}
    p.write_text(json.dumps(cal, sort_keys=True, default=str))
    DRV.write_compact(p, HERE / "results", cal["family"])
    print({pol: [f["factor"] for f in cal["chain"][pol]["factors"]] for pol in cal["chain"]},
          {pol: cal["chain"][pol]["p_success_per_episode"] for pol in cal["chain"]})


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main(sys.argv[1])
