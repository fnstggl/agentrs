"""Write a decisions file (for `aggregate.py record`) for all not-yet-recorded runs of a stream kind, with a one-line
reason that carries the decisive numbers. Decisions follow the rules stated in RESULTS.md / FAILED.md:
baselines and references = keep; SA-CLS = discard (FE-2: effect real but too small); ER+EMA = keep (H-D4).

    PYTHONPATH=. python dni/teams/E/decide.py cifar decisions/cifar_s0.json
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate as ag  # noqa: E402


def recorded() -> set:
    done = set()
    p = os.path.join(HERE, "decisions", "run_ids.jsonl")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                done |= set(json.loads(line))
    return done


def main(kind: str, out: str):
    R = ag.load()
    done = recorded()
    dec = {}
    for t, o in sorted(R.items()):
        if o["kind"] != kind or o["method"] in ("store", "fresh") or t in done:
            continue
        c = ag.card_for(R, t)
        I = c["intelligence"]
        fin = c["retention"]["final_avg"]

        def f(k):
            v = I.get(k)
            return "n/a" if not isinstance(v, (int, float)) else f"{v:+.3f}"
        reason = (f"final {fin:.3f}; beyond_store {f('beyond_store_param')} item-matched, "
                  f"{f('beyond_store_bytes_matched')} bytes-matched; vs exact stats {f('gain_over_exact_slda')}; "
                  f"vs random-2048 exact head {f('gain_over_rf2048_ridge')}")
        if kind == "mnist" and "far_angle_param" in I:
            reason += f"; far unseen angles {I['far_angle_param']:.3f} (random-2048 head {I.get('rf2048_far_angle', float('nan')):.3f})"
        m = o["method"]
        hyp = {"sacls": "H-D3", "erema": "H-D4"}.get(m, "H-D1")
        d = "keep"
        if m == "sacls":
            d, reason = "discard", "stream anchor real but too small (FE-2); " + reason
        if m == "joint":
            reason = f"reference: joint {fin:.3f}"
        dec[t] = [d, reason, hyp]
    json.dump(dec, open(out, "w"), indent=0)
    print(len(dec), "decisions ->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
