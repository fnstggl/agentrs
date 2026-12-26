"""Post-stream gate (PREREG amendment 1): every program stored by a stream (ensemble members, with their helper
library) run on every test family's driver suite (the first 2 examples at instance seed 1000) and test input.
Reports any family that a stored program reproduces (exact transfer could fire there) and whether it is also right
on the test input. Free (sandbox only).

    gate.py --design W --e1 <S1 stream final-state.json> --e2 <S2 stream final-state.json> --out results/...json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "review"))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402,F401

from design_v2 import design_checked as design  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402
from worlds import instance  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=int, required=True)
    p.add_argument("--e1", required=True)
    p.add_argument("--e2", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    progs = {}
    for lab, path in (("E1", a.e1), ("E2", a.e2)):
        st = json.loads(Path(path).read_text())["stores"]
        progs[lab] = [((m.get("lib") or "") + "\n\n" + m["program"]) for ens in st["ens"].values() for m in ens]
    out = {"design": a.design, "stored_programs": {k: len(v) for k, v in progs.items()}, "flags": []}
    for s, fams in design(a.design).items():
        for f in fams:
            if f.kind not in ("comp", "param"):
                continue
            tin, tout = instance(f, 11_000)
            demos = [instance(f, 20_000 + 1000 * 100 + k) for k in range(2)]
            for lab, ps in progs.items():
                res = run_programs(ps, [d[0] for d in demos] + [tin])
                fits = [i for i, outs in enumerate(res) if all(e is None and g == d[1] for (g, e), d in zip(outs[:2], demos))]
                if fits:
                    right = any(res[i][-1][1] is None and res[i][-1][0] == tout for i in fits)
                    out["flags"].append({"fid": f.fid, "set": s, "kind": f.kind, "state": lab,
                                         "matched": (lab == "E1") == (s == "S1"), "programs_fitting": len(fits),
                                         "right_on_test": right})
    out["n_flags"] = len(out["flags"])
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
