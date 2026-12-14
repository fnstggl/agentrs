"""Learning-curve suites: the first N serving cases of a stream (by stream position) -> <_synth>/suites_prefix/."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[4] / "_synth"
NS = (10, 20, 40, 70)
out = BASE / "suites_prefix"
out.mkdir(exist_ok=True)
for f in sorted(glob.glob(str(BASE / "suites" / "*fix6*.json"))):
    obj = json.loads(Path(f).read_text())
    cases = sorted(obj["cases"], key=lambda c: c["meta"]["t"])
    for n in NS:
        if n >= len(cases):
            continue
        o = dict(obj, cases=cases[:n], stream=f"{obj['stream']}@{n}")
        (out / f"{Path(f).stem}@{n:03d}.json").write_text(json.dumps(o))
        print(Path(f).stem, n, "with a 100:", sum(1 for c in cases[:n] if c["ok"]))
