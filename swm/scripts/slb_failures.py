"""Per-family test outcomes of ServeLearnBench runs (which hidden policies a method still gets wrong, per window).

  python swm/scripts/slb_failures.py results/slb/slb_b1_g_swm_glm_s0 results/slb/slb_b1_g_notesc_glm_s0 [--slice adapt]
Reads rows.jsonl(.gz); prints failures / total for each (family, window) and writes nothing.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def rows_of(d: Path) -> list[dict]:
    f, z = d / "rows.jsonl", d / "rows.jsonl.gz"
    text = f.read_text() if f.exists() else gzip.decompress(z.read_bytes()).decode()
    return [r for r in (json.loads(x) for x in text.splitlines() if x.strip()) if "config" not in r]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--slice", default="adapt")
    a = ap.parse_args()
    table: dict[str, dict] = {}
    keys = set()
    for p in a.dirs:
        d = Path(p)
        c = defaultdict(lambda: [0, 0])
        for r in rows_of(d):
            if r.get("phase") != "test" or (a.slice != "all" and r.get("slice") != a.slice):
                continue
            k = (r.get("family"), int(r["window"]))
            c[k][1] += 1
            c[k][0] += float(r["reward"]) < 1.0
            keys.add(k)
        table[d.name] = c
    names = list(table)
    print("family".ljust(16), "w", *[n[-22:].rjust(22) for n in names])
    for k in sorted(keys, key=lambda x: (str(x[0]), x[1])):
        cells = [f"{table[n][k][0]}/{table[n][k][1]}" if k in table[n] else "-" for n in names]
        if any(table[n].get(k, [0])[0] for n in names):
            print(str(k[0]).ljust(16), k[1], *[c.rjust(22) for c in cells])


if __name__ == "__main__":
    main()
