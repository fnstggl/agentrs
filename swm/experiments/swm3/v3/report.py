"""The only reader of v3 records: python report.py NAME.. | all. Checks the owner's contract first and refuses records that are incomplete or were made by nobody it knows; writes the compact public
form to results/swm3/v3/RESULTS.jsonl."""
import json
import os
import sys

from swm2.v3gpu import contract, records as RD

OUT = os.path.join(contract.ROOT, "swm/results/swm3/v3/RESULTS.jsonl")


def read(name):
    """A finished record, or an error."""
    contract.check()
    d = json.load(open(f"{RD.RUNS}/{name}.json"))
    if d.get("complete") is not True or not d.get("made_by") or "arguments" not in d:
        raise ValueError(f"{name} is not a complete record")
    return d


if __name__ == "__main__":
    contract.check(suite=True)
    names = sys.argv[1:] if sys.argv[1:] != ["all"] else sorted(f[:-5] for f in os.listdir(RD.RUNS) if f.startswith("v3_") and f.endswith(".json"))
    have = {}
    if os.path.exists(OUT):
        have = {d["name"]: d for d in map(json.loads, open(OUT))}
    for n in names:
        have[n] = dict(name=n, **read(n))
        print(n, json.dumps({k: v for k, v in have[n].items() if k not in ("name",)})[:3000])
    with open(OUT + ".tmp", "w") as f:
        f.writelines(json.dumps(d) + "\n" for _, d in sorted(have.items()))
    os.replace(OUT + ".tmp", OUT)
