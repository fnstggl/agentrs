"""Bundle results by independent replication. Does not start experiments."""

import json
from pathlib import Path


def load(name):
    return json.loads(Path("/tmp", name + ".json").read_text())


def group(prefix, span):
    return {s: load(prefix + str(s)) for s in span}


def rounded(o):
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    if isinstance(o, list):
        return list(map(rounded, o))
    if isinstance(o, float):
        return round(o, 8)
    return o


def write(name, d):
    # One line per independent run, human readable keys, no individual weights.
    root = Path("records")
    root.mkdir(exist_ok=True)
    with (root / (name + ".json")).open("w") as f:
        f.write("{\n")
        f.write(
            ",\n".join(
                json.dumps(str(k))
                + ":"
                + json.dumps(rounded(v), allow_nan=False, separators=(",", ":"))
                for k, v in d.items()
            )
        )
        f.write("\n}\n")


if __name__ == "__main__":
    for name, prefix, ran in [
        ("command", "continual/", range(31, 43)),
        ("memory", "skill-scores/", range(31, 43)),
        ("hybrid", "joint-", range(11, 18)),
        ("bridge", "bridge-", range(11, 15)),
        ("control", "stress-", range(92, 108)),
        ("feedback", "revise-", range(92, 108)),
        ("streams", "adapt-", range(92, 108)),
    ]:
        write(name, group(prefix, ran))
    write("external", load("external"))
    write("recall", dict(enumerate(load("repair"), 81)))
    write("recurrent", group("results/", range(11, 18)))
