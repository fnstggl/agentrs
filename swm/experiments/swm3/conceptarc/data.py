"""ConceptARC data, the fixed split, and the seal on the final evaluation split.

Corpus: github.com/victorvikram/ConceptARC @ 0e67da6 (16 concept groups x 10 tasks, 3 test inputs each; the 16
"Minimal" tasks are attention checks and are not part of the benchmark). Cloned (read-only) at ROOT.

Split (seeded, fixed before any run; see results/swm3/conceptarc/PREREG.md):
  groups  -> two halves GA, GB of 8 groups each (crossover: experience from one half; the other half is
             UNFAMILIAR-group transfer, level C; the same half is familiar-group transfer, level B)
  tasks   -> in every group: 4 EXP (experience stream), 2 DEV (development test, used freely),
             2 VAL (pre-registered confirmatory test, run once), 2 FINAL (sealed: untouched until the final run)
Level A (new instances of encountered tasks) uses test inputs 1-2 of EXP tasks whose test input 0 was experienced.

The agent never sees concept-group names: task ids are replaced by opaque keys (`key`) before anything is given to a
learner; group labels are used only by the analysis.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(os.environ.get("CONCEPTARC_ROOT", "/home/user/victorvikram/conceptarc"))
COMMIT = "0e67da6af879e4bad3d7cd3c196e8d551b445725"
SEED = "conceptarc-split-2026-12-18"
GROUPS = ["AboveBelow", "Center", "CleanUp", "CompleteShape", "Copy", "Count", "ExtendToBoundary", "ExtractObjects",
          "FilledNotFilled", "HorizontalVertical", "InsideOutside", "MoveToBoundary", "Order", "SameDifferent",
          "TopBottom2D", "TopBottom3D"]
ROLES = ["EXP"] * 4 + ["DEV"] * 2 + ["VAL"] * 2 + ["FINAL"] * 2


class Sealed(PermissionError):
    pass


def split() -> dict:
    rng = random.Random(SEED)
    g = GROUPS[:]
    rng.shuffle(g)
    half = {x: ("GA" if i < 8 else "GB") for i, x in enumerate(g)}
    tasks = {}
    for grp in GROUPS:
        ids = [f"{grp}{i}" for i in range(1, 11)]
        rng.shuffle(ids)
        for tid, role in zip(ids, ROLES):
            tasks[tid] = {"group": grp, "half": half[grp], "role": role}
    return {"seed": SEED, "commit": COMMIT, "half": half, "tasks": tasks}


SPLIT = split()


def key(tid: str) -> str:
    """Opaque id shown to learners (no concept-group name)."""
    return "t" + hashlib.sha256(f"{SEED}:{tid}".encode()).hexdigest()[:10]


def ids(role: str, half: str | None = None) -> list[str]:
    return sorted(t for t, m in SPLIT["tasks"].items() if m["role"] == role and (half is None or m["half"] == half))


def load(tid: str) -> dict:
    """-> {"train": [[x, y], ...], "test": [[x, y] x3]}. FINAL tasks need CONCEPTARC_UNSEAL=final-run."""
    m = SPLIT["tasks"][tid]
    if m["role"] == "FINAL" and os.environ.get("CONCEPTARC_UNSEAL") != "final-run":
        raise Sealed(f"{tid} is in the sealed FINAL split")
    d = json.loads((ROOT / "corpus" / m["group"] / f"{tid}.json").read_text())
    return {"train": [[p["input"], p["output"]] for p in d["train"]], "test": [[p["input"], p["output"]] for p in d["test"]]}


def stream_order(half: str, per_group: int = 4) -> list[str]:
    """Experience order for one half: round-robin over its 8 groups (so every prefix is as diverse as possible),
    group order and task order seeded."""
    rng = random.Random(f"{SEED}:stream:{half}")
    grps = sorted({m["group"] for m in SPLIT["tasks"].values() if m["half"] == half})
    rng.shuffle(grps)
    per = {gr: [t for t in ids("EXP", half) if SPLIT["tasks"][t]["group"] == gr] for gr in grps}
    for gr in grps:
        rng.shuffle(per[gr])
    return [per[gr][k] for k in range(per_group) for gr in grps]


if __name__ == "__main__":
    import collections
    c = collections.Counter((m["half"], m["role"]) for m in SPLIT["tasks"].values())
    print(json.dumps({"half": SPLIT["half"], "counts": {f"{h}/{r}": n for (h, r), n in sorted(c.items())}}, indent=1))
    print("stream GA", len(stream_order("GA")), "stream GB", len(stream_order("GB")))
    print(hashlib.sha256(json.dumps(SPLIT, sort_keys=True).encode()).hexdigest())
