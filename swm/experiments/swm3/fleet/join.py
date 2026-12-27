"""The 48 first editors of the main recursion experiment are practised eight at a time (prepare.py reg0 .. reg5); the runner reads one preparation. This puts them together and changes nothing.
Refused: different recipes, engines or lengths, an unfinished part, a seed twice, seeds that are not exactly 0-47.          python join.py NAME PREPARED PREPARED .."""
import hashlib
import json
import sys

import torch
from match import recipe

from swm2.fleet import records as RD

LR, UNITS = 1e-2, 48


def joined(infos, weights, names, units=UNITS):
    """-> (record, weights) of all parts in the order of their seeds."""
    for n, i, w in zip(names, infos, weights):
        if w["a"] != i["planned"] or len(w["P"]) != len(i["rows"]):
            raise SystemExit(f"{n} is not finished")
        if recipe(i, LR, 0, 0, i["made_by"]) != recipe(infos[0], LR, 0, 0, infos[0]["made_by"]):
            raise SystemExit(f"{n} was prepared by another recipe or engine")
    rows = sorted((r[1], r[0], k, at) for k, i in enumerate(infos) for at, r in enumerate(i["rows"]))
    if [r[0] for r in rows] != list(range(units)) or {r[1] for r in rows} != {LR}:
        raise SystemExit(f"not the seeds 0-{units - 1} once each at step size {LR}")
    take = lambda key: torch.stack([weights[k][key][at] for _, _, k, at in rows])
    same = {k: v for k, v in infos[0].items() if k not in ("rows", "before", "marks", "reference", "wall_s", "target_steps", "total_updates", "made", "process", "process_updates", "replaced", "made_by", "device", "torch")}
    digest = lambda x: hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
    info = dict(same, rows=[[l, s] for s, l, _, _ in rows], target_steps=sum(i["target_steps"] for i in infos), total_updates=sum(i["total_updates"] for i in infos),
                joined={n: {"weights": digest(w["P"]), "seeds": [r[1] for r in i["rows"]], "process": i["process"], "made_by": i["made_by"]} for n, i, w in zip(names, infos, weights)})
    return info, {"a": infos[0]["planned"], "P": take("P"), "mean": take("mean")}


if __name__ == "__main__":
    names = sys.argv[2:]
    info, w = joined([json.load(open(f"{RD.RUNS}/{n}.json")) for n in names], [RD.load(n) for n in names], names)
    RD.keep(f"prepare_{sys.argv[1]}", w)
    RD.save(f"prepare_{sys.argv[1]}", info)
    print("joined", len(info["rows"]), "editors", info["joined"])
