"""Replay of the amendment-13 online library + calibration ($0, no model call).

The online stream (ca100.cmd_pe_online) overwrote lib_pe_online.json after every batch, so per-batch snapshots were
not kept. They are reconstructed exactly from provenance: the final library lists entries in insertion order and every
stream-admitted entry's first origin is the stream task that admitted it (pos = its index in the stream). Starting from
lib_pe_cal.json (EXP library with its calibration record), batch b:
  1. tasks of batch b see the library + records as they were after batch b-1   -> snapshot b (saved)
  2. entries admitted by batch-b tasks are merged (fresh stats)
  3. part_reliability(reset=False) on the batch-b tasks' alternative demo sets  (the ORIGINAL function, unchanged)
The replayed final gen_ok/gen_n are compared with the stored lib_pe_online.json: any difference is
nondeterminism (sandbox timeouts / errors silently skipped, ordering).
"""
from __future__ import annotations

import argparse
import json
import time

from p1common import alts, jsonl, lib_entries, save, sel, tasks

from swm2.cl.decompose import PartEngine, part_reliability
from swm2.cl.library import Library


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=10)
    a = ap.parse_args()
    T, S, A = tasks(), sel(), alts()
    cal = lib_entries("lib_pe_cal.json")
    final = lib_entries("lib_pe_online.json")
    pos = {t: i for i, t in enumerate(S["stream"])}
    new = [e for e in final[len(cal):]]
    lib = Library.load({"entries": json.loads(json.dumps(cal))})
    snaps, reps = [], []
    t0 = time.time()
    for b0 in range(0, len(S["stream"]), a.batch):
        batch = S["stream"][b0:b0 + a.batch]
        snaps.append({"batch": b0 // a.batch, "names": list(lib.entries),
                      "stats": {n: [e["stats"].get("gen_ok", 0), e["stats"].get("gen_n", 0)] for n, e in lib.entries.items()}})
        for e in new:
            if b0 <= pos[e["origins"][0]] < b0 + a.batch:
                f = {k: v for k, v in e.items() if k not in ("stats",)}
                f["stats"] = {"shown": 0, "used": 0, "used_tasks": [], "search_hits": 0}
                lib.entries[f["name"]] = f
        t1 = time.time()
        rep = part_reliability(PartEngine(lib, None, None), {t: (T[t]["train"], A[t]) for t in batch if t in A}, reset=False)
        rep.update(batch=b0 // a.batch, lib=len(lib), wall=round(time.time() - t1, 1))
        reps.append(rep)
        print(json.dumps(rep), flush=True)
    stored = {e["name"]: [e["stats"].get("gen_ok", 0), e["stats"].get("gen_n", 0)] for e in final}
    replay = {n: [e["stats"].get("gen_ok", 0), e["stats"].get("gen_n", 0)] for n, e in lib.entries.items()}
    diff = {n: {"stored": stored.get(n), "replay": replay.get(n)} for n in set(stored) | set(replay)
            if stored.get(n) != replay.get(n)}
    rel = lambda ok, n: n >= 3 and (ok + 1) / (n + 2) >= 0.7  # noqa: E731
    flips = [n for n in diff if stored.get(n) and replay.get(n) and rel(*stored[n]) != rel(*replay[n])]
    out = {"batches": reps, "snapshots": snaps, "final_replay": replay, "final_stored": stored, "diff": diff,
           "reliable_flips": flips, "wall_total": round(time.time() - t0, 1)}
    save("replay_calibration.json", out)
    print(json.dumps({"n_diff": len(diff), "diff": diff, "reliable_flips": flips}, indent=1))


if __name__ == "__main__":
    main()
