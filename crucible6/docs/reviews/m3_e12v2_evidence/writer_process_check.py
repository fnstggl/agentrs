#!/usr/bin/env python3
"""Which process wrote each kept checkpoint of an interrupted run? (review c6/r11; stdlib only; read-only on RAW)

Adversarial point: byte equality with the reference would also hold if every re-invocation silently restarted from
scratch and rewrote everything (a deterministic restart reproduces the reference too). This script attributes every
kept state_UUUUU.msgpack of every units/*/int directory to the process that wrote it, from the file's mtime and the
per-process chunk events in timing.jsonl (a checkpoint file is written right after its chunk event), and counts kept
checkpoints that were written by a process OTHER than the one that completed the run, i.e. work that survived a SIGKILL
and was resumed from.

    python3 -I writer_process_check.py RAW_DIR
"""
import json
import sys
from pathlib import Path

RAW = Path(sys.argv[1])
tot_kept, tot_earlier, per = 0, 0, {}
for ud in sorted((RAW / "units").iterdir()):
    d = ud / "int"
    ev = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines() if x.strip()]
    starts = [e for e in ev if e["event"] == "process_start"]
    order = {e["pid"]: i for i, e in enumerate(starts)}
    final_pid = [e["pid"] for e in ev if e["event"] == "complete"][0]
    chunks = [e for e in ev if e["event"] == "chunk"]
    rows = []
    for st in sorted(d.glob("state_*.msgpack")):
        u = int(st.name[6:11])
        mt = st.stat().st_mtime
        cand = [e for e in chunks if e["u"] == u and e["time"] - 0.5 <= mt <= e["time"] + 30]
        if len(cand) != 1:
            rows.append((u, None))
            continue
        rows.append((u, order[cand[0]["pid"]]))
    kept = len(rows)
    earlier = sum(1 for _, i in rows if i is not None and i != order[final_pid])
    unattributed = [u for u, i in rows if i is None]
    per[ud.name] = {"kept": kept, "written_by_earlier_process": earlier, "final_process_index": order[final_pid],
                    "writer_index_by_u": {u: i for u, i in rows}, "unattributed": unattributed}
    tot_kept += kept
    tot_earlier += earlier
print(json.dumps({"kept_state_files": tot_kept, "written_by_a_killed_earlier_process": tot_earlier,
                  "per_unit": per}, indent=1))
