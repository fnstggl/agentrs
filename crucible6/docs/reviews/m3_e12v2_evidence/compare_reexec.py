#!/usr/bin/env python3
"""Compare the reviewer's re-executed B1 directories with the RECORDED B1 reference, byte for byte (review c6/r11).

    python3 -I compare_reexec.py RAW_DIR REVIEW_B1_DIR

Every top-level file except train.log, timing.jsonl and SHA256SUMS is compared whole (chunked byte comparison); the file
sets must be equal. Also re-verifies the commit records of each directory, checks aside/ contents against the recorded
reference (curve tails = exact reference byte range; .tmp = byte prefix; other files byte-equal), and reconstructs the
mid_update death time of attempt 1 from the driver's own process-exit timestamps.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

RAW, REV = Path(sys.argv[1]), Path(sys.argv[2])
REF = RAW / "units" / "B1" / "ref"
UNC = {"train.log", "timing.jsonl", "SHA256SUMS"}


def same(a, b):
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 22), fb.read(1 << 22)
            if x != y:
                return False
            if not x:
                return True


def files(d):
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in UNC)


def records_ok(d):
    curve = (d / "curve.jsonl").read_bytes().split(b"\n")
    ok = True
    for ln in (d / "checkpoints.jsonl").read_bytes().split(b"\n")[:-1]:
        r = json.loads(ln)
        for n, f in r["files"].items():
            b = (d / n).read_bytes()
            ok &= len(b) == f["bytes"] and hashlib.sha256(b).hexdigest() == f["sha256"]
        pre = b"".join(x + b"\n" for x in curve[: r["curve_rows"]])
        ok &= hashlib.sha256(pre).hexdigest() == r["curve_prefix_sha256"]
    return ok


def aside(d):
    out = []
    if not (d / "aside").is_dir():
        return out
    ref_curve = (REF / "curve.jsonl").read_bytes()
    offs = [0]
    for ln in ref_curve.split(b"\n")[:-1]:
        offs.append(offs[-1] + len(ln) + 1)
    log = (d / "train.log").read_text()
    for p in sorted((d / "aside").iterdir()):
        b, name = p.read_bytes(), p.name[5:]
        if name == "curve.jsonl":
            u = int(re.search(re.escape(p.name) + r" \(abandoned tail after u=(\d+)\)", log).group(1))
            out.append({"file": p.name, "after_u": u, "rows": b.count(b"\n"),
                        "exact_ref_range": ref_curve[offs[u]:offs[u] + len(b)] == b})
        elif name.endswith(".tmp"):
            fb = (REF / name[:-4]).read_bytes()
            out.append({"file": p.name, "bytes": len(b), "of": len(fb), "prefix_of_ref": fb.startswith(b)})
        elif name == "checkpoints.jsonl":
            out.append({"file": p.name, "bytes": len(b), "substring_of_ref": b in (REF / "checkpoints.jsonl").read_bytes()})
        else:
            out.append({"file": p.name, "equal_to_ref": same(REF / name, p) if (REF / name).exists() else None,
                        "note": "set aside by a refusal (the file itself may be the corrupted one)"})
    return out


res = {}
for name in ("ref", "int", "ctl-oldflip"):
    d = REV / name
    a, b = files(REF), files(d)
    diff = [n for n in sorted(set(a) & set(b)) if not same(REF / n, d / n)]
    res[name] = {"n_files": len(b), "sets_equal": a == b, "differ": diff, "all_equal": a == b and not diff,
                 "complete": (d / "complete.json").exists(), "records_ok": records_ok(d), "aside": aside(d),
                 "resume_lines": [x[9:] for x in (d / "train.log").read_text().splitlines()
                                  if "RESUME" in x or "no committed" in x or "REFUSED" in x],
                 "affinity": sorted({tuple(json.loads(x)["affinity"]) for x in (d / "timing.jsonl").read_text().splitlines()
                                     if '"process_start"' in x})}
# mid_update attempt 1 of int: death time from the driver's process-exit timestamp
rr = json.loads((REV / "reexec_result.json").read_text())
a1 = rr["int"]["attempts"][0]
ev = [json.loads(x) for x in (REV / "int" / "timing.jsonl").read_text().splitlines()]
p1 = ev[0]["pid"]
ch = [e for e in ev if e.get("pid") == p1 and e["event"] == "chunk"]
k, frac = 5, 0.5
delay = frac * min(e["seconds"] for e in ch[: k - 1])
t_start_k = ch[k - 2]["time"]                       # chunk 4 event; the u=40 checkpoint write follows it
res["mid_update_attempt"] = {"spec": a1["spec"], "returncode": a1["returncode"], "chunks_logged": len(ch),
                             "rows_after": a1["rows_after"], "committed_after": a1["committed_after"],
                             "timer_delay_s": round(delay, 3),
                             "death_after_chunk4_event_s": round(a1["t_end"] - t_start_k, 2),
                             "chunk_durations_s": [e["seconds"] for e in ch]}
a2 = rr["int"]["attempts"][1]
res["external_attempt"] = {k: a2.get(k) for k in ("spec", "returncode", "tmp_seen", "tmp_sizes_after",
                                                  "committed_after", "rows_after")}
res["ctl"] = {k: rr["ctl"].get(k) for k in ("corrupted", "byte_index", "bit", "byte_before", "byte_after",
                                            "returncode", "base_committed", "complete")}
res["returncodes"] = {"ref": rr["ref"]["returncode"],
                      "int_attempts": [x["returncode"] for x in rr["int"]["attempts"]],
                      "int_final": [x["returncode"] for x in rr["int"]["final_attempts"]]}
print(json.dumps(res, indent=1))
