"""Re-acquire Crucible's public calibration datasets with the project's own acquisition code and record the outcome.

Usage: python acquire_datasets.py <crucible_src_dir> <out_report.json> [gharchive_hours]
Env: CRUCIBLE_DATA (default /workspace/data/crucible), CRUCIBLE_KEYS (default ~/.crucible_keys).
Never prints or stores pseudonym key contents (only the key file path and mode).
"""
import json
import os
import stat
import sys
import time
import traceback

src, out_path = sys.argv[1], sys.argv[2]
gh_hours = int(sys.argv[3]) if len(sys.argv) > 3 else 3
sys.path.insert(0, src)

import importlib  # noqa: E402

D = importlib.import_module("crucible.calibration.datasets")   # the module (the package attribute is the function)

report = {"crucible_data": D.data_root(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "datasets": {}}


def save():
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1)


def key_info(dest):
    from crucible.calibration import gharchive as G
    p = G.key_path(dest)
    if not os.path.exists(p):
        return {"key_file": p, "exists": False}
    return {"key_file": p, "exists": True, "mode": oct(stat.S_IMODE(os.stat(p).st_mode)),
            "note": "NEW key generated on this machine; the original key was lost with the old machine"}


for name in ("kuairand_pure", "mind_small", "online_retail_ii", "criteo_uplift_v2.1"):
    rec = {"started": time.strftime("%H:%M:%S")}
    t0 = time.time()
    try:
        d = D.acquire(name)
        rec["dir"] = d
        rec["acquire"] = "ok (acquire() verified checksums and schema)"
    except Exception as e:  # noqa: BLE001
        rec["acquire"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        rec["traceback"] = traceback.format_exc()[-3000:]
    try:
        rec["verify"] = D.verify(name)
        rec["schema_problems"] = D.validate_schema(name)
    except Exception as e:  # noqa: BLE001
        rec["verify_error"] = f"{type(e).__name__}: {e}"[:1000]
    if name == "online_retail_ii":
        rec["pseudonym_key"] = key_info(D.dataset_dir(name))
    rec["seconds"] = round(time.time() - t0, 1)
    report["datasets"][name] = rec
    save()
    print(name, rec.get("acquire"), {k: v for k, v in (rec.get("verify") or {}).items()},
          rec.get("schema_problems"), rec["seconds"], "s", flush=True)

# GH Archive: the full 96-hour window streams 9.8 GB; only the first `gh_hours` hours are acquired here (resumable:
# acquire_hour reuses an existing extract whose recorded raw SHA-256 matches, so a later full acquire() continues).
name = "gharchive_2024-10-07_96h"
from crucible.calibration import gharchive as G  # noqa: E402
entry = D._entry(name)
dest = G.dataset_dir(None)
rec = {"started": time.strftime("%H:%M:%S"), "dir": dest, "hours_requested": gh_hours, "hours_total": len(entry["files"]),
       "hours": []}
t0 = time.time()
for i, f in enumerate(entry["files"][:gh_hours]):
    h = {"file": f["file"]}
    try:
        meta = G.acquire_hour(f["file"][:-len(".json.gz")], i, dest, f["sha256"])
        h.update(raw_sha256_ok=meta["raw_sha256"] == f["sha256"], extract_digest_ok=meta["extract_digest"] == f["extract_digest"],
                 events=meta.get("events"), events_ok=meta.get("events") == f.get("events"), raw_bytes=meta.get("raw_bytes"))
    except Exception as e:  # noqa: BLE001
        h["error"] = f"{type(e).__name__}: {e}"[:1000]
    rec["hours"].append(h)
    print(name, h, flush=True)
rec["pseudonym_key"] = key_info(dest)
rec["seconds"] = round(time.time() - t0, 1)
report["datasets"][name] = rec
report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print("wrote", out_path)
