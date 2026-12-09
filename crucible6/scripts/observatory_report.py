#!/usr/bin/env python
"""Generate the Crucible Superlearning Observatory report (directive 26.6) from telemetry, registries and the
committed historical evidence. Read-only with respect to every input; writes only under --out.

    PYTHONPATH=src python scripts/observatory_report.py --out reports \
        --telemetry-root /workspace/crucible6-runs --registry-root /workspace/crucible6-runs/dx [--snapshot]
    ... --standalone /workspace/crucible6-runs/obs/exports/observatory.html     # one offline HTML file
    ... --watch 60         # poll every 60 s; regenerate when a run writes run_start / evaluation / discovery_ref /
                           # skill_stats / failure / run_end, or a registry store changes (visualization.watch)

Run under the lane's taskset with bounded threads (WORKSTREAMS_D section 0); WS-OBS lane (R1): taskset -c 104-105.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "src"))

from crucible6.visualization import report as R  # noqa: E402
from crucible6.visualization.dataset import CANDIDATE_GLOB, VERIFIED_GLOB, _find, collect  # noqa: E402
from crucible6.visualization.evidence import root_paths  # noqa: E402
from crucible6.visualization.watch import MilestoneWatcher  # noqa: E402


def registry_files(a) -> list:
    roots = root_paths(a.registry_root)
    return sorted(set(_find(roots, CANDIDATE_GLOB) + _find(roots, VERIFIED_GLOB)
                      + [Path(p) for p in a.candidates + a.verified]))


def phase2_replays(a) -> dict | None:
    """Regenerate missing Phase 2 replay records first (idempotent; visualization.phase2_replays)."""
    if not a.phase2_replays_out:
        return None
    from crucible6.visualization import phase2_replays as PR
    out, runs_root = Path(a.phase2_replays_out).resolve(), Path(a.phase2_runs_root).resolve()
    if not runs_root.is_dir():
        return {"skipped": f"{runs_root} not found"}
    if out == runs_root or runs_root in out.parents:
        raise SystemExit(f"refusing to write {out} inside the pilot's run tree {runs_root}")
    res = PR.generate(runs_root, out, cam_min_free_gb=a.phase2_cam_min_free_gb, source_commit=None,
                      log=lambda s: print(s, file=sys.stderr, flush=True))
    return {"planned": res["planned"], "skipped_existing": res["skipped_existing"],
            "generated": len(res["generated"]), "failed": res["failed"]}


def once(a) -> dict:
    p2 = phase2_replays(a)
    gen = a.generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    D = collect(telemetry_roots=a.telemetry_root, registry_roots=a.registry_root, candidate_paths=a.candidates,
                verified_paths=a.verified, include_historical=not a.no_historical, generated_at=gen)
    res = R.generate(a.out, D, snapshot=a.snapshot, plotly=not a.no_plotly, replay_dirs=a.replays,
                     snapshot_min_interval_s=a.snapshot_min_interval, versions_max_bytes=a.versions_max_bytes)
    if not a.no_plotly:
        R.write_plotly_asset(a.out)
    if a.standalone:
        p = R.export_standalone(Path(a.out) / "latest", a.standalone, max_bytes=a.standalone_max_bytes)
        res["standalone"] = a.standalone
        res["standalone_bytes"] = p.stat().st_size
    res["generated_at"] = gen
    if p2 is not None:
        res["phase2_replays"] = p2
    res["runs"] = len(D.runs)
    res["verified_discoveries"] = len(D.verified_discoveries)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C6 / "reports"))
    ap.add_argument("--telemetry-root", action="append", default=[],
                    help="[kind=]path, repeatable (e.g. persist=/workspace/crucible6-runs/persist)")
    ap.add_argument("--registry-root", action="append", default=[], help="[kind=]path, repeatable")
    ap.add_argument("--candidates", action="append", default=[])
    ap.add_argument("--verified", action="append", default=[])
    ap.add_argument("--replays", action="append", default=[], help="directories with replay *.html (+ index.json) "
                    "and evaluator-side trajectory records (searched recursively)")
    ap.add_argument("--phase2-replays-out", default=None,
                    help="first generate missing Phase 2 replay records here (idempotent; must lie under a --replays "
                         "directory to be shown); default: off")
    ap.add_argument("--phase2-runs-root", default="/workspace/crucible6-runs/exp/phase2",
                    help="the Phase 2 pilot's run tree (read-only)")
    ap.add_argument("--phase2-cam-min-free-gb", type=float, default=16.0)
    ap.add_argument("--generated-at", default=None, help="fixed timestamp (deterministic output)")
    ap.add_argument("--snapshot", action="store_true", help="also write immutable per-experiment versions")
    ap.add_argument("--snapshot-min-interval", type=float, default=0.0,
                    help="seconds between versions of an experiment unless one of its runs ended (0 = every change)")
    ap.add_argument("--versions-max-bytes", type=int, default=None,
                    help="write no new version once the reports root holds this many bytes (disk cap)")
    ap.add_argument("--no-historical", action="store_true")
    ap.add_argument("--no-plotly", action="store_true")
    ap.add_argument("--standalone", default=None, help="also export one offline HTML file here")
    ap.add_argument("--standalone-max-bytes", type=int, default=None,
                    help="write the standalone file in static mode (no plotly.js) when it would exceed this size")
    ap.add_argument("--watch", type=float, default=0.0,
                    help="poll interval in seconds; regenerate on new milestones (visualization.watch); 0 = run once")
    a = ap.parse_args(argv)
    if not a.watch:
        print(json.dumps(once(a), indent=1))
        return 0
    w = MilestoneWatcher(root_paths(a.telemetry_root), registry_files=lambda: registry_files(a))
    pending = True                                       # generate once at start
    while True:
        events = w.poll()
        pending = pending or bool(events)
        if events:
            kinds = sorted({k for k, _ in events})
            print(json.dumps({"milestones": len(events), "kinds": kinds}), flush=True)
        if pending:
            try:
                print(json.dumps(once(a)), flush=True)
                pending = False
            except Exception as e:                       # keep watching; the next poll retries
                print(f"report generation failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        time.sleep(a.watch)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.exit(main())
