#!/usr/bin/env python
"""The deployed Crucible Observatory: the read-only, token-authenticated report server plus the milestone watcher
that regenerates the live report from real run records (directive 26.5; RECOVERY_DIRECTIVE sections 17 and 20).

    PYTHONPATH=src python scripts/observatory_service.py --root <obs>/reports-live --port 17311 \
        --token-file <obs>/state/token --create-token --state-dir <obs>/state \
        --telemetry-root /workspace/crucible6-runs/exp --registry-root /workspace/crucible6-runs/exp \
        --snapshot-path <obs>/snapshot/latest.html

One process, run by supervisor as `crucible_observatory` (deploy/observatory/):
* the HTTP server (scripts/observatory_server.py) on 127.0.0.1 only, GET/HEAD only, token on every path but /healthz;
* a watcher thread: every --poll seconds visualization.watch.MilestoneWatcher tails the run records under the
  telemetry roots READ-ONLY from the offset it reached; a new run_start / checkpoint / evaluation / discovery_ref /
  skill_stats / failure / run_end line, or a changed WS-DX registry store, marks the report stale. A stale report is
  regenerated (scripts/observatory_report.py in a child process, nice 10, with a timeout) at most once per
  --min-interval seconds: reports-live/latest (atomic replace), the immutable per-experiment versions, and the
  single-file snapshot (atomic replace, < --snapshot-max-bytes).
* the service state (watcher, last generation, errors) is written atomically to <state-dir>/service.json and
  served at /status.

Write confinement: the service writes only the reports root, the snapshot file, the state directory and (with
--phase2-replays-out, through the report child) the Observatory's own Phase 2 replay records. It refuses to
start when any of them lies inside a telemetry or registry root, or when a telemetry / registry root contains one of
them (it would read its own output), so it can never write into a run directory or a learner path. The token file
lives in the state directory, which is never served.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "src"))
sys.path.insert(0, str(C6 / "scripts"))

import observatory_server as S  # noqa: E402
from crucible6.visualization.dataset import CANDIDATE_GLOB, VERIFIED_GLOB, _find, calibration_store  # noqa: E402
from crucible6.visualization.evidence import root_paths  # noqa: E402
from crucible6.visualization.watch import MilestoneWatcher  # noqa: E402

SERVICE = "crucible_observatory"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _inside(p: Path, root: Path) -> bool:
    p, root = Path(p).resolve(), Path(root).resolve()
    return p == root or root in p.parents


def check_confinement(writes: list, reads: list) -> None:
    """Raise SystemExit when a written path is inside a read root or a read root contains a written path."""
    for w in writes:
        for r in reads:
            if _inside(w, r) or _inside(r, w):
                raise SystemExit(f"refusing to start: written path {w} overlaps read root {r} (the Observatory "
                                 "never writes into run directories or learner paths and never reads its own output)")


class State:
    """Thread-safe service state, persisted atomically as JSON."""

    def __init__(self, path: Path, base: dict):
        self.path, self.lock = Path(path), threading.Lock()
        self.d = dict(base)

    def update(self, **kw) -> None:
        with self.lock:
            self.d.update(kw)
            data = json.dumps(self.d, indent=1, sort_keys=True, default=str)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(data + "\n")
        os.replace(tmp, self.path)

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.d, default=str))


def report_command(a) -> list:
    cmd = [sys.executable, "-u", str(C6 / "scripts" / "observatory_report.py"), "--out", str(a.root), "--snapshot",
           "--snapshot-min-interval", str(a.version_interval), "--versions-max-bytes", str(int(a.versions_max_bytes))]
    for r in a.telemetry_root:
        cmd += ["--telemetry-root", str(r)]
    for r in a.registry_root:
        cmd += ["--registry-root", str(r)]
    for r in a.replays:
        cmd += ["--replays", str(r)]
    if getattr(a, "phase2_replays_out", None):
        cmd += ["--phase2-replays-out", str(a.phase2_replays_out), "--phase2-runs-root",
                str(getattr(a, "phase2_runs_root", "/workspace/crucible6-runs/exp/phase2"))]
    if a.snapshot_path:
        cmd += ["--standalone", str(a.snapshot_path), "--standalone-max-bytes", str(int(a.snapshot_max_bytes))]
    return cmd


def child_env(a) -> dict:
    """A minimal environment for the report generator: no inherited instance variables beyond PATH / locale."""
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TZ") if k in os.environ}
    env.update(HOME=str(Path(a.state_dir).resolve()), PYTHONPATH=str(C6 / "src"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(Path(a.state_dir).resolve() / "mpl"), PYTHONDONTWRITEBYTECODE="1",
               MKL_DYNAMIC="FALSE", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
    return env


def generate(a, state: State) -> bool:
    t0 = time.monotonic()
    started = now()
    state.update(generating=True, generation_started_at=started)
    env = child_env(a)
    try:
        p = subprocess.run(["nice", "-n", "10"] + report_command(a), cwd=str(C6), env=env, capture_output=True,
                           text=True, timeout=a.report_timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc, err = None, f"timeout after {a.report_timeout} s"
    result = None
    try:
        result = json.loads(out) if out.strip() else None
    except ValueError:
        result = {"stdout_tail": out[-2000:]}
    ok = rc == 0
    gen = {"started_at": started, "finished_at": now(), "duration_s": round(time.monotonic() - t0, 1), "ok": ok,
           "returncode": rc, "result": result, "stderr_tail": (err or "")[-3000:]}
    d = state.snapshot()
    state.update(generating=False, last_generation=gen,
                 generations_ok=d.get("generations_ok", 0) + (1 if ok else 0),
                 generations_failed=d.get("generations_failed", 0) + (0 if ok else 1),
                 last_ok_generation=gen if ok else d.get("last_ok_generation"))
    print(json.dumps({"generation": {k: gen[k] for k in ("finished_at", "duration_s", "ok", "returncode")},
                      "runs": (result or {}).get("runs"),
                      "verified_discoveries": (result or {}).get("verified_discoveries")}), flush=True)
    if not ok:
        print(f"report generation failed (rc={rc}): {(err or '')[-1500:]}", file=sys.stderr, flush=True)
    return ok


def registry_files(a) -> list:
    """Registry stores the report reads (calibration / smoke stores below a root are excluded, as in dataset)."""
    roots = root_paths(a.registry_root)
    pairs = _find(roots, CANDIDATE_GLOB, with_root=True) + _find(roots, VERIFIED_GLOB, with_root=True)
    return sorted({str(p) for p, root in pairs if not calibration_store(p, root)})


def watch_loop(a, state: State, stop: threading.Event) -> None:
    w = MilestoneWatcher(root_paths(a.telemetry_root), registry_files=lambda: registry_files(a))
    pending, reason, last_gen, polls, total = True, ["service start"], 0.0, 0, 0
    while not stop.is_set():
        try:
            events = w.poll()
        except Exception as e:  # noqa: BLE001  (keep serving; report the error)
            events = []
            state.update(last_poll_error=f"{type(e).__name__}: {e}", last_poll_error_at=now())
        polls += 1
        total += len(events)
        if events:
            pending = True
            kinds = sorted({k for k, _ in events})
            reason = kinds
            print(json.dumps({"milestones": len(events), "kinds": kinds}), flush=True)
        state.update(last_poll_at=now(), polls=polls, milestones_total=total, pending=pending,
                     pending_reason=reason if pending else None, tracked_run_records=len(w.tails),
                     tracked_registry_stores=len(w.registry_state),
                     last_milestones=[[k, p] for k, p in events[-20:]] if events else state.snapshot().get(
                         "last_milestones", []))
        if pending and time.monotonic() - last_gen >= a.min_interval:
            last_gen = time.monotonic()
            if generate(a, state):
                pending = False
            state.update(pending=pending, pending_reason=reason if pending else None)
        stop.wait(a.poll)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_server_args(ap)
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--telemetry-root", action="append", default=[], help="[kind=]path, repeatable")
    ap.add_argument("--registry-root", action="append", default=[], help="[kind=]path, repeatable")
    ap.add_argument("--replays", action="append", default=[])
    ap.add_argument("--snapshot-path", default=None, help="single-file HTML snapshot, replaced on every generation")
    ap.add_argument("--snapshot-max-bytes", type=float, default=9.5e6)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--min-interval", type=float, default=120.0, help="minimum seconds between regenerations")
    ap.add_argument("--report-timeout", type=float, default=1800.0)
    ap.add_argument("--version-interval", type=float, default=3600.0,
                    help="immutable per-experiment versions at most this often unless a run ended")
    ap.add_argument("--versions-max-bytes", type=float, default=600e6,
                    help="no new version once the reports root holds this many bytes (WS-OBS disk cap 1 GB)")
    ap.add_argument("--phase2-replays-out", default=None,
                    help="regenerate missing Phase 2 replay records here before each report (idempotent); a written "
                         "path, so it must not overlap a telemetry or registry root")
    ap.add_argument("--phase2-runs-root", default="/workspace/crucible6-runs/exp/phase2")
    ap.add_argument("--no-watch", action="store_true", help="serve only")
    a = ap.parse_args(argv)
    state_dir = Path(a.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    Path(a.root).mkdir(parents=True, exist_ok=True)
    if a.snapshot_path:
        Path(a.snapshot_path).parent.mkdir(parents=True, exist_ok=True)
        if a.snapshot_root is None:
            a.snapshot_root = str(Path(a.snapshot_path).parent)
    writes = [Path(a.root), state_dir] + ([Path(a.snapshot_path).parent] if a.snapshot_path else []) + \
        ([Path(a.phase2_replays_out)] if a.phase2_replays_out else [])
    try:
        check_confinement(writes, root_paths(a.telemetry_root + a.registry_root))
        if a.token_file and not _inside(Path(a.token_file), state_dir):
            raise SystemExit("the token file must live in --state-dir (never served)")
        if any(_inside(state_dir, Path(x)) for x in [a.root] + ([a.snapshot_root] if a.snapshot_root else [])):
            raise SystemExit("--state-dir must not be inside a served root")
        state = State(state_dir / "service.json", {
            "service": SERVICE, "pid": os.getpid(), "started_at": now(), "host": a.host, "port": a.port,
            "reports_root": str(Path(a.root).resolve()), "snapshot_path": a.snapshot_path,
            "telemetry_roots": a.telemetry_root, "registry_roots": a.registry_root, "poll_s": a.poll,
            "phase2_replays_out": a.phase2_replays_out,
            "min_interval_s": a.min_interval, "auth": "none (TEST MODE)" if a.no_auth else "token",
            "watch": not a.no_watch, "source_dir": str(C6), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "generations_ok": 0, "generations_failed": 0})
        state.update()
        srv = S.build_server(a, status_fn=state.snapshot)
    except SystemExit as e:
        print(e, file=sys.stderr, flush=True)
        return 2
    stop = threading.Event()
    th = None
    if not a.no_watch:
        th = threading.Thread(target=watch_loop, args=(a, state, stop), name="milestone-watcher", daemon=True)
        th.start()

    def _term(signum, frame):  # noqa: ARG001
        stop.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _term)
    print(f"{SERVICE}: serving {Path(a.root).resolve()} on http://{a.host}:{a.port}/ (read-only, "
          f"{'NO AUTH (test mode)' if a.no_auth else 'token auth'}); watching {a.telemetry_root} every {a.poll:g} s",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
        state.update(stopped_at=now())
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.exit(main())
