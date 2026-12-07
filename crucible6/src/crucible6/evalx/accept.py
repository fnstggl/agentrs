"""Acceptance runner: run one fixed, preregistered engineering-acceptance procedure at the current commit.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 88-103 \\
        python -m crucible6.evalx.accept E2 [--out /workspace/crucible6-runs/acceptance] [--procs 22] [--pilot]

* Refuses to run when crucible6/src or crucible6/evidence/PROCEDURES.md has uncommitted changes (or untracked
  files under src), unless ``--pilot``; refuses when PROCEDURES.md does not define the procedure version.
* Raw outputs go to ``<out>/<ID>/<run>/`` (``<run>`` = UTC stamp + short commit; ``pilot-...`` for pilots) with
  ``SHA256SUMS`` over every file; the committed evidence record ``crucible6/evidence/<ID>.json`` holds commit,
  config, seeds, procedure version, metrics, pass/fail per criterion, durations, hardware, dependency versions,
  the raw directory and the sha256 of its SHA256SUMS (the committed manifest). Pilots never write the evidence
  record (they write ``evidence.pilot.json`` beside their raw outputs). ``--quick`` (tests) implies ``--pilot``.
* Nothing here edits ACCEPTANCE_MANIFEST.json or EXPERIMENT_REGISTRY.json: status changes are proposed in
  docs/status/N.json and marked by the lead after independent review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import provenance as P
from .common import Context

REQUIREMENTS = {
    "E7": "Multiple agents can exchange signals, manipulate shared artifacts and persist records.",
    "E1": "A persistent world can run, checkpoint, restore and replay with equivalent state.",
    "E2": "Physical and material interactions obey declared invariants and resource accounting.",
    "E6": "Hidden-law structures can be generated outside the training structural distribution.",
    "E10": "Multiple world scales share validated semantics (M1 scope: reference vs batched JAX backend).",
    "E12": "Experiments resume reproducibly after process or machine interruption.",
    "E8": "A formal verification system accepts valid proofs and rejects invalid or circular evidence.",
    "E9": "Agent-produced science can be independently tested under unseen conditions.",
}


VERSIONS = {"E6": {"E6/v1": "proc_e6", "E6/v2": "proc_e6v2"},     # every other id has one version (proc_<id>)
            "E7": {"E7/v2": "proc_e7", "E7/v3": "proc_e7v3"},
            "E12": {"E12/v1": "proc_e12", "E12/v2": "proc_e12v2"}}
LATEST = {"E6": "E6/v2", "E7": "E7/v3", "E12": "E12/v1"}          # E12/v2 by --version until the lead registers it


def _module(ident: str, version: str | None = None):
    import importlib
    if ident in VERSIONS:
        version = version or LATEST[ident]
        if version not in VERSIONS[ident]:
            raise SystemExit(f"unknown procedure version {version!r} for {ident}: {sorted(VERSIONS[ident])}")
        return importlib.import_module(f"crucible6.evalx.{VERSIONS[ident][version]}")
    mod = importlib.import_module(f"crucible6.evalx.proc_{ident.lower()}")
    if version is not None and version != mod.VERSION:
        raise SystemExit(f"{ident} has only version {mod.VERSION}")
    return mod


def procedures_check(version: str) -> dict:
    text = P.PROCEDURES_MD.read_text() if P.PROCEDURES_MD.exists() else ""
    return {"path": str(P.PROCEDURES_MD.relative_to(P.REPO_DIR)) if P.PROCEDURES_MD.exists() else None,
            "sha256": hashlib.sha256(text.encode()).hexdigest() if text else None,
            "defines_version": f"`{version}`" in text}


def refusal(git: dict, proc: dict, version: str, pilot: bool) -> str | None:
    """Why an evidence (non-pilot) run must not start, or None."""
    if pilot:
        return None
    if git.get("commit") is None:
        return "cannot determine the git commit"
    if git.get("dirty") is None:
        return "cannot determine whether the tree is clean"
    if git["dirty"]:
        return f"the tree is dirty ({git['dirty_files'][:10]}); commit first or use --pilot"
    if not proc.get("defines_version"):
        return f"{P.PROCEDURES_MD} does not define procedure {version}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", choices=sorted(REQUIREMENTS))
    ap.add_argument("--out", default=str(P.DEFAULT_RAW_ROOT))
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--pilot", action="store_true", help="allow a dirty tree; never writes the evidence record")
    ap.add_argument("--quick", action="store_true", help="miniature scale for tests (implies --pilot)")
    ap.add_argument("--scale", choices=("full", "pilot", "quick"), default=None,
                    help="procedure scale; evidence records come only from full scale (pilot/quick imply --pilot)")
    ap.add_argument("--evidence-dir", default=str(P.EVIDENCE_DIR))
    ap.add_argument("--version", default=None, help="procedure version (default: the latest, e.g. E6/v2)")
    a = ap.parse_args(argv)
    scale = a.scale or ("quick" if a.quick else "full")
    pilot = a.pilot or scale != "full"
    ident = a.id
    mod = _module(ident, a.version)
    git = P.git_state()
    proc = procedures_check(mod.VERSION)
    why = refusal(git, proc, mod.VERSION, pilot)
    if not why and hasattr(mod, "check_prerequisites"):          # procedures with code prerequisites (E7/v2)
        why = mod.check_prerequisites(pilot)
    if why:
        print(f"refusing: {why}", file=sys.stderr)
        return 2
    stamp = P.utc_stamp()
    short = (git["commit"] or "nogit")[:9]
    run_name = f"{'pilot-' if pilot else ''}{scale + '-' if scale != 'full' else ''}{stamp}-{short}"
    if ident == "E7" and not pilot:                               # E7: acceptance/E7/<commit>/ (lead's layout)
        run_name = git["commit"] if not (Path(a.out) / ident / git["commit"]).exists() else f"{git['commit']}-{stamp}"
    raw_dir = Path(a.out) / ident / run_name
    raw_dir.mkdir(parents=True, exist_ok=False)
    ctx = Context(raw_dir=raw_dir, procs=a.procs, pilot=pilot, quick=scale == "quick", scale=scale)
    ctx.log(f"{ident} {mod.VERSION} commit {git['commit']} dirty={git['dirty']} pilot={pilot} -> {raw_dir}")
    hw = P.hardware()
    started, t0, c0 = P.utc_iso(), time.time(), P.cpu_seconds()
    res = mod.run(ctx)
    wall, cpu = time.time() - t0, P.cpu_seconds() - c0
    passed = all(c["pass"] for c in res["criteria"])
    P.write_json(raw_dir / "result.json", res)
    for c in res["criteria"]:
        ctx.log(f"  {c['id']}: {'PASS' if c['pass'] else 'FAIL'}  value={json.dumps(c['value'], default=str)[:300]}")
    ctx.log(f"{ident}: {'PASS' if passed else 'FAIL'} (wall {wall:.0f} s, cpu {cpu:.0f} s)")
    ctx.file_log = False
    sums_sha, n_files, n_bytes = P.write_sha256sums(raw_dir)
    top = sorted(p.name for p in raw_dir.iterdir() if p.is_file())
    record = {
        "schema": "crucible6.evidence/1",
        "id": ident,
        "kind": "engineering",
        "requirement": REQUIREMENTS[ident],
        "procedure": {"version": mod.VERSION, "definition": proc["path"], "procedures_md_sha256": proc["sha256"],
                      "procedures_md_git_blob": git["procedures_md_git_blob"],
                      "defined_in_procedures_md": proc["defines_version"]},
        "verdict": "PASS" if passed else "FAIL",
        "criteria": res["criteria"],
        "metrics": res["metrics"],
        "plan": res.get("plan"),
        "config": res.get("config"),
        "seeds": res.get("seeds"),
        "prerequisites": res.get("prerequisites"),
        "scope": res.get("scope"),
        "independence": res.get("independence"),
        "code": git,
        "dependency_versions": P.versions(),
        "hardware": dict(hw, loadavg_at_end=list(__import__("os").getloadavg())),
        "started_at": started,
        "finished_at": P.utc_iso(),
        "wall_s": round(wall, 1),
        "cpu_s": round(cpu, 1),
        "raw": {"dir": str(raw_dir), "sha256sums_sha256": sums_sha, "n_files": n_files, "bytes": n_bytes,
                "top_level_files": top},
        "failures": res.get("failures", []),
        "reproduction": (f"cd crucible6 && git checkout {git['commit']} && CUDA_VISIBLE_DEVICES='' "
                         f"OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c {hw['affinity']} "
                         f"/workspace/venvs/crucible/bin/python -m crucible6.evalx.accept {ident} --version "
                         f"{mod.VERSION} --procs {a.procs}"),
        "pilot": pilot,
        "scale": scale,
        "proposed_status": None if pilot else ("PASSED (pending independent review)" if passed else "FAILED"),
    }
    if pilot:
        P.write_json(raw_dir / "evidence.pilot.json", record)
    else:
        ev_path = Path(a.evidence_dir) / f"{ident}.json"
        if ev_path.exists():
            old = json.loads(ev_path.read_text())
            prev = old.pop("previous", [])
            prev.append({k: old.get(k) for k in ("verdict", "started_at", "code", "raw", "procedure")})
            record["previous"] = prev
        P.write_json(ev_path, record)
        ctx.log(f"evidence record -> {ev_path}")
    ctx.log(f"{ident}: {record['verdict']} raw {raw_dir} (SHA256SUMS sha256 {sums_sha[:16]})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
