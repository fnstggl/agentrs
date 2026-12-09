"""Report generator (directive 26.6): reports/latest/ plus immutable per-experiment versions.

    out = generate(reports_root, D)                       # writes reports_root/latest/ (replaced atomically)
    generate(reports_root, D, snapshot=True)              # + reports_root/<experiment_id>/<stamp>/ per experiment
    export_standalone(reports_root / "latest", path)      # one offline HTML file (plotly.js and figures inlined)

Layout of a report directory: index.html, summary.md, metrics.json, benchmark_curves.csv, discovery_registry.jsonl,
retention_matrix.csv, architecture_comparison.csv, figures/<name>.png + .svg (G11: skill_hierarchy.svg), replays/,
MANIFEST.sha256 (sha256 of every other file, sorted paths). Output depends only on the records and `generated_at`:
the same inputs give byte-identical files (fixed figure ids, no embedded dates beyond generated_at, deterministic
resampling streams, matplotlib hash salt).

Versions are immutable: a version directory is written once under a temporary name and renamed; an existing one is
never modified. A new version is written only when the experiment's content digest (metrics.json without
generated_at) differs from its newest version's.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from . import discovery_replay
from . import engineering as ENG
from . import figures as G
from . import phase2 as P2
from . import skills as SK
from .dataset import ObservatoryData
from .discovery_dashboard import finite, render_index
from .figspec import FigureSpec, render_plotly, render_static

REPORT_FILES = ("index.html", "summary.md", "metrics.json", "benchmark_curves.csv", "discovery_registry.jsonl",
                "retention_matrix.csv", "architecture_comparison.csv", "architecture_coverage.csv")
PHASE2_COLS = ["figure", "experiment", "panel", "arm", "arm_label", "status", "target", "set", "metric", "mtype",
               "gap", "mean", "lo", "hi", "n_seeds", "n_worlds", "per_seed", "vs_init", "vs_init_lo", "vs_init_hi",
               "vs_random", "vs_random_lo", "vs_random_hi", "screen_pass", "delta"]
COVERAGE_COLS = ["experiment", "architecture", "family", "conditions", "runs", "seeds", "planned_budget",
                 "completed_min", "completed_max", "status", "in_progress", "evaluations", "verified_discoveries",
                 "measured"]
METRICS_SCHEMA = "crucible6.observatory.metrics/1"
PLOTLY_ASSET = "assets/plotly.min.js"
MAX_REPLAY_BYTES = 3_000_000


def _stamp(generated_at: str) -> str:
    return re.sub(r"[^0-9TZ]", "", generated_at.replace("+00:00", "Z"))[:16] or "unknown"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


# ------------------------------------------------------------------------------------------------ G11 svg
def skill_hierarchy_svg(spec: FigureSpec, D: ObservatoryData) -> bytes:
    W, H = 900, 520
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             'font-family="DejaVu Sans, sans-serif">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="12" y="24" font-size="15" fill="#191919">G11 {spec.title} [{spec.status}]</text>']
    if not spec.rows:
        msg = spec.panels[0].message if spec.panels else spec.status
        parts.append(f'<text x="{W // 2}" y="{H // 2}" font-size="22" text-anchor="middle" fill="#666666" '
                     f'font-weight="bold">{spec.status}</text>')
        parts.append(f'<text x="{W // 2}" y="{H // 2 + 28}" font-size="12" text-anchor="middle" fill="#666666">'
                     f'{_x(msg)}</text>')
    else:
        nodes = {r.get("skill_id", str(i)): r for i, r in enumerate(spec.rows)}
        depth = {}

        def d(k, seen=()):
            if k in depth:
                return depth[k]
            ps = [p for p in (nodes[k].get("parents") or []) if p in nodes and p not in seen]
            depth[k] = 0 if not ps else 1 + max(d(p, seen + (k,)) for p in ps)
            return depth[k]
        for k in nodes:
            d(k)
        layers = {}
        for k in sorted(nodes):
            layers.setdefault(depth[k], []).append(k)
        pos = {}
        nl = max(layers) + 1
        for lv, ks in layers.items():
            for i, k in enumerate(ks):
                pos[k] = (60 + (W - 120) * (i + 1) / (len(ks) + 1), 70 + (H - 140) * lv / max(1, nl - 1))
        for k, n in nodes.items():
            for p in n.get("parents") or []:
                if p in pos:
                    (x1, y1), (x2, y2) = pos[p], pos[k]
                    parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#c2c2c2" '
                                 'stroke-width="2"/>')
        for k, (x, y) in pos.items():
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#257de0"/><text x="{x:.1f}" y="{y + 24:.1f}" '
                         f'font-size="10" text-anchor="middle" fill="#191919">{_x(k)}</text>')
    parts.append("</svg>")
    return "\n".join(parts).encode()


def _x(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------------------------------------------------------ tables
def _csv(rows: list, cols: list) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return buf.getvalue().encode()


CURVE_COLS = ["source", "experiment_id", "run_id", "architecture", "family", "condition", "learner_seed", "phase",
              "record", "kind", "checkpoint_id", "agent_environment_transitions", "environment_ticks",
              "wall_clock_seconds", "cpu_seconds", "gpu_seconds", "gradient_updates", "metric", "value", "ci_lo",
              "ci_hi", "n_seeds", "n_worlds", "label"]


def benchmark_rows(D: ObservatoryData) -> list:
    rows = []
    for r in D.runs:
        if r.header is None:
            continue
        a = r.header["architecture"]
        base = {"source": "telemetry", "experiment_id": r.experiment_id, "run_id": r.run_id,
                "architecture": f"{a['name']}@{a['version']}", "family": a["family"],
                "condition": r.header["condition"], "learner_seed": r.header.get("learner_seed"),
                "phase": r.header["phase"]}
        ck = {c["checkpoint_id"]: c["counters"] for c in r.by_type("checkpoint")}
        for rec in r.records:
            rt = rec["record_type"]
            if rt in ("accounting", "checkpoint", "run_end"):
                c = rec["counters"]
                rows.append({**base, "record": rt, "checkpoint_id": rec.get("checkpoint_id"),
                             **{k: c.get(k) for k in CURVE_COLS if k in c}, "metric": "", "value": ""})
                for m, v in (rec.get("metrics") or {}).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        rows.append({**base, "record": rt, "agent_environment_transitions":
                                     c.get("agent_environment_transitions"), "metric": m, "value": v})
            elif rt == "evaluation":
                c = ck.get(rec.get("checkpoint_id")) or {}
                for m, v in rec["metrics"].items():           # per-type detail and book-keeping stay in the record
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and G.display_metric(m):
                        rows.append({**base, "record": rt, "kind": rec["kind"], "checkpoint_id": rec.get("checkpoint_id"),
                                     "agent_environment_transitions": rec.get("at_agent_environment_transitions"),
                                     "wall_clock_seconds": c.get("wall_clock_seconds"),
                                     "cpu_seconds": c.get("cpu_seconds"), "metric": m, "value": v,
                                     "n_worlds": len(rec.get("per_world") or []) or None})
    for h in D.historical:
        if "error" in h:
            continue
        for arm, v in (h.get("arms") or {}).items():
            rows.append({"source": "HISTORICAL", "experiment_id": h["experiment_id"], "run_id": f"{h['id']}:{arm}",
                         "architecture": h["architecture"], "family": "ppo_rnn", "condition": arm,
                         "phase": h["original_phase"], "record": "evaluation", "kind": "competence",
                         "metric": v["metric"], "value": v["mean"], "ci_lo": v["lo"], "ci_hi": v["hi"],
                         "n_seeds": v["n_seeds"], "n_worlds": v["n_worlds"], "label": "HISTORICAL"})
        for run in h.get("runs") or []:
            for p in run["points"]:
                for m in ("ep_len", "ep_chem_net"):
                    rows.append({"source": "HISTORICAL", "experiment_id": h["experiment_id"],
                                 "run_id": f"{h['id']}:{run['run']}", "architecture": h["architecture"],
                                 "family": "ppo_rnn", "condition": f"ent {run['ent_coef']}",
                                 "learner_seed": run["seed"], "phase": h["original_phase"], "record": "evaluation",
                                 "kind": "competence", "agent_environment_transitions": p["agent_steps"],
                                 "metric": m, "value": p[m], "label": "HISTORICAL development"})
    return rows


def _fig_rows(figs, gid) -> list:
    for f in figs:
        if f.gid == gid:
            return f.rows
    return []


# ------------------------------------------------------------------------------------------------ metrics / summary
def metrics_doc(D: ObservatoryData, figs: list) -> dict:
    runs = []
    for r in D.runs:
        h = r.header or {}
        runs.append({"run_id": r.run_id, "path": str(r.path), "experiment_id": r.experiment_id,
                     "architecture": h.get("architecture"), "condition": h.get("condition"),
                     "learner_seed": h.get("learner_seed"), "phase": h.get("phase"), "status": r.status,
                     "counters": r.latest_counters(), "n_records": len(r.records),
                     "n_checkpoints": len(r.by_type("checkpoint")), "n_evaluations": len(r.by_type("evaluation")),
                     "discovery_protocol": G.in_discovery_protocol(D, r),
                     "verified_discoveries": len(G.dedup_events(G.verified_for(D, r)))
                     if G.in_discovery_protocol(D, r) else None,
                     "telemetry_ok": r.ok, "chain_errors": r.chain_errors[:20], "invalid_lines": len(r.invalid_lines),
                     "torn_lines": len(r.torn_lines)})
    hist = []
    for x in D.historical:
        if "error" in x:
            hist.append({"id": x.get("id"), "error": x["error"]})
            continue
        hist.append({k: x.get(k) for k in ("id", "experiment_id", "label", "category", "title", "original_phase",
                                           "verdict", "registry_status", "decision_log", "classification",
                                           "not_a_discovery", "recomputed_matches_decision", "acceptance")}
                    | {"arms": {a: {k: v.get(k) for k in ("mean", "lo", "hi", "n_seeds", "n_worlds", "learner_seeds",
                                                         "per_seed", "decision_mean", "ep_len_mean")}
                                for a, v in (x.get("arms") or {}).items()},
                       "evidence": x.get("evidence")})
    doc = {"schema": METRICS_SCHEMA, "generated_at": D.generated_at, "source_commit": D.source_commit,
           "telemetry_roots": D.telemetry_roots,
           "headline": {"verified_discoveries": len(D.verified_discoveries),
                        "unverified_candidates": len(D.open_candidates),
                        "excluded_registry_records": len(D.excluded_records),
                        "verified_registry": D.verified.production_paths or "absent",
                        "candidate_registry": D.candidates.production_paths or "absent",
                        "excluded_registry_stores": D.verified.excluded_paths + D.candidates.excluded_paths,
                        "runs_with_run_records": len(D.runs),
                        "discovery_protocol_runs": sum(1 for r in D.runs if G.in_discovery_protocol(D, r)),
                        "in_progress": sum(1 for r in D.runs if r.end is None),
                        "ended": sum(1 for r in D.runs if r.end is not None),
                        "historical_entries": sum(1 for h in D.historical if "error" not in h),
                        "excluded_smoke_or_fixture_run_records": len(getattr(D, "excluded_telemetry", []) or [])},
           "figures": [{"gid": f.gid, "file": f.filename, "title": f.title, "status": f.status,
                        "panels": [{"title": p.title, "status": p.status, "message": p.message} for p in f.panels],
                        "caption": f.caption, "notes": f.notes, "rows": f.rows} for f in figs],
           "runs": runs, "historical": hist, "architecture_coverage": G.coverage(D),
           "engineering": ENG.summary(getattr(D, "engineering", None)),
           "phase2": P2.summary(D),
           "skills": SK.summary(getattr(D, "skills", None)),
           "universes": [{k: u.get(k) for k in ("path", "run_id", "experiment_id", "universe", "epochs",
                                                "evidence_class", "root_kind")} for u in getattr(D, "universes", [])],
           "honesty": {"not_measured": "null / NOT MEASURED", "in_progress": "IN PROGRESS until run_end",
                       "zero": "0 verified discoveries is displayed as 0",
                       "historical": "HISTORICAL entries are not discoveries under D0-D5"}}
    doc = finite(doc)
    body = json.dumps({k: v for k, v in doc.items() if k != "generated_at"}, sort_keys=True, default=str)
    doc["content_digest"] = hashlib.sha256(body.encode()).hexdigest()
    return doc


def summary_md(D: ObservatoryData, figs: list, doc: dict) -> str:
    h = doc["headline"]
    L = ["# Crucible Superlearning Observatory: summary", "",
         f"Generated {D.generated_at} from records only (source commit `{(D.source_commit or 'unknown')[:12]}`).", "",
         f"* **Verified discoveries (D1-D5): {h['verified_discoveries']}**",
         f"* Unverified candidates: {h['unverified_candidates']}",
         f"* Verified registry: {'present' if D.verified.present else 'absent'}; candidate registry: "
         f"{'present' if D.candidates.present else 'absent'}",
         f"* Runs with run records: {h['runs_with_run_records']} ({h['in_progress']} IN PROGRESS, {h['ended']} ended); "
         f"under the D0-D5 discovery protocol: {h['discovery_protocol_runs']}", f"* Historical entries: {h['historical_entries']} (labelled HISTORICAL; none is a "
         "verified discovery)", "", "## Runs", ""]
    if D.runs:
        L += ["| run | experiment | architecture | seed | status | transitions | verified |", "|---|---|---|---|---|---|---|"]
        for r in doc["runs"]:
            a = r["architecture"] or {}
            t = r["counters"].get("agent_environment_transitions")
            v = r["verified_discoveries"]
            L.append(f"| {r['run_id']} | {r['experiment_id']} | {a.get('name')} ({a.get('family')}) | "
                     f"{r['learner_seed']} | {r['status']} | {'NOT MEASURED' if t is None else f'{t:,}'} | "
                     f"{'NOT MEASURED (not a discovery-protocol run)' if v is None else v} |")
    else:
        L.append("No run has emitted a run record yet.")
    L += ["", "## Figures", "", "| figure | status | file |", "|---|---|---|"]
    for f in figs:
        L.append(f"| {f.gid} {f.title} | {f.status} | figures/{f.filename}.{'svg' if f.svg_only else 'png'} |")
    L += ["", "## Historical evidence (HISTORICAL)", ""]
    for x in D.historical:
        if "error" in x:
            L.append(f"* {x.get('id')}: import error {x['error']}")
            continue
        L.append(f"* **{x['id']}** ({x['original_phase']}): {x['title']}. Verdict {x['verdict']}. "
                 f"{x.get('not_a_discovery', '')} DECISION_LOG {', '.join(x.get('decision_log', []))}.")
    L += ["", "Every unmeasured value is NOT MEASURED; running experiments are IN PROGRESS. Data: metrics.json, "
          "benchmark_curves.csv, architecture_comparison.csv, retention_matrix.csv, discovery_registry.jsonl. "
          "Integrity: MANIFEST.sha256.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ writing
def plotly_js() -> str | None:
    try:
        from plotly.offline import get_plotlyjs
    except ImportError:
        return None
    return get_plotlyjs()


def write_manifest(d: Path) -> bytes:
    lines = []
    for p in sorted(x for x in d.rglob("*") if x.is_file() and x.name != "MANIFEST.sha256"):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(d).as_posix()}")
    data = ("\n".join(lines) + "\n").encode()
    (d / "MANIFEST.sha256").write_bytes(data)
    return data


def verify_manifest(d: Path) -> list:
    """[] when every listed file matches and no unlisted file exists; else the problems."""
    d = Path(d)
    listed = {}
    for line in (d / "MANIFEST.sha256").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        listed[rel] = sha
    probs = []
    for rel, sha in listed.items():
        p = d / rel
        if not p.is_file():
            probs.append(f"missing {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            probs.append(f"mismatch {rel}")
    for p in d.rglob("*"):
        if p.is_file() and p.name != "MANIFEST.sha256" and p.relative_to(d).as_posix() not in listed:
            probs.append(f"unlisted {p.relative_to(d).as_posix()}")
    return probs


def _copy_replays(replay_dirs, dest: Path) -> list:
    links, index = [], []
    dest.mkdir(parents=True, exist_ok=True)
    for d in replay_dirs or []:
        d = Path(d)
        if not d.is_dir():
            continue
        idx = {}
        if (d / "index.json").is_file():
            idx = {x.get("file"): x for x in json.loads((d / "index.json").read_text()).get("replays", [])}
        for p in sorted(d.glob("*.html")):
            meta = idx.get(p.name, {})
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            ent = {"file": p.name, "title": meta.get("title", p.stem), "label": meta.get("label", ""),
                   "sha256": sha, "bytes": p.stat().st_size}
            if p.stat().st_size <= MAX_REPLAY_BYTES:
                shutil.copyfile(p, dest / p.name)
                links.append({"href": f"replays/{p.name}", "title": ent["title"], "label": ent["label"]})
            else:
                ent["external"] = "too large for git: archive to a pre-release and record its manifest"
            index.append(ent)
    (dest / "index.json").write_text(json.dumps({"schema": "crucible6.observatory.replays/1", "replays": index},
                                                indent=1, sort_keys=True) + "\n")
    return links


def write_report(d: Path, D: ObservatoryData, figs: list, plotly_rel: str | None, replay_dirs=()) -> dict:
    """Write one complete report directory at d (must not exist)."""
    fig_dir = d / "figures"
    fig_dir.mkdir(parents=True)
    fig_files, fragments = {}, {}
    for f in figs:
        if f.svg_only:
            (fig_dir / f"{f.filename}.svg").write_bytes(skill_hierarchy_svg(f, D))
            fig_files[f.gid] = {"svg": f"figures/{f.filename}.svg"}
            continue
        out = render_static(f)
        for fmt, data in out.items():
            (fig_dir / f"{f.filename}.{fmt}").write_bytes(data)
        fig_files[f.gid] = {fmt: f"figures/{f.filename}.{fmt}" for fmt in out}
        if plotly_rel is not None and any(not p.empty for p in f.panels):
            fragments[f.gid] = render_plotly(f, f"plot-{f.gid}")
    links = _copy_replays(replay_dirs, d / "replays")
    rx = discovery_replay.build(D, d / "replays", extra_roots=replay_dirs)
    tag = f'<script src="{plotly_rel}"></script>' if plotly_rel else ""
    (d / "index.html").write_text(render_index(D, figs, fragments, fig_files, tag, links, replay_index=rx))
    doc = metrics_doc(D, figs)
    (d / "metrics.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    (d / "summary.md").write_text(summary_md(D, figs, doc))
    (d / "benchmark_curves.csv").write_bytes(_csv(benchmark_rows(D), CURVE_COLS))
    regs = sorted(D.candidates.records + D.verified.records, key=lambda x: (x["_store"], str(x["discovery_id"])))
    (d / "discovery_registry.jsonl").write_text("".join(json.dumps(finite(x), sort_keys=True, default=str) + "\n"
                                                        for x in regs))
    (d / "retention_matrix.csv").write_bytes(_csv(_fig_rows(figs, "G07"), ["run_id", "capability", "transitions",
                                                                           "competence", "label"]))
    if any(f.gid == "ENG-G07" for f in figs):
        (d / "engineering_retention_matrix.csv").write_bytes(_csv(
            _fig_rows(figs, "ENG-G07"), ["run_id", "capability", "transitions", "competence", "label"]))
    (d / "architecture_comparison.csv").write_bytes(_csv(
        _fig_rows(figs, "G09"), ["experiment", "historical", "metric", "group", "arm", "matched_budget", "mean", "lo",
                                 "hi", "n_seeds", "n_worlds", "method", "completed"]))
    (d / "architecture_coverage.csv").write_bytes(_csv(G.coverage(D), COVERAGE_COLS))
    p2rows = [r for f in figs if f.gid.startswith("P2-") for r in f.rows]
    if p2rows:
        (d / "phase2_comparisons.csv").write_bytes(_csv(p2rows, PHASE2_COLS))
    write_manifest(d)
    return doc


def _replace_dir(tmp: Path, final: Path) -> None:
    if final.exists():
        old = final.with_name(final.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        os.rename(final, old)
        os.rename(tmp, final)
        shutil.rmtree(old)
    else:
        os.rename(tmp, final)


def _latest_version(exp_dir: Path):
    vs = sorted(p for p in exp_dir.iterdir() if p.is_dir() and not p.name.startswith(".")) if exp_dir.is_dir() else []
    return vs[-1] if vs else None


def subset(D: ObservatoryData, experiment_id: str) -> ObservatoryData:
    runs = D.runs_for(experiment_id)
    ids = {r.run_id for r in runs}
    import dataclasses
    mine = lambda x: x.get("learner_id") in ids or str(x.get("learner_id") or "").startswith(experiment_id + "/")  # noqa
    keep = lambda st: dataclasses.replace(st, records=[x for x in st.records if mine(x)])  # noqa
    return dataclasses.replace(D, runs=runs, historical=[], candidates=keep(D.candidates), verified=keep(D.verified),
                               universes=[u for u in D.universes if u.get("experiment_id") == experiment_id],
                               engineering=None, skills=None)


def _tree_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in Path(d).rglob("*") if p.is_file()) if Path(d).is_dir() else 0


def _parse_time(s: str):
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def generate(reports_root, D: ObservatoryData, snapshot: bool = False, write_latest: bool = True,
             plotly: bool = True, replay_dirs=(), snapshot_min_interval_s: float = 0.0,
             versions_max_bytes: int | None = None) -> dict:
    """`snapshot_min_interval_s`: a new immutable version of an experiment is written when its content changed AND
    (a run of it ended since its newest version, or that version is at least this old); 0 = on every change.
    `versions_max_bytes`: no new version once the reports root holds this many bytes (reported, never pruned)."""
    root = Path(reports_root)
    root.mkdir(parents=True, exist_ok=True)
    result = {"latest": None, "versions": [], "versions_skipped": []}
    if write_latest:
        figs = G.build_all(D) + ENG.build_engineering(getattr(D, "engineering", None))
        tmp = Path(tempfile.mkdtemp(prefix=".latest-", dir=root))
        os.rmdir(tmp)
        write_report(tmp, D, figs, "../assets/plotly.min.js" if plotly else None, replay_dirs)
        _replace_dir(tmp, root / "latest")
        result["latest"] = str(root / "latest")
    if snapshot:
        for exp in D.experiments:
            if exp.startswith("UNSPECIFIED"):
                continue                                  # versions are kept for declared experiments only
            sub = subset(D, exp)
            figs = G.build_all(sub)
            exp_dir = root / _safe(exp)
            prev = _latest_version(exp_dir)
            doc = metrics_doc(sub, figs)
            if prev is not None and (prev / "metrics.json").is_file():
                pdoc = json.loads((prev / "metrics.json").read_text())
                if pdoc.get("content_digest") == doc["content_digest"]:
                    continue
                t0, t1 = _parse_time(pdoc.get("generated_at")), _parse_time(D.generated_at)
                ended_changed = (pdoc.get("headline") or {}).get("ended") != doc["headline"]["ended"]
                if snapshot_min_interval_s and not ended_changed and t0 and t1 and \
                        (t1 - t0).total_seconds() < snapshot_min_interval_s:
                    result["versions_skipped"].append({"experiment": exp, "reason": "min interval"})
                    continue
            if versions_max_bytes is not None and _tree_bytes(root) >= versions_max_bytes:
                result["versions_skipped"].append({"experiment": exp, "reason": f"reports root at or above "
                                                                                  f"{versions_max_bytes:,} bytes"})
                continue
            final = exp_dir / _stamp(D.generated_at)
            if final.exists():
                continue                                  # immutable: never rewritten
            exp_dir.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=".v-", dir=exp_dir))
            os.rmdir(tmp)
            write_report(tmp, sub, figs, "../../assets/plotly.min.js" if plotly else None)
            os.rename(tmp, final)
            result["versions"].append(str(final))
    return result


def write_plotly_asset(reports_root) -> Path | None:
    js = plotly_js()
    if js is None:
        return None
    p = Path(reports_root) / PLOTLY_ASSET
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.read_text() != js:
        p.write_text(js)
    return p


SNAPSHOT_NOTE = ("<div class='banner' id='snapshot-note'><b>Single-file snapshot</b> of reports/latest generated "
                 "{gen}. Every number comes from the run records, registries and committed evidence it names; this "
                 "file is a copy for convenient viewing, never the data store. {mode} Links to per-figure files, "
                 "data files and replay pages work only on the Observatory server.</div>")


def _standalone_page(d: Path, interactive: bool) -> str:
    page = (d / "index.html").read_text()
    js = plotly_js() if interactive else None
    if js:
        page = re.sub(r'<script src="[^"]*plotly[^"]*"></script>', lambda m: f"<script>{js}</script>", page)
    else:                                         # static mode: no plotly.js; figures fall back to their SVG images
        page = re.sub(r'<script src="[^"]*plotly[^"]*"></script>', "", page)
        page = re.sub(r'<div class="interactive" style="display:none">.*?</div><img class="static"',
                      '<img class="static"', page, flags=re.S)

    def embed(m):
        rel = m.group(1)
        p = d / rel
        if not p.is_file():
            return m.group(0)
        mime = "image/svg+xml" if rel.endswith(".svg") else "image/png"
        return f'src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"'
    page = re.sub(r'src="(figures/[^"]+)"', embed, page)
    gen = ""
    try:
        gen = json.loads((d / "metrics.json").read_text()).get("generated_at") or ""
    except (OSError, ValueError):
        pass
    mode = ("Interactive charts use the inlined plotly.js." if js else
            "Static figures only (plotly.js omitted to keep the file small; the interactive comparison views need "
            "the Observatory server).")
    note = SNAPSHOT_NOTE.format(gen=html_escape(gen), mode=mode)
    return page.replace("<main>", "<main>" + note, 1)


def html_escape(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_standalone(report_dir, out_path, max_bytes: int | None = None) -> Path:
    """One offline HTML file: plotly.js inlined, every figure image embedded as a data URI (replay pages are separate
    self-contained files and are not embedded). With `max_bytes`, a page that would exceed it is written in static
    mode (no plotly.js; SVG figures). Written atomically (temporary file + rename)."""
    d = Path(report_dir)
    page = _standalone_page(d, interactive=True)
    if max_bytes is not None and len(page.encode()) > max_bytes:
        page = _standalone_page(d, interactive=False)
    if max_bytes is not None and len(page.encode()) > max_bytes:
        raise ValueError(f"standalone export is {len(page.encode()):,} bytes even without plotly.js "
                         f"(limit {max_bytes:,})")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(page)
    os.replace(tmp, out)
    return out
