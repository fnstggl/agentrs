"""Resumable experiment runner (PROTOCOL §4).

    python -m clr.evalx.runner run experiments/<EXP_ID>/manifest.json [--only REGEX] [--register]
    python -m clr.evalx.runner summarize experiments/<EXP_ID>/manifest.json

One cell = (exp_id, config, seed). Results go to results/<EXP_ID>/<config>__<seed label>/:
  cell.json (what was run), R.npz (R per split + masks + drift + references), items.npz (item-level outcomes and raw
  outputs at the learned and final rows), metrics.json (§11 A-H + flags), checks.json (purity, batch invariance,
  canaries, persistence, integrity, leakage audit, failures, routing, recovery), resources.json, env.json,
  curves.json, events.jsonl (progress), learner.log (learner stderr), and LAST, atomically, DONE.json — or
  FAILED.json (traceback + attempt) when the cell failed. ATTEMPTS.json is written BEFORE each attempt, so a killed
  runner counts as an attempt; a failed cell is retried at most once, then left failed. Finished cells are skipped.
Seeds: public dev seeds appear in results; sealed seeds are drawn from $CLR_SEALED_DIR and appear only as
commitments (clr.evalx.sealed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from typing import Any, Optional

import numpy as np

from . import registry as reg
from .evaluator import EvalConfig, EvalFailure, Evaluator, LearnerSpec
from .metrics import compute

MAX_ATTEMPTS = 2


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, bytes):
        return o.hex()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def write_json(path: str, obj: Any) -> str:
    tmp = f"{path}.tmp-{os.getpid()}"
    data = json.dumps(_jsonable(obj), indent=1, sort_keys=True).encode()
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def write_npz(path: str, arrays: dict) -> str:
    tmp = f"{path}.tmp-{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _resolve(ref: str):
    import importlib
    mod, _, qn = ref.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in qn.split("."):
        obj = getattr(obj, part)
    return obj


def sealed_coordinates(m: dict, cell: dict) -> tuple[str, str]:
    """(namespace, key) of a sealed draw. Default (evalx <= v1.3): per (exp_id, config) — every arm gets its own
    episodes. ``"sealed_seed_scope": "paired"`` (evalx v1.4): every cell of the manifest with sealed index k gets the
    SAME episode seed, so arms (and descriptor-removed / indistinguishable controls generated from the same seed) are
    paired; ``"sealed_namespace"`` lets a later manifest (e.g. a candidate arm registered after the baselines) share
    the seeds of an earlier one."""
    if m.get("sealed_seed_scope", "cell") == "paired":
        return str(m.get("sealed_namespace", m["exp_id"])), "paired"
    return m["exp_id"], cell["config"]


def resolve_tuned(ref: dict) -> dict:
    """Selected hyper-parameters of an arm from a tuning SELECTION file (written by the registered tuning procedure
    from dev-seed results only). Resolved in the evaluator process; path, sha256 and kwargs go into cell.json."""
    path = ref["path"] if os.path.isabs(ref["path"]) else os.path.join(reg.RESEARCH_ROOT, ref["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"tuning selection {ref['path']} does not exist yet (tuning not finished)")
    raw = open(path, "rb").read()
    sel = json.loads(raw)
    arm = ref["arm"]
    if arm not in sel.get("selected", {}):
        raise KeyError(f"arm {arm!r} not in {ref['path']}")
    return {"path": ref["path"], "sha256": hashlib.sha256(raw).hexdigest(), "arm": arm,
            "selection": sel["selected"][arm].get("config_id"), "kwargs": dict(sel["selected"][arm]["kwargs"])}


def blocked_reason(cell: dict) -> Optional[str]:
    """A cell that cannot start yet (missing tuning selection / candidate not READY) is skipped WITHOUT consuming an
    attempt and listed as blocked."""
    tf = cell["learner"].get("tuned_from")
    if tf:
        try:
            resolve_tuned(tf)
        except (FileNotFoundError, KeyError) as e:
            return str(e)
    ready = cell["learner"].get("requires_ready")
    if ready:
        p = ready if os.path.isabs(ready) else os.path.join(reg.RESEARCH_ROOT, ready)
        if not os.path.exists(p):
            return f"{ready} not present (candidate not READY)"
    return None


def cells_of(m: dict) -> list[dict]:
    """Expand manifest cells x seeds. Sealed seeds are indices here; drawn at run time."""
    out = []
    seeds = m["seeds"]
    for c in m["cells"]:
        cs = c.get("seeds", seeds)
        for s in cs.get("dev", []):
            out.append({**c, "seed_kind": "dev", "seed": int(s), "label": f"{c['config']}__s{s}"})
        for k in range(int(cs.get("sealed", 0))):
            out.append({**c, "seed_kind": "sealed", "seed": k, "label": f"{c['config']}__sealed{k}"})
    return out


def run_cell(m: dict, cell: dict, out_dir: str, manifest_sha: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    exp_id = m["exp_id"]
    ev_log = open(os.path.join(out_dir, "events.jsonl"), "a")

    def log(d: dict) -> None:
        ev_log.write(json.dumps(_jsonable({"t": time.time(), **d})) + "\n")
        ev_log.flush()

    seed_info: dict = {"kind": cell["seed_kind"]}
    store = None
    if cell["seed_kind"] == "sealed" or os.environ.get("CLR_SEALED_DIR"):
        from .sealed import SealedStore
        store = SealedStore()
    if cell["seed_kind"] == "sealed":
        ns, key = sealed_coordinates(m, cell)
        ep_seed, commit = store.draw(ns, key, cell["seed"])
        seed_info.update({"index": cell["seed"], "commitment": commit, "salt_id": store.salt_id,
                          "scope": m.get("sealed_seed_scope", "cell"), "namespace": ns})
        learner_seed = cell["seed"]
    else:
        ep_seed = cell["seed"]
        seed_info["seed"] = ep_seed
        learner_seed = ep_seed
    if store is not None:
        eval_seed = store.eval_rng_seed(exp_id, cell["label"])
        seed_info["evaluator_order_seed"] = "sealed (HMAC of the salt)"
    else:
        eval_seed = int.from_bytes(hashlib.sha256(f"evalx-order|{exp_id}|{cell['label']}".encode()).digest()[:8],
                                   "little")
        seed_info["evaluator_order_seed"] = "public hash of (exp_id, cell) — no $CLR_SEALED_DIR"
    epi = cell["episode"]
    episode = _resolve(epi["factory"])(seed=ep_seed, **(epi.get("kwargs") or {}))
    lk = dict(cell["learner"].get("kwargs") or {})
    tuned = None
    if cell["learner"].get("tuned_from"):
        tuned = resolve_tuned(cell["learner"]["tuned_from"])
        lk = {**tuned["kwargs"], **lk}                  # fixed cell kwargs (budgets, layout flags) win
    if cell["learner"].get("seed_from_cell", True):
        lk["seed"] = learner_seed
    spec = LearnerSpec(cell["learner"]["factory"], lk, cell["learner"].get("label", cell["config"]))
    cfg = EvalConfig.from_json(cell.get("eval", {}))
    log({"event": "cell_start", "label": cell["label"]})
    write_json(os.path.join(out_dir, "cell.json"), {
        "exp_id": exp_id, "manifest_sha256": manifest_sha, "label": cell["label"], "config": cell["config"],
        "seed": seed_info, "episode": epi, "learner": {"factory": spec.factory, "kwargs": spec.kwargs},
        "eval": cfg.to_json(), "negative_control": bool(cell.get("negative_control")),
        "tuned_from": None if tuned is None else {k: tuned[k] for k in ("path", "sha256", "arm", "selection")},
        "code_digest": reg.code_digest(), "evalx_digest": reg.evalx_digest(), "git": reg.git_state()})
    t0 = time.time()
    rec = Evaluator(episode, spec, cfg, eval_seed, log=log,
                    learner_log=os.path.join(out_dir, "learner.log")).run()
    met = compute(rec, cell.get("thresholds"))
    files = {}
    files["R.npz"] = write_npz(os.path.join(out_dir, "R.npz"), {
        **{f"R_{s}": rec["R"][s] for s in rec["R"]}, **{f"R0_{s}": rec["R0"][s] for s in rec["R0"]},
        "row_end": rec["row_end"], "row_segment": rec["row_segment"],
        "mask_learned": rec["masks"]["learned"], "mask_revised": rec["masks"]["revised"],
        "mask_failed": rec["masks"]["failed"], "drift_abs": rec["drift"]["abs"], "drift_rel": rec["drift"]["rel"],
        "drift_bitwise": rec["drift"]["bitwise"], "acq_lower_bound": rec["acq_lower_bound"],
        "chance": np.array([c["chance"] for c in rec["caps"]]),
        "learned_row": np.array([c["learned_row"] for c in rec["caps"]]),
        "fresh_diag": (rec["fresh"] or {}).get("diag", np.zeros(0)),
        "fresh_pre": (rec["fresh"] or {}).get("pre", np.zeros(0))})
    items = {"query_split": rec["query_index"]["split"], "query_cap": rec["query_index"]["cap"],
             "query_item": rec["query_index"]["item"]}
    for i, v in rec["items_learned"].items():
        items[f"learned_items_{i}"] = v
    for i, v in rec["final_items"].items():
        items[f"final_items_{i}"] = v
    for i, v in rec["learned_out"].items():
        items[f"learned_out_{i}"] = v
    if rec["final_out"] is not None:
        items["final_out"] = rec["final_out"]
    if rec["final_out_digests"] is not None:
        items["final_out_sha256_16"] = np.ascontiguousarray(rec["final_out_digests"]).view(np.uint8).reshape(-1, 16)
    files["items.npz"] = write_npz(os.path.join(out_dir, "items.npz"), items)
    files["metrics.json"] = write_json(os.path.join(out_dir, "metrics.json"), met)
    files["curves.json"] = write_json(os.path.join(out_dir, "curves.json"), {
        "curves": rec["curves"], "fresh_curves": (rec["fresh"] or {}).get("curves"),
        "prequential": rec.get("prequential") or []})
    files["checks.json"] = write_json(os.path.join(out_dir, "checks.json"), {
        k: rec.get(k) for k in ("rows", "canary", "persistence", "integrity", "audit", "failures", "routing",
                                "recovery", "setting", "control", "leak_channel_open", "caps", "adaptation",
                                "episode_protocol", "references")})
    files["resources.json"] = write_json(os.path.join(out_dir, "resources.json"), rec["resources"])
    from ..verify import numerical_env
    files["env.json"] = write_json(os.path.join(out_dir, "env.json"), {
        "evaluator": numerical_env(), "learner": rec["learner"]})
    write_json(os.path.join(out_dir, "DONE.json"), {"time": time.time(), "wall_s": time.time() - t0,
                                                     "files_sha256": files, "flags": met["flags"]})
    log({"event": "cell_done", "wall_s": time.time() - t0})
    ev_log.close()
    return met


def run_one(m: dict, c: dict, root: str, sha: str) -> str:
    """One cell with the resume / retry policy: "skipped" (DONE.json exists), "blocked" (cannot start yet; no attempt
    consumed), "done", or "failed" (after MAX_ATTEMPTS attempts; FAILED.json kept)."""
    d = os.path.join(root, c["label"])
    if os.path.exists(os.path.join(d, "DONE.json")):
        return "skipped"
    why = blocked_reason(c)
    if why:
        print(f"[blocked] {c['label']}: {why}", flush=True)
        return "blocked"
    os.makedirs(d, exist_ok=True)
    ap = os.path.join(d, "ATTEMPTS.json")
    attempts = json.load(open(ap))["attempts"] if os.path.exists(ap) else 0
    while attempts < MAX_ATTEMPTS:
        attempts += 1
        write_json(ap, {"attempts": attempts, "time": time.time()})
        try:
            if os.path.exists(os.path.join(d, "FAILED.json")):
                os.replace(os.path.join(d, "FAILED.json"), os.path.join(d, f"FAILED.attempt{attempts - 1}.json"))
            run_cell(m, c, d, sha)
            print(f"[done] {c['label']}", flush=True)
            return "done"
        except (Exception, EvalFailure) as e:  # noqa: B014
            write_json(os.path.join(d, "FAILED.json"), {
                "time": time.time(), "attempt": attempts, "error": f"{type(e).__name__}: {e}"[:2000],
                "traceback": traceback.format_exc()[-8000:],
                "partial_progress": "events.jsonl in this directory; no DONE.json => never reported as complete"})
            print(f"[fail attempt {attempts}] {c['label']}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return "done" if os.path.exists(os.path.join(d, "DONE.json")) else "failed"


def run_manifest(path: str, only: Optional[str] = None, registry: str = reg.DEFAULT_REGISTRY,
                 results_root: Optional[str] = None, auto_register: bool = False, actor: str = "EVAL-HARDEN") -> dict:
    m = reg.load_manifest(path)
    errs = reg.validate_manifest(m, runnable=True)
    if errs:
        raise SystemExit("invalid manifest:\n  " + "\n  ".join(errs))
    sha = reg.canonical_sha(m)
    cur = reg.current_manifest_sha(m["exp_id"], registry)
    if cur is None and auto_register:
        reg.register(path, registry, actor, runnable=True)
        cur = sha
    if cur is None:
        raise SystemExit(f"{m['exp_id']} is not registered: run `python -m clr.evalx.registry register {path}` "
                         "(and have it committed) before running")
    if cur != sha:
        raise SystemExit(f"manifest changed after registration ({cur[:12]} -> {sha[:12]}): record a deviation first")
    root = results_root or os.path.join(reg.RESEARCH_ROOT, "results", m["exp_id"])
    cells = [c for c in cells_of(m) if not only or re.search(only, c["label"])]
    reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "started", "manifest_sha256": sha,
                      "actor": actor, "cells": [c["label"] for c in cells], "pid": os.getpid()}, registry)
    summary = {"done": [], "failed": [], "skipped": [], "blocked": []}
    for c in cells:
        st = run_one(m, c, root, sha)
        summary[st].append(c["label"])
    if summary["failed"]:
        reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "failed", "manifest_sha256": sha,
                          "actor": actor, "failed_cells": summary["failed"]}, registry)
    elif only is None and not summary["blocked"] and all(
            os.path.exists(os.path.join(root, c["label"], "DONE.json")) for c in cells):
        reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "completed",
                          "manifest_sha256": sha, "actor": actor, "n_cells": len(cells)}, registry)
    summarize(path, results_root=root)
    return summary


SUMMARY_KEYS = [("C", "forgetting_mean"), ("C", "forgetting_worst"), ("C", "forgetting_worst_transient"),
                ("C", "bwt"), ("C", "final_mean"), ("D", "acquisition_mean"), ("D", "acquired_frac"),
                ("D", "ratio_to_fresh_acquisition"), ("D", "late_ratio_to_fresh"), ("D", "curve_auc_mean"),
                ("G", "forward_transfer_vs_fresh"), ("G", "novel_final_mean"), ("G", "novel_gain"),
                ("B", "final_drift_abs_max"), ("H", "per_query.rate"),
                ("M", "max_state_bytes"), ("M", "cpu_train_s"), ("M", "cpu_total_s")]


def _get(d: dict, sec: str, key: str):
    v = d.get(sec, {})
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def summarize(path: str, results_root: Optional[str] = None) -> dict:
    """Per config: per-seed values and mean with a two-sided 95% t-interval (clr.metrics.mean_ci)."""
    from ..metrics import mean_ci
    m = reg.load_manifest(path)
    root = results_root or os.path.join(reg.RESEARCH_ROOT, "results", m["exp_id"])
    by: dict = {}
    for c in cells_of(m):
        d = os.path.join(root, c["label"])
        st = "done" if os.path.exists(os.path.join(d, "DONE.json")) else (
            "failed" if os.path.exists(os.path.join(d, "FAILED.json")) else "missing")
        e = by.setdefault(c["config"], {"cells": {}, "metrics": {}})
        e["cells"][c["label"]] = st
        if st != "done":
            continue
        rp = os.path.join(d, "metrics.recomputed.json")
        met = json.load(open(rp))["metrics"] if os.path.exists(rp) else json.load(open(os.path.join(d, "metrics.json")))
        e.setdefault("flags", {})[c["label"]] = {k: v for k, v in met["flags"].items() if v}
        for sec, key in SUMMARY_KEYS:
            e["metrics"].setdefault(f"{sec}.{key}", {})[c["label"]] = _get(met, sec, key)
    for cfg, e in by.items():
        agg = {}
        for k, per in e["metrics"].items():
            vals = [v for v in per.values() if isinstance(v, (int, float))]
            mm, lo, hi = mean_ci(vals) if vals else (None, None, None)
            if len(vals) < 2:                      # clr.metrics.mean_ci returns (m, m, m) for n = 1: undefined
                lo = hi = None
            agg[k] = {"per_seed": per, "mean": mm, "ci95": [lo, hi], "n": len(vals)}
        e["metrics"] = agg
    write_json(os.path.join(root, "SUMMARY.json"), by)
    lines = [f"# {m['exp_id']} summary (generated from metrics.json files by clr.evalx.runner summarize)", "",
             "Mean [95% t-interval] over completed seeds; per-seed values in SUMMARY.json. Cells without DONE.json "
             "are not included and are listed as missing/failed.", ""]
    for cfg, e in by.items():
        lines.append(f"## {cfg}")
        lines.append("cells: " + ", ".join(f"{k}={v}" for k, v in e["cells"].items()))
        for k, a in e["metrics"].items():
            if a["mean"] is None:
                continue
            ci = f"[{a['ci95'][0]:.4g}, {a['ci95'][1]:.4g}]" if a["ci95"][0] is not None else "[n<2: no interval]"
            lines.append(f"- {k}: {a['mean']:.4g} {ci} (n={a['n']})")
        fl = {k: v for k, v in (e.get("flags") or {}).items() if v}
        if fl:
            lines.append("- flags: " + json.dumps(_jsonable(fl)))
        lines.append("")
    with open(os.path.join(root, "SUMMARY.md.tmp"), "w") as f:
        f.write("\n".join(lines))
    os.replace(os.path.join(root, "SUMMARY.md.tmp"), os.path.join(root, "SUMMARY.md"))
    return by


def load_record(cell_dir: str) -> dict:
    """Rebuild the evaluation record that clr.evalx.metrics.compute needs from a cell's raw artefacts (R.npz,
    items.npz, checks.json, curves.json, env.json, resources.json), so metrics can be regenerated from raw files."""
    z = np.load(os.path.join(cell_dir, "R.npz"))
    it = np.load(os.path.join(cell_dir, "items.npz"))
    chk = json.load(open(os.path.join(cell_dir, "checks.json")))
    cur = json.load(open(os.path.join(cell_dir, "curves.json")))
    env = json.load(open(os.path.join(cell_dir, "env.json")))
    res = json.load(open(os.path.join(cell_dir, "resources.json")))

    def nanify(a):
        return np.array([np.nan if v is None else v for v in a], float) if isinstance(a, list) else a

    fresh = None
    if len(z["fresh_diag"]):
        fresh = {"diag": z["fresh_diag"], "pre": z["fresh_pre"], "curves": cur.get("fresh_curves") or {}}
    rec = {
        "R": {k[2:]: z[k] for k in z.files if k.startswith("R_")},
        "R0": {k[3:]: z[k] for k in z.files if k.startswith("R0_")},
        "row_end": z["row_end"], "row_segment": z["row_segment"],
        "masks": {"learned": z["mask_learned"], "revised": z["mask_revised"], "failed": z["mask_failed"]},
        "caps": chk["caps"], "acq_lower_bound": z["acq_lower_bound"],
        "curves": {k: [[p[0], p[1], np.nan if p[2] is None else p[2]] for p in v] for k, v in cur["curves"].items()},
        "drift": {"abs": z["drift_abs"], "rel": z["drift_rel"], "bitwise": z["drift_bitwise"]},
        "items_learned": {int(k.rsplit("_", 1)[1]): it[k] for k in it.files if k.startswith("learned_items_")},
        "final_items": {int(k.rsplit("_", 1)[1]): it[k] for k in it.files if k.startswith("final_items_")},
        "fresh": fresh, "learner": env["learner"], "resources": res,
        **{k: chk.get(k) for k in ("rows", "canary", "persistence", "integrity", "audit", "failures", "routing",
                                   "recovery", "setting", "control", "leak_channel_open", "adaptation")},
    }
    rec["failures"] = rec["failures"] or []
    return rec


def remetric(path: str, results_root: Optional[str] = None) -> int:
    """Recompute metrics from raw artefacts with the CURRENT metrics code; writes metrics.recomputed.json next to
    the run-time metrics.json (which DONE.json checksums and which is never overwritten)."""
    m = reg.load_manifest(path)
    root = results_root or os.path.join(reg.RESEARCH_ROOT, "results", m["exp_id"])
    n = 0
    for c in cells_of(m):
        d = os.path.join(root, c["label"])
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        met = compute(load_record(d), c.get("thresholds"))
        write_json(os.path.join(d, "metrics.recomputed.json"), {"code_digest": reg.code_digest(), "time": time.time(),
                                                               "metrics": met})
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m clr.evalx.runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("manifest")
    r.add_argument("--only", default=None, help="regex on cell labels")
    r.add_argument("--registry", default=reg.DEFAULT_REGISTRY)
    r.add_argument("--results", default=None)
    r.add_argument("--register", action="store_true", help="register the manifest first if it is not registered")
    r.add_argument("--actor", default="EVAL-HARDEN", help="actor recorded in registry events")
    s = sub.add_parser("summarize")
    s.add_argument("manifest")
    s.add_argument("--results", default=None)
    rm = sub.add_parser("remetric", help="recompute metrics from raw artefacts (writes metrics.recomputed.json)")
    rm.add_argument("manifest")
    rm.add_argument("--results", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "remetric":
        print(f"recomputed {remetric(a.manifest, a.results)} cells")
        summarize(a.manifest, a.results)
        return 0
    if a.cmd == "run":
        out = run_manifest(a.manifest, a.only, a.registry, a.results, a.register, actor=a.actor)
        print(json.dumps(out, indent=1))
        return 1 if out["failed"] else 0
    summarize(a.manifest, a.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
