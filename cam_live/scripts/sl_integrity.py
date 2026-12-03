"""Integrity audit of ServiceLab runs (LCL re-validation, 2026-12-03): provenance of the neural states and
correctness of the verified health labels, from the run's own records (no GPU, nothing modified).

    python cam_live/scripts/sl_integrity.py RUN_DIR [RUN_DIR ...] [--json OUT]

RUN_DIR: ``<root>/w<world>/<name>`` with ``<root>/w<world>/<name>.json`` next to it.

Per run:
* **start**: the warm-start source (resolved checkpoint path, id, the agent's decision count at save, model version,
  MANIFEST group hashes) and whether every loaded tensor equalled the source's (``tensors_at_start``).
* **per objective**: the trainable groups' hashes after the objective - from the record ``cmd_run`` writes since
  2026-12-03, else from the runtime's own checkpoint in ``obj<i>/checkpoints`` (written at the objective's end; its
  weights are byte-identical to the agent checkpoint saved after the same objective) - and which groups changed.
* **saved**: what ``agent_checkpoint`` (the path every earlier held-out arm loaded) really holds.
* **labels**: every verified ``servicelab.healthy.<c>`` outcome against the result of the action that issued it
  (events.jsonl: ``action_result`` status; a health query is only issued by an install that could change something,
  so status ok <=> the component was installed by that action). A failed install labelled healthy is the defect fixed
  on 2026-12-03 (the verifier answered from the state after the NEXT action).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

HEALTHY = "servicelab.healthy."
WEIGHT_GROUPS = ("experiential", "heads", "reward", "semantic_adapters")     # trainable; "buffers": adaptive state


def manifest(path: str) -> Optional[Dict[str, Any]]:
    p = os.path.realpath(path)
    f = os.path.join(p, "MANIFEST.json")
    if not os.path.isfile(f):
        return None
    with open(f) as fh:
        m = json.load(fh)
    d = re.search(r"decisions=(\d+)", str(m.get("notes", "")))
    return {"path": p, "checkpoint_id": m.get("checkpoint_id"), "decisions": int(d.group(1)) if d else None,
            "model_version": m.get("model_version"), "created_at": m.get("created_at"),
            "group_hashes": {k: v[:16] for k, v in (m.get("group_hashes") or {}).items()}}


def last_runtime_checkpoint(odir: str) -> Optional[Dict[str, Any]]:
    cks = sorted(glob.glob(os.path.join(odir, "checkpoints", "ckpt_*")))
    return manifest(cks[-1]) if cks else None


def label_audit(odir: str) -> Dict[str, Any]:
    res: Dict[str, Dict[str, Any]] = {}
    labels: List[Dict[str, Any]] = []
    f = os.path.join(odir, "events.jsonl")
    if not os.path.isfile(f):
        return {"missing": True}
    with open(f) as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            t, d = e.get("type"), e.get("data") or {}
            if t == "action_result":
                res[d.get("action_id", "")] = {"status": d.get("status"), "op": d.get("operation"),
                                               "detail": d.get("failure_detail", "")}
            elif t == "outcome":
                q, o = d.get("query") or {}, d.get("observation") or {}
                if str(q.get("metric", "")).startswith(HEALTHY):
                    labels.append({"action_id": d.get("action_id"), "metric": q["metric"], "value": o.get("value"),
                                   "status": o.get("status"), "verified": o.get("verified")})
    n = fp = fn = unk = unobs = 0
    examples = []
    for lb in labels:
        if lb["status"] != "observed" or lb["value"] is None:
            unobs += 1
            continue
        n += 1
        a = res.get(lb["action_id"] or "")
        if a is None:
            unk += 1
            continue
        truth = 1.0 if a["status"] == "ok" else 0.0
        if float(lb["value"]) != truth:
            if truth == 0.0:
                fp += 1
                if len(examples) < 3:
                    examples.append(f"{a['op']}: {a['detail'][:80]} -> labelled healthy")
            else:
                fn += 1
    return {"health_labels": n, "false_positive": fp, "false_negative": fn, "action_unknown": unk,
            "unobserved": unobs, "examples": examples}


def audit(run_dir: str) -> Dict[str, Any]:
    run_dir = os.path.abspath(run_dir.rstrip("/"))
    jf = run_dir + ".json"
    with open(jf) as fh:
        rec = json.load(fh)
    out: Dict[str, Any] = {"run": run_dir, "code": rec.get("code"), "plan": len(rec.get("plan", [])),
                           "objectives_done": len(rec.get("objectives", [])),
                           "learning": (rec.get("agent_settings") or {}).get("learning"),
                           "overrides": rec.get("overrides")}
    ini = rec.get("init_from") or {}
    rep = ini.get("report") or {}
    src = rep.get("source") or ini.get("path")
    out["start"] = {"given": ini.get("path"), "source": src, "checkpoint_id": rep.get("checkpoint_id"),
                    "manifest": manifest(src) if src else None,
                    "tensors_at_start": rep.get("tensors_at_start"), "new_tensors": len((rep.get("weights") or {})
                                                                                         .get("new", []) or [])}
    objs = []
    prev = None
    for i, r in enumerate(rec.get("objectives", [])):
        odir = os.path.join(run_dir, f"obj{i:02d}")
        rt = last_runtime_checkpoint(odir)
        if r.get("weights_after"):
            gh = {k: str(v)[:16] for k, v in r["weights_after"].items()}
            how = "recorded"
        elif rt:
            gh = rt["group_hashes"]
            how = "runtime checkpoint"
        else:
            gh, how = {}, "none"
        rt_dec = rt["decisions"] if rt else None
        if rt_dec is None:
            rt_dec = r.get("agent_decisions")
        if rt_dec is None:
            rt_dec = next((c.get("decisions") for c in reversed(r.get("runtime_checkpoints") or [])), None)
        changed = sorted(g for g in WEIGHT_GROUPS if prev is not None and gh and prev.get(g) != gh.get(g))
        sl = r.get("servicelab") or {}
        objs.append({"i": i, "feature": r.get("feature"), "achieved": sl.get("achieved"),
                     "n_actions": sl.get("n_actions"), "agent_decisions": rt_dec, "hashes_from": how,
                     "experiential": gh.get("experiential", "")[:8], "heads": gh.get("heads", "")[:8],
                     "changed_vs_previous": changed, "labels": label_audit(odir), "error": r.get("error")})
        prev = gh or prev
    out["objectives"] = objs
    first = next((o for o in objs if o["experiential"]), None)
    last = next((o for o in reversed(objs) if o["experiential"]), None)
    out["weights_changed_first_to_last"] = (first is not None and last is not None and
                                            (first["experiential"], first["heads"]) != (last["experiential"], last["heads"]))
    ck = os.path.join(run_dir, "agent_checkpoint")
    out["agent_checkpoint"] = manifest(ck) if os.path.isdir(ck) else None
    kept = sorted(glob.glob(os.path.join(run_dir, "agent_checkpoint_obj[0-9][0-9]")))
    out["kept_checkpoints"] = [dict(manifest(k) or {}, sidecar=_side(k)) for k in kept]
    out["integrity"] = rec.get("integrity")
    out["save_errors"] = rec.get("save_errors")
    tot = {k: sum(o["labels"].get(k, 0) for o in objs) for k in ("health_labels", "false_positive", "false_negative")}
    out["labels_total"] = tot
    return out


def _side(k: str) -> Optional[Dict[str, Any]]:
    f = k + ".provenance.json"
    if not os.path.isfile(f):
        return None
    with open(f) as fh:
        d = json.load(fh)
    return {x: d.get(x) for x in ("objectives_completed", "agent_decisions", "learning", "code")}


def summary_line(a: Dict[str, Any]) -> str:
    st = a["start"]
    m = st.get("manifest") or {}
    t = st.get("tensors_at_start") or {}
    ck = a.get("agent_checkpoint") or {}
    lt = a["labels_total"]
    return (f"{os.path.basename(a['run'])} (code {a['code']}, learning {a['learning']}): start "
            f"{m.get('checkpoint_id') or '-'} decisions={m.get('decisions')} "
            f"[{(m.get('group_hashes') or {}).get('experiential', '')[:8]}], tensors differing at start "
            f"{len(t.get('differ', []))}; weights changed during run: {a['weights_changed_first_to_last']}; "
            f"agent_checkpoint holds decisions={ck.get('decisions')}; health labels {lt['health_labels']}, "
            f"failed actions labelled healthy {lt['false_positive']}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    res = [audit(r) for r in a.runs]
    for x in res:
        print(summary_line(x))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
