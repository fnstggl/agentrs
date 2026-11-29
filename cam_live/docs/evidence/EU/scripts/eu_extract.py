"""EU: extract CAM's recorded experience (read-only copies of the experience stores) into one pickle per store.

Per executed record, in store order: the decision context window (items), the chosen action, its result (status,
failure class / detail, observation texts, result signature as the agent computes it), the returned items, every
candidate of the decision (rendered action, recorded prior / novelty / CAM prediction), and timestamps.

    python eu_extract.py OUT_DIR STORE.sqlite[=NAME] ...
"""
from __future__ import annotations

import os
import pickle
import shutil
import sys
import tempfile


def open_store(path):
    from cam_live.credit.replay import SqliteExperienceStore
    work = tempfile.mkdtemp(prefix="eu_store_")
    for suffix in ("", "-wal"):
        if os.path.exists(path + suffix):
            shutil.copyfile(path + suffix, os.path.join(work, "experience.sqlite" + suffix))
    if os.path.isdir(path + ".blobs"):
        shutil.copytree(path + ".blobs", os.path.join(work, "experience.sqlite.blobs"))
    return work, SqliteExperienceStore(os.path.join(work, "experience.sqlite"), durable=False)


def item_d(it):
    return {"kind": it.kind, "text": it.text or "", "ts": float(it.ts), "ref": it.ref, "trust": it.trust,
            "q": [(q.name, float(q.value), q.kind, q.unit, float(q.exposure)) for q in it.quantities],
            "spec": it.to_dict()}


def main(out_dir, specs):
    from cam_live.agent import CamLiveAgent
    from cam_live.predict.candidates import content_key
    os.makedirs(out_dir, exist_ok=True)
    for spec in specs:
        path, _, name = spec.partition("=")
        name = name or os.path.basename(os.path.dirname(os.path.dirname(path)))
        work, store = open_store(path)
        recs = sorted(store.all(), key=lambda r: (r.decision.ts, r.exp_id))
        rows, items = [], {}
        for r in recs:
            if r.result is None:
                continue
            ctx = store.items(r.context_item_refs, missing_ok=True)
            post = store.items(r.post_item_refs or [], missing_ok=True)
            for it in ctx + post:
                items.setdefault(it.ref, item_d(it))
            d = r.decision
            a = d.chosen
            cands = []
            for c in d.candidates:
                ex = c.extras or {}
                p_exec = next((p.dist.mean for p in c.predictions if p.query.metric == "action.succeeded"), None)
                cands.append({"spec": c.action.to_dict(), "action_id": c.action.action_id, "operation": c.action.operation,
                              "render": c.action.render(), "key": content_key(c.action),
                              "arguments": c.action.arguments, "feasible": bool(c.feasible),
                              "prior_logp": ex.get("prior_logp"), "prior_raw": ex.get("prior_raw"),
                              "novelty_logp": ex.get("novelty_logp"), "p_exec": p_exec,
                              "modality": c.action.modality, "level": c.action.level,
                              "provenance": c.action.provenance})
            res = r.result
            rows.append({
                "exp_id": r.exp_id, "objective_id": r.objective_id, "family": r.objective_family,
                "decision_id": d.decision_id, "ts": float(d.ts), "exploration": d.exploration,
                "goal_text": r.goal_text, "ctx": [it.ref for it in ctx], "post": [it.ref for it in post],
                "chosen": {"spec": a.to_dict(), "action_id": a.action_id, "operation": a.operation, "render": a.render(),
                           "key": content_key(a), "arguments": a.arguments, "modality": a.modality,
                           "level": a.level},
                "chosen_index": d.chosen_index, "probabilities": list(d.probabilities or []),
                "candidates": cands,
                "status": str(res.status), "failure_class": str(res.failure_class or ""),
                "failure_detail": str(res.failure_detail or ""), "verified": res.verified,
                "started": float(res.started or 0.0), "ended": float(res.ended or 0.0),
                "signature": CamLiveAgent.result_signature(res),
                "obs": [{"text": (o.text or "")[:4000], "q": [(q.name, float(q.value)) for q in o.quantities][:24]}
                        for o in res.observations],
                "outcomes": [(o.query_id, str(o.status), o.value, o.source) for o in r.outcomes],
            })
        with open(os.path.join(out_dir, name + ".pkl"), "wb") as f:
            pickle.dump({"name": name, "source": path, "rows": rows, "items": items}, f)
        print(name, len(rows), "records", len(items), "items", flush=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
