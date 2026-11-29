"""EU guard calibration, step 1: every slow adapter step in every learner log we have - applied / reverted / deferred /
skipped, which provider's held-out term vetoed it, the measured paired change vs its tolerance, the paired SE, the
chunk count, the floor, and the other providers' changes in the same step.

usage: eu_guard_scan.py OUT.json ROOT [ROOT ...]"""
import json
import os
import sys
from collections import Counter, defaultdict


def logs(roots):
    seen = set()
    for root in roots:
        for d, _, files in os.walk(root):
            for f in files:
                if f in ("learner_updates.jsonl", "learning_updates.jsonl"):
                    p = os.path.join(d, f)
                    rp = os.path.realpath(p)
                    if rp not in seen:
                        seen.add(rp)
                        yield p


def run_of(p):
    parts = p.split("/")
    for k in ("agent", "learner"):
        if k in parts:
            i = parts.index(k)
            return "/".join(parts[:i])
    return os.path.dirname(p)


def main():
    out, roots = sys.argv[1], sys.argv[2:]
    steps = {}
    for p in logs(roots):
        try:
            fh = open(p)
        except OSError:
            continue
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            d = r.get("data", r) if isinstance(r, dict) else {}
            if not isinstance(d, dict) or "slow" not in str(d.get("timescale", "")):
                continue
            uid = d.get("update_id") or f"{p}:{d.get('ts')}"
            if uid in steps:
                continue
            n = d.get("notes")
            if isinstance(n, str):
                try:
                    n = json.loads(n)
                except ValueError:
                    n = {}
            n = n or {}
            g = n.get("guard") or {}
            status = ("reverted" if g.get("reverted") else "applied" if g.get("accepted")
                      else "skipped" if n.get("skipped") or d.get("param_groups") == [] and not g else "other")
            why = n.get("skipped") or n.get("deferred") or ""
            if not g:
                status = "deferred" if "defer" in json.dumps(n)[:4000].lower() or n.get("deferred") else "skipped"
            by = g.get("by_provider") or {}
            prov = {k: {kk: v.get(kk) for kk in ("validation_before", "validation_after", "paired_change", "paired_se",
                                                   "n_chunks", "tolerance", "noise_tolerance", "min_tolerance",
                                                   "drift_before", "drift_after", "drift_bound", "accepted")}
                    for k, v in by.items()}
            steps[uid] = {"log": p, "run": run_of(p), "ts": d.get("ts"), "status": status, "why": str(why)[:200],
                          "reasons": g.get("reasons") or [], "providers": prov, "lr": (n.get("lr") or {}),
                          "step_scale": n.get("step_scale"), "delta": n.get("adapter_delta_norm"),
                          "grad_by_loss": n.get("adapter_grad_norm_by_loss"), "losses": d.get("losses"),
                          "skip_note": (n.get("skip") or n.get("reason") or n.get("note") or "")}
    rows = list(steps.values())
    c = Counter(r["status"] for r in rows)
    veto = Counter()
    for r in rows:
        if r["status"] == "reverted":
            for k, v in r["providers"].items():
                if v.get("accepted") is False:
                    veto[k] += 1
    by_run = defaultdict(Counter)
    for r in rows:
        by_run[r["run"]][r["status"]] += 1
    json.dump({"n": len(rows), "status": dict(c), "veto_by_provider": dict(veto),
               "by_run": {k: dict(v) for k, v in by_run.items()}, "steps": rows}, open(out, "w"), indent=1,
              default=str)
    print(len(rows), dict(c), "vetoes", dict(veto))
    for k, v in sorted(by_run.items()):
        print(" ", k.replace("/workspace/camlive/runs/cam_live/", "").replace(
            "/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/", "scratch/"), dict(v))


if __name__ == "__main__":
    main()
