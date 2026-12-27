"""Compact public evidence from the raw records in runs/: every record of every job, long lists replaced by mean and count, row identifiers left out.

    python experiments/swm3/investigation/summary.py            writes results/swm3/investigation/HANDOFF_RESULTS.json"""
import datetime
import hashlib
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation"))
DROP = {"ids", "unit", "per_problem"}


FULL = ("inventor_", "remembering_")                                                         # registered comparisons: every score and count of every problem stays (R000006/F18)


def strict(x):
    """Numbers that are not finite become null and are counted, so that the file is JSON everywhere and a failure cannot look like a gap."""
    if isinstance(x, dict):
        bad = sorted(k for k, v in x.items() if isinstance(v, float) and not (v == v and abs(v) != float("inf")))
        return {**{k: None if k in bad else strict(v) for k, v in x.items()}, **({"not_finite": bad} if bad else {})}
    if isinstance(x, list):
        return [None if isinstance(v, float) and not (v == v and abs(v) != float("inf")) else strict(v) for v in x]
    return x


def small(x, keep=24):
    if isinstance(x, dict):
        return {k: small(v, keep) for k, v in x.items() if k not in DROP}
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, list):
        if len(x) > keep and all(isinstance(v, (int, float)) for v in x):
            f = [v for v in x if v == v and abs(v) != float("inf")]
            return {"n": len(x), "mean": round(sum(f) / max(1, len(f)), 5), "not_finite": len(x) - len(f)}
        if len(x) > keep:
            return {"n": len(x), "first": small(x[0], keep), "last": small(x[-1], keep)}
        return [small(v, keep) for v in x]
    return x


def main():
    out = {}
    for sub in ("runs", "runs/before_repair"):
        d = os.path.join(ROOT, sub)
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                raw = open(os.path.join(d, f), "rb").read()
                t = datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(d, f)), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                out[f"{sub}/{f[:-5]}"] = {"written": t, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "record": strict(json.loads(raw) if f.startswith(FULL) else small(json.loads(raw)))}
    p = os.path.join(ROOT, "HANDOFF_RESULTS.json")
    json.dump(out, open(p, "w"), indent=None, separators=(",", ":"), sort_keys=True, allow_nan=False)
    print(len(out), "records", os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
