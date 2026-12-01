"""Paired comparison of two ServiceLab evaluation record files with CAM Reuse / CAM Live's statistics
(``cam_live/scripts/lc_report.py``: per world the mean over its objectives, then the mean over worlds; cluster
bootstrap 95 % CI and exact sign-flip p over worlds).

usage: paired_report.py A_records.jsonl B_records.jsonl [--features train|test|all]   (reports B - A)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cam_live" / "scripts"))
from lc_report import boot_ci, signflip_p  # noqa: E402

TRAIN = {"user login", "full-text search", "file uploads", "background jobs"}


def per_world(path, feats):
    d = defaultdict(lambda: defaultdict(list))
    for l in open(path):
        r = json.loads(l)
        if feats == "train" and r["feature"] not in TRAIN or feats == "test" and r["feature"] in TRAIN:
            continue
        for k in ("achieved", "return", "chosen_progress", "decisions"):
            d[r["world"]][k].append(float(r[k]))
    return {w: {k: sum(v) / len(v) for k, v in m.items()} for w, m in d.items()}


def main():
    a, b = sys.argv[1], sys.argv[2]
    feats = sys.argv[sys.argv.index("--features") + 1] if "--features" in sys.argv else "all"
    A, B = per_world(a, feats), per_world(b, feats)
    ws = sorted(set(A) & set(B))
    out = {"worlds": len(ws), "features": feats}
    for k in ("achieved", "return", "chosen_progress", "decisions"):
        diffs = [B[w][k] - A[w][k] for w in ws]
        out[k] = {"A": round(sum(A[w][k] for w in ws) / len(ws), 4), "B": round(sum(B[w][k] for w in ws) / len(ws), 4),
                  "diff": round(sum(diffs) / len(diffs), 4), "ci95": [round(x, 4) for x in boot_ci(diffs)],
                  "p": round(signflip_p(diffs), 4), "worlds_B_better": sum(d > 0 for d in diffs),
                  "worlds_B_worse": sum(d < 0 for d in diffs)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
