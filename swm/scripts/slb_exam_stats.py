"""Compare two groups of world-model exam results (results/exam/*.json) with a paired, two-level bootstrap.

  python3 swm/scripts/slb_exam_stats.py --a banking_l2__slb_b2eq_swm_s{0,1,2}__glm-flash__mt32000 \
      --b banking_l2__slb_b2eq_notesc_s{0,1,2}__glm-flash__mt32000 --out results/exam_stats_....json

For each slice (adapt, general) it reports each group's mean accuracy over its memories and the difference A − B with
a 95% CI. Each bootstrap draw resamples memories within each group (with replacement) and resamples questions
(the same question ids for both groups, so the comparison is paired by question). Unanswered questions count as
wrong, as in the grader; their number is reported per file. Deterministic (fixed seed, sorted iteration).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    d = json.loads((ROOT / "results" / "exam" / f"{name}.json").read_text())
    return {"name": name, "correct": {r["qid"]: bool(r["correct"]) for r in d["rows"]},
            "slice": {r["qid"]: r["slice"] for r in d["rows"]},
            "answered": {r["qid"] for r in d["rows"] if r.get("answer")},
            "unanswered": d.get("unanswered", sum(1 for r in d["rows"] if not r.get("answer")))}


def mean_acc(group: list[dict], qids: list[str]) -> float:
    return 100 * sum(sum(m["correct"][q] for q in qids) / len(qids) for m in group) / len(group)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", nargs="+", required=True)
    p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--answered-only", action="store_true",
                   help="sensitivity: keep only questions every compared memory answered")
    a = p.parse_args()
    A, B = [load(n) for n in a.a], [load(n) for n in a.b]
    common = sorted(set.intersection(*(set(m["correct"]) for m in A + B)))
    if a.answered_only:
        common = [q for q in common if all(q in m["answered"] for m in A + B)]
    res = {"a": a.a, "b": a.b, "answered_only": a.answered_only, "unanswered": {m["name"]: m["unanswered"] for m in A + B}, "slices": {}}
    rng = random.Random(a.seed)
    for sl in ("adapt", "general"):
        qids = [q for q in common if A[0]["slice"][q] == sl]
        diffs = []
        for _ in range(a.boot):
            ga = [rng.choice(A) for _ in A]
            gb = [rng.choice(B) for _ in B]
            qs = [rng.choice(qids) for _ in qids]
            diffs.append(mean_acc(ga, qs) - mean_acc(gb, qs))
        diffs.sort()
        ma, mb = mean_acc(A, qids), mean_acc(B, qids)
        res["slices"][sl] = {"n_questions": len(qids), "a": round(ma, 1), "b": round(mb, 1), "diff": round(ma - mb, 1),
                             "ci95": [round(diffs[int(0.025 * a.boot)], 1), round(diffs[int(0.975 * a.boot) - 1], 1)],
                             "per_memory_a": [round(mean_acc([m], qids), 1) for m in A],
                             "per_memory_b": [round(mean_acc([m], qids), 1) for m in B]}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
