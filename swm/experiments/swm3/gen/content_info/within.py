"""content_info (c'''): WHERE does content-level information about a family's solution exist? Within the family's own
proposals. Experimenter only, free.

For each held-out family with a correct program P* (Haiku's where it exists, else Opus's), every WRONG proposal w of
the same family (no-knowledge arms, both models) is compared with P*:
  info(w -> P*) = (bits(P*) - bits(P* | zdict = w)) / bits(P*)      and the share of P*'s >=10 / >=20-node sub-trees in w
against a baseline of wrong proposals of OTHER families (same arms, length-matched by sampling). Then, within the
family: does the partial credit the learner CAN see (mean pair_score on the examples available) rank wrong proposals
by how much of P* they contain (Spearman, family-clustered)? This bounds what a within-family recombination / partial-
credit-guided search could exploit (content that is family-local, not transferred).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compress as C  # noqa: E402


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rk(x), rk(y)
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return num / den if den else 0.0


def sim(pstar: str, w: str) -> dict:
    pb = pstar.encode()
    b0 = C.zbits(pb)
    b1 = C.zbits(pb, w.encode()[-32768:])
    out = {"info": (b0 - b1) / b0}
    for m in (10, 20):
        ts = C.unit_sub(pstar, m)
        out[f"ast{m}"] = len(ts & C.unit_sub(w, m)) / len(ts) if ts else 0.0
    return out


def main() -> None:
    rows, targets, *_ = C.load()
    rng = random.Random(9)
    wrong = defaultdict(list)
    for r in rows:
        if r["arm"] in C.CLEAN_ARMS and r["ctext"] and r.get("parse_ok") and not r["correct"]:
            wrong[r["fam"]].append(r)
    same, other, rho, top_bot = {}, {}, {}, {}
    for f, ts in targets.items():
        t0 = next((t for t in ts if t["model"] == "haiku"), ts[0])
        pstar = t0["ctext"]
        ws = [w for w in wrong[f] if (w["run"], w["step"]) != (t0["run"], t0["step"])]   # no lineage of P* itself
        if len(ws) < 8:
            continue
        ws = rng.sample(ws, min(60, len(ws)))
        s_same = [sim(pstar, w["ctext"]) for w in ws]
        oth = [w for g, v in wrong.items() if g != f for w in v]
        s_oth = [sim(pstar, w["ctext"]) for w in rng.sample(oth, 60)]
        same[f] = {m: statistics.fmean(x[m] for x in s_same) for m in s_same[0]}
        other[f] = {m: statistics.fmean(x[m] for x in s_oth) for m in s_oth[0]}
        score = [w["mean_score"] for w in ws]
        if len(set(score)) > 1:
            rho[f] = {m: spearman(score, [x[m] for x in s_same]) for m in s_same[0]}
            ln = [len(w["ctext"]) for w in ws]
            r_sl = spearman(score, ln)
            for m in list(s_same[0]):
                r_cl = spearman([x[m] for x in s_same], ln)
                r_sc = rho[f][m]
                den = ((1 - r_sl ** 2) * (1 - r_cl ** 2)) ** 0.5
                rho[f][m + "_partial_len"] = (r_sc - r_sl * r_cl) / den if den > 1e-9 else 0.0
            rho[f]["score_vs_len"] = r_sl
            q = sorted(range(len(ws)), key=lambda i: score[i])
            n4 = max(1, len(ws) // 4)
            top_bot[f] = {m: statistics.fmean(s_same[i][m] for i in q[-n4:]) - statistics.fmean(s_same[i][m] for i in q[:n4])
                          for m in s_same[0]}
    out = {"n_fam": len(same)}
    out["spearman_score_vs_length"] = C.boot({f: v["score_vs_len"] for f, v in rho.items()})
    for m in ("info", "ast10", "ast20"):
        out[m + "_partial_len"] = C.boot({f: v[m + "_partial_len"] for f, v in rho.items()})
        out[m] = {"same_family_wrong": C.boot({f: v[m] for f, v in same.items()}),
                  "other_family_wrong": C.boot({f: v[m] for f, v in other.items()}),
                  "same_minus_other": C.boot({f: same[f][m] - other[f][m] for f in same}),
                  "spearman_partial_credit_vs_content": C.boot({f: v[m] for f, v in rho.items()}),
                  "top_minus_bottom_quartile_of_partial_credit": C.boot({f: v[m] for f, v in top_bot.items()}),
                  "n_fam_rho": len(rho)}
    (C.RES / "within.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
