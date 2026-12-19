"""content_info (H-W offline test): would CROSS-CONVERSATION recombination feed the proposer more of the solution than
the current design (each slot repairs only its own program)? Experimenter only, free.

For every REPAIR call (round >= 2) of the no-knowledge Haiku arms (A, R_gen) in a family with a correct program P*:
  own  = the program this conversation is repairing (its previous reply)   -- what the learner shows now
  best = among ALL earlier replies of the instance (all conversations), the one with the highest partial credit the
         learner could see at that time (mean pair_score on the examples available at the call; ties: latest)
  P* is a correct program of the family from ANOTHER instance (no lineage between P* and the measured programs).
  content(x) = normalised information x carries about P* (zlib preset dictionary) and share of P*'s >=10-node sub-trees
Reports content(best) - content(own) (family-clustered), the share of repair calls where best != own, and whether the
REPLY of a repair is closer to P* when its own program was already close (does content shown propagate?).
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
from within import sim, spearman  # noqa: E402


def pstar_other(rows) -> dict:
    """family -> list of (run, step, text) of distinct correct programs, Haiku first; a measured instance uses one
    from ANOTHER instance (no lineage)."""
    out = defaultdict(list)
    for r in sorted((r for r in rows if r["correct"] and r["ctext"]), key=lambda r: (r["model"] != "haiku", r["run"], r["step"], r["order"])):
        if all(t[2] != r["ctext"] for t in out[r["fam"]]):
            out[r["fam"]].append((r["run"], r["step"], r["ctext"]))
    return out


def pick(ps, run, step):
    return next((t[2] for t in ps if (t[0], t[1]) != (run, step)), None)


def main() -> None:
    rows, targets, *_ = C.load()
    ct = {(r["run"], r["step"], r["order"]): r for r in
          (json.loads(x) for x in Path("/home/user/carc/runs/analysis/calltable.jsonl").read_text().splitlines())}
    PS = pstar_other(rows)
    inst = defaultdict(list)
    for r in rows:
        if r["arm"] in ("A", "R_gen") and r["model"] == "haiku" and r["fam"] in PS:
            inst[(r["run"], r["step"])].append(r)
    diff, diff_ast, differs, prop = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    cache = {}

    def content(f, text):
        k = (f, text, P)
        if k not in cache:
            cache[k] = sim(P, text)
        return cache[k]

    for key, rs in inst.items():
        rs.sort(key=lambda r: r["order"])
        f = rs[0]["fam"]
        P = pick(PS[f], *key)
        if P is None:
            continue
        last_in_conv = {}
        for i, r in enumerate(rs):
            if r["round"] >= 2 and r["conv"] in last_in_conv and r["ctext"]:
                own = last_in_conv[r["conv"]]
                a = ct[(r["run"], r["step"], r["order"])]["n_avail"]
                cands = []
                for e in rs[:i]:
                    if not e["ctext"] or e["correct"]:
                        continue
                    ps = ct[(e["run"], e["step"], e["order"])]["pair_scores"][:max(1, a)]
                    cands.append((statistics.fmean(ps) if ps else 0.0, e["order"], e))
                if cands and own["ctext"]:
                    best = max(cands, key=lambda t: (t[0], t[1]))[2]
                    differs[f].append(1.0 if best["order"] != own["order"] else 0.0)
                    cb, co = content(f, best["ctext"]), content(f, own["ctext"])
                    diff[f].append(cb["info"] - co["info"])
                    diff_ast[f].append(cb["ast10"] - co["ast10"])
                    cr = content(f, r["ctext"])
                    prop[f].append((co["info"], cr["info"]))
            if r["ctext"]:
                last_in_conv[r["conv"]] = r
    rho = {f: spearman([x for x, _ in v], [y for _, y in v]) for f, v in prop.items() if len(v) >= 5}
    out = {"n_fam": len(diff), "n_repair_calls": sum(len(v) for v in diff.values()),
           "share_best_differs_from_own": C.boot({f: statistics.fmean(v) for f, v in differs.items()}),
           "info_best_minus_own": C.boot({f: statistics.fmean(v) for f, v in diff.items()}),
           "ast10_best_minus_own": C.boot({f: statistics.fmean(v) for f, v in diff_ast.items()}),
           "spearman_content_shown_vs_content_of_reply": C.boot(rho), "n_fam_rho": len(rho)}
    (C.RES / "crossslot.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def correct_vs_content() -> dict:
    """Does the content of the program being repaired predict that the repair is CORRECT? (family-clustered:
    within-family difference of mean content(own) between repairs that came out correct and those that did not)."""
    rows, targets, *_ = C.load()
    PS = pstar_other(rows)
    inst = defaultdict(list)
    for r in rows:
        if r["arm"] in ("A", "R_gen", "A_esc", "B", "B_noR3", "R_exp") and r["model"] == "haiku" and r["fam"] in PS:
            inst[(r["run"], r["step"])].append(r)
    by = defaultdict(lambda: {"pos": [], "neg": []})
    for key, rs in inst.items():
        rs.sort(key=lambda r: r["order"])
        f = rs[0]["fam"]
        P = pick(PS[f], *key)
        if P is None:
            continue
        last = {}
        for r in rs:
            if r["round"] >= 2 and r["conv"] in last and last[r["conv"]]["ctext"]:
                own = last[r["conv"]]
                by[f]["pos" if r["correct"] else "neg"].append(sim(P, own["ctext"])["info"])
            if r["ctext"]:
                last[r["conv"]] = r
    d = {f: statistics.fmean(v["pos"]) - statistics.fmean(v["neg"]) for f, v in by.items() if v["pos"] and v["neg"]}
    return {"n_fam": len(d), "n_correct_repairs": sum(len(v["pos"]) for v in by.values()),
            "content_own_correct_minus_wrong_repairs": C.boot(d)}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cvc":
    res = correct_vs_content()
    p = C.RES / "crossslot.json"
    cur = json.loads(p.read_text())
    cur["repair_outcome_vs_content_of_own"] = res
    p.write_text(json.dumps(cur, indent=1))
    print(res)


def repair_best_vs_not() -> dict:
    """Observational value of repairing the instance's BEST partial program: within instance, P(repair correct) when
    the repaired program is the best-partial-credit program so far (visible scores) vs when it is not. Haiku, all
    arms (the repair step is identical across arms). Family-clustered: per family, pooled over its instances."""
    rows = [json.loads(x) for x in (C.SCR / "progs.jsonl").read_text().splitlines()]
    ct = {(r["run"], r["step"], r["order"]): r for r in
          (json.loads(x) for x in Path("/home/user/carc/runs/analysis/calltable.jsonl").read_text().splitlines())}
    inst = defaultdict(list)
    for r in rows:
        if r["model"] == "haiku" and r["arm"] in ("A", "B", "B_noR3", "R_exp", "R_gen", "A_esc", "B_esc"):
            inst[(r["run"], r["step"])].append(r)
    by = defaultdict(lambda: {"best": [0, 0], "not": [0, 0], "best_score": [], "not_score": []})
    for key, rs in inst.items():
        rs.sort(key=lambda r: r["order"])
        f = rs[0]["fam"]
        last = {}
        for i, r in enumerate(rs):
            if r["round"] >= 2 and r["conv"] in last and last[r["conv"]]["prog"]:
                own = last[r["conv"]]
                a = max(1, ct[(r["run"], r["step"], r["order"])]["n_avail"])
                sc = []
                for e in rs[:i]:
                    if e["prog"] and not e["correct"]:
                        ps = ct[(e["run"], e["step"], e["order"])]["pair_scores"][:a]
                        sc.append((statistics.fmean(ps) if ps else 0.0, e["order"]))
                if not sc:
                    continue
                top = max(s for s, _ in sc)
                own_ps = ct[(own["run"], own["step"], own["order"])]["pair_scores"][:a]
                own_s = statistics.fmean(own_ps) if own_ps else 0.0
                g = "best" if own_s >= top else "not"
                by[f][g][0] += int(r["correct"])
                by[f][g][1] += 1
                by[f][g + "_score"].append(own_s)
            if r["prog"]:
                last[r["conv"]] = r
    d = {f: v["best"][0] / v["best"][1] - v["not"][0] / v["not"][1] for f, v in by.items() if v["best"][1] and v["not"][1]}
    tot = {g: [sum(v[g][0] for v in by.values()), sum(v[g][1] for v in by.values())] for g in ("best", "not")}
    return {"n_fam": len(d), "repairs_correct_total": tot,
            "p_correct_best_minus_not": C.boot(d),
            "families_best_higher_lower_tied": [sum(1 for x in d.values() if x > 0), sum(1 for x in d.values() if x < 0),
                                                sum(1 for x in d.values() if x == 0)]}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "rbn":
    res = repair_best_vs_not()
    p = C.RES / "crossslot.json"
    cur = json.loads(p.read_text())
    cur["repair_of_best_vs_not"] = res
    p.write_text(json.dumps(cur, indent=1))
    print(res)
