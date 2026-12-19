"""content_info (b'/c''): primitive-level knowledge with ~20 hand-coded ARC idiom detectors (regex, crude).

Per held-out family with a correct program: (1) does the stream library contain each idiom the correct program uses
(coverage)? (2) does the generator ALREADY use those idioms on that family without any library (share of arm-A
Haiku proposals of the family using it; vs idioms the correct program does not use)? (3) are idioms of correct programs
more typical of the stream library than idioms of consistent-but-wrong programs? Count-only output.
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compress as C  # noqa: E402

IDIOMS = {
    "flood_fill": r"(deque\(|\.popleft\(|stack\.pop\(|visited|seen\s*=\s*set)",
    "neighbours4": r"\(\s*-1\s*,\s*0\s*\)|\(\s*0\s*,\s*-1\s*\)",
    "neighbours8": r"for\s+d[rxy]\s+in\s+\(?-1\s*,\s*0\s*,\s*1|\(\s*-1\s*,\s*-1\s*\)",
    "bbox": r"min\(\s*r\b|max\(\s*r\b|min\(\s*c\b|max\(\s*c\b|min_r|max_r|min_c|max_c|rmin|rmax|cmin|cmax|r0|r1\b",
    "transpose": r"zip\(\s*\*",
    "flip": r"\[::-1\]",
    "counter": r"Counter\(|most_common|\.count\(",
    "modulo": r"%\s*\w",
    "intdiv": r"//",
    "sort": r"sorted\(|\.sort\(",
    "set_ops": r"set\(|\bsets?\b|frozenset",
    "nested_def": r"\n\s+def\s",
    "ray_walk": r"while\s+0\s*<=|while\s+.*<\s*[hw]\b|while\s+True",
    "slice2d": r"\[\s*\w+\s*:\s*\w+[^\]]*\]\s*for\s|\[\w+\s*:\s*\w+\s*\]\s*\[\s*\w+\s*:",
    "copy_grid": r"\[\s*row\[:\]|\[\s*r\[:\]|deepcopy|list\(row\)|\[row\.copy",
    "colour_map": r"\{\s*\d\s*:\s*\d",
    "numpy": r"import numpy|np\.",
    "shape_norm": r"min\(.*\)\s*for|-\s*min_r|-\s*r0|normali[sz]e|canonical",
    "subgrid_eq": r"==\s*\[\s*row\[|all\(.*==.*for",
    "any_all": r"\bany\(|\ball\(",
    "enumerate": r"enumerate\(",
    "dict": r"defaultdict|\{\}|dict\(",
}
PAT = {k: re.compile(v) for k, v in IDIOMS.items()}


def idioms(p: str) -> set[str]:
    return {k for k, r in PAT.items() if r.search(p)}


def main() -> None:
    rows, targets, eval_unit, base_pool, stream, helpers, std = C.load()
    st_freq = {k: statistics.fmean(1.0 if k in idioms(s) else 0.0 for s in stream) for k in IDIOMS}
    st_any = {k for k in IDIOMS if any(k in idioms(s) for s in stream)}
    # per family: correct program idioms (union over its correct texts)
    corr = defaultdict(set)
    for r in rows:
        if r["correct"] and r["ctext"]:
            corr[r["fam"]] |= idioms(r["ctext"])
    gen = defaultdict(list)          # arm A Haiku proposals per family (no library in the prompt)
    for r in rows:
        if r["arm"] == "A" and r["model"] == "haiku" and r["ctext"]:
            gen[r["fam"]].append(idioms(r["ctext"]))
    cov, used_in, used_out, n_id = {}, {}, {}, {}
    for f, ids in corr.items():
        if not ids or not gen[f]:
            continue
        cov[f] = len(ids & st_any) / len(ids)
        n_id[f] = len(ids)
        used_in[f] = statistics.fmean(statistics.fmean(1.0 if k in g else 0.0 for g in gen[f]) for k in ids)
        out_ids = set(IDIOMS) - ids
        used_out[f] = statistics.fmean(statistics.fmean(1.0 if k in g else 0.0 for g in gen[f]) for k in out_ids)
    # family specificity: is a needed idiom used MORE on this family than on the other families (the generator
    # already reads the need from the examples), compared with the same idiom's rate elsewhere?
    rate = {f: {k: statistics.fmean(1.0 if k in g else 0.0 for g in gs) for k in IDIOMS} for f, gs in gen.items() if gs}
    spec = {}
    for f, ids in corr.items():
        if f in rate and ids:
            others = [g for g in rate if g != f]
            spec[f] = statistics.fmean(rate[f][k] - statistics.fmean(rate[g][k] for g in others) for k in ids)
    # correct vs consistent-wrong (clean arms, both models and haiku): mean stream frequency of their idioms
    typ = {"correct": defaultdict(list), "cons_wrong": defaultdict(list)}
    for r in rows:
        if r["arm"] in C.CLEAN_ARMS and r["model"] == "haiku" and r["consistent"] and r["ctext"]:
            ids = idioms(r["ctext"])
            if ids:
                typ["correct" if r["correct"] else "cons_wrong"][r["fam"]].append(
                    statistics.fmean(st_freq[k] for k in ids))
    fams = sorted(set(typ["correct"]) & set(typ["cons_wrong"]))
    diff = {f: statistics.fmean(typ["correct"][f]) - statistics.fmean(typ["cons_wrong"][f]) for f in fams}
    out = {"n_idioms": len(IDIOMS), "stream_idioms_present": len(st_any),
           "coverage_of_correct_idioms_by_stream": C.boot(cov), "n_fam": len(cov),
           "idioms_per_correct_family": C.boot(n_id),
           "fresh_haiku_use_rate_of_correct_idioms": C.boot(used_in),
           "fresh_haiku_use_rate_of_other_idioms": C.boot(used_out),
           "in_minus_out": C.boot({f: used_in[f] - used_out[f] for f in used_in}),
           "needed_idiom_rate_this_family_minus_other_families": C.boot(spec),
           "fams_all_correct_idioms_in_stream": sum(1 for v in cov.values() if v == 1.0),
           "typicality_correct_minus_conswrong_haiku": {"n_fam": len(fams), **dict(zip(("mean", "lo", "hi"), C.boot(diff)))}}
    (C.RES / "idioms.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
