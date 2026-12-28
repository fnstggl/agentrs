"""Writes results/swm3/investigation/public/: what an outsider needs to recompute the decided claims without the raw records (which stay out of git).

  claims.json        every claim with its result and the value of every unit (world or seed), and which records it rests on
  <family>.jsonl     one line per registered record: number of starts of the job in the append-only worker logs (more than one must be explained in the registration), digest of the raw file, commit, source digest, and the record itself with long lists of numbers replaced by n, mean and sd"""
import glob
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")))
from swm2.investigation import evidence as V  # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation", "public"))
FAMILY = {"inventor": [f"inventor_{a}_{s}" for a in ("full", "random", "screen", "nofailure", "targetonly", "shuffled") for s in V.INV_SEEDS],
          "credit": [f"twins_{a}_{s}" for a in ("full7", "myopic7", "noclue7", "shuffled7", "noclue") for s in V.CREDIT_SEEDS], "judge": [f"building_second_{a}_{s}" for a in ("all", "wrong", "summary", "rows") for s in V.JUDGE_SEEDS] + [f"building_strong_{1000 + s}" for s in V.JUDGE_SEEDS],
          "memory": [f"remembering_{s}" for s in V.MEM_SEEDS], "ladder": [f"climbing_{s}" for s in V.LADDER_SEEDS], "doubt": [f"doubting_{s}" for s in V.LADDER_SEEDS], "procedure": [f"procedures_{s}" for s in V.LADDER_SEEDS], "transfer": [f"crossing_run_{s}" for s in V.MOVE_SEEDS]}
FAMILY |= {"edits": [f"outcomes_{s}" for s in V.OWN_SEEDS], "buy": [f"buy_{a}_confirm_{s}" for a in ("full", "myopic", "shuffled") for s in V.BUY_SEEDS], "generations": [f"heirs_{s}" for s in V.HEIR_SEEDS], "tryouts": [f"tryouts_{s}" for s in V.TRY_SEEDS],
           "expectations": [f"priors_{d}_{s}" for d in (*V.GUESS_DOMAINS, "smooth") for s in V.GUESS_SEEDS] + [f"priors_thin_{d}_{s}" for d in V.GUESS_DOMAINS for s in V.GUESS_SEEDS],
           "families": [f"families_{d}_{s}" for d in V.GUESS_DOMAINS for s in V.FAM_SEEDS],
           "bound": [f"twins_{a}_{s}" for a in ("bound7", "full7", "summed7", "nocluebound7", "myopicbound7", "shuffledbound7") for s in V.BOUND_SEEDS],
           "discovery": [f"growing_{d}_{s}" for d in V.GUESS_DOMAINS for s in V.GROW_SEEDS],
           "written": ["spec_common"] + [f"spec_main.{w}.{s}_{q}" for w, S in (("flat", V.SPEC_SEEDS), ("blindflat", V.SPEC_BLIND)) for s in S for q in V.SPEC_SALTS] + [f"cmp_{c}{k}_{n}_{q}" for c in ("", "crowd_") for k in V.SPEC_KINDS for n in V.SPEC_USE for q in V.SPEC_SALTS],
           "forms": [f"forming_pool_{k}{s}" for k in ("", "flat_") for s in V.FORMS_SEEDS]}
FAMILY = {k: v for k, v in FAMILY.items() if v}


def compact(x):
    if isinstance(x, dict):
        return {str(k): compact(v) for k, v in x.items()}
    if isinstance(x, list):
        if len(x) >= 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            m = sum(x) / len(x)
            return {"n": len(x), "mean": round(m, 5), "sd": round(math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1)), 5)}
        if len(x) >= 8 and all(isinstance(v, str) for v in x):
            return {"n": len(x), "sha": hashlib.sha256("\n".join(x).encode()).hexdigest()[:12]}
        return [compact(v) for v in x]
    return round(x, 5) if isinstance(x, float) else x


def launches():
    """job -> times at which a worker started it, from the logs, which are only ever appended to; for jobs of the first workers, whose logs hold no starts, the ends."""
    out, ends = {}, {}
    for p in sorted(glob.glob(os.path.join(V.RUNS, "log*.txt"))):
        for line in open(p, errors="replace"):
            w = line.split()
            if line.startswith("--- ") and len(w) == 3:
                out.setdefault(w[2].replace(".", "_"), []).append(w[1])
            elif line.startswith("finished ") and len(w) == 4:
                ends.setdefault(w[1].replace(".", "_"), []).append(f"finished after {w[2]} s")
    return {**ends, **out}


def main():
    starts = launches()
    os.makedirs(OUT, exist_ok=True)
    json.dump({k: {"execution": v["execution"], "result": v["result"], "numbers": v.get("numbers"), "why": v.get("why")} for k, v in V.status().items()}, open(os.path.join(OUT, "claims.json"), "w"), indent=0)
    for f, names in FAMILY.items():
        have = [n for n in names if os.path.exists(os.path.join(V.RUNS, n + ".json"))]
        if len(have) < len(names):                                                           # a family is published when it is complete, never in part
            print(f, len(have), "of", len(names))
            continue
        with open(os.path.join(OUT, f + ".jsonl"), "w") as g:
            for n in have:
                raw = open(os.path.join(V.RUNS, n + ".json"), "rb").read()
                g.write(json.dumps({"record": n, "starts": starts.get(n, []), "sha256": hashlib.sha256(raw).hexdigest(), **compact(json.loads(raw))}, separators=(",", ":")) + "\n")
        print(f, "published", os.path.getsize(os.path.join(OUT, f + ".jsonl")) // 1024, "kB")


if __name__ == "__main__":
    main()
