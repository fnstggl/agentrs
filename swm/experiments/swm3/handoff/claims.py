"""Writes results/swm3/investigation/CLAIMS.md: the state of every registered claim as the audit rebuilds it from saved records. Nothing here is typed by hand except the group a claim
belongs to and the declared limits of an experiment."""
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")))
from swm2.investigation import evidence as V  # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation"))
GROUPS = {"research loop": ("Learned researcher of ordinary training", "WS5, 6", "Not run as registered: development showed no lead over a fixed rule with early stopping (ledger V6, V8). Continued by the A40 worker."),
          "recursion": ("Editor of researchers, I0 to I3, on real training", "WS9", "Belongs to the A40 worker; its records are read by another program (fleet/verify_lineages.py)."),
          "invention": ("Learned inventor of programs", "WS4, 6", ""), "improvers": ("Improvers whose discoveries are the next improver's tools", "WS7, 9", "'Better tools from the same experience' means one level further per generation; on levels its ancestor reached a descendant finds the same. Only the memory changes between generations. The search (one stored computation inside another) was written by Claude and mirrors how the worlds are built: that an improver without the parts of one level cannot reach the level two above is close to certain by construction. What was tested is whether the chain of own discoveries holds over four levels."),
          "transfer": ("A judge trained in one domain and used in another (real tables)", "WS8", "All six seeds are examined on the same 16 held-out tables: the intervals hold for new trainings, not for new tables. 'The lessons must be true' rests on one table (datasets/quakes); without it false lessons are as good."),
          "self-editing": ("Improvers that edit their own search procedure", "WS6, 9", "The settings, their ranges, the permutation test among them and the way of learning from outcomes are written by Claude; the learner only chooses. New worlds: mean of 48 and 24 rows. Nearly all of the gain comes from one setting (store a discovery after one task instead of two)."),
          "own edits": ("Does learning from its own edits pay? 24 fresh lineages", "WS6, 9", "Same eight settings, written by Claude. Informed by the family above; only fresh lineages count."),
          "beliefs": ("Rejecting knowledge that does not apply", "WS4", "'Rejects' means costs less than 0.1 log loss: tools of the wrong memory are still taken up, less often and for little."), "delayed value": ("Experiments whose value shows later", "WS5", "All six networks take the safe small reading; such a learner also passes 'does not gamble' (ledger V30). In 'one head gambles' the arms also differ in who finishes the training branches."),
          "judging computations": ("Learned judge of new computations", "WS4, 6", ""),
          "memory": ("Memory of discovered computations", "WS7", "Every mechanism of these worlds is in the list of 80 computations that the exhaustive search tries, and all worlds share a family of 14 mechanisms (V19): the claims are about new combinations. The learner looks two steps ahead, except in 'selection and combination', where it does not; with lookahead that claim would fail at 24 rows (V25)."),
          "own operations": ("Operations made by the learner itself", "WS6, 7, 9", "How operations are found, pooled, merged and revised was written by Claude; the operations are the learner's."),
          "buying information": ("Real purchases of information", "WS1, 5", "Credit rule, actions and costs were written by Claude. Interval over training seeds; a claim also needs the one over 43 sources of problems. The two plans without trials are buying three blind and stopping by the own checked loss; a better one found afterwards is 0.009 [0.004, 0.014] behind the learner (V35).")}


def word(v):
    return {"VALID": v["result"], "NOT_TESTED": "NOT TESTED", "CONTAMINATED": "CONTAMINATED"}[v["execution"]]


def main():
    S, t = V.status(), ["# Claims", "", f"Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.", ""]
    count = {}
    for v in S.values():
        count[word(v)] = count.get(word(v), 0) + 1
    t += [", ".join(f"{n} {k}" for k, n in sorted(count.items())) + ".", ""]
    for g, (title, ws, limit) in GROUPS.items():
        own = {k: v for k, v in S.items() if k.startswith(g + ":")}
        t += [f"## {title} ({ws})", "", *([limit, ""] if limit else []), "| Claim | Result | Mean difference, 95% interval | Units |", "|---|---|---|---|"]
        for k, v in own.items():
            s = v.get("numbers") or {}
            many = next((q for q in s if q.startswith("over_") and "low" in s[q]), None)     # claims that need two kinds of units show the first; both are in public/claims.json
            s = {**s, **s[many], "units": f"{s[many].get('units', '')} {many[5:]}"} if many else s
            mean = next((s[q] for q in ("mean", "average") if q in s), None)
            t.append(f"| {k.split(': ', 1)[1]} | {word(v)} | " + (f"{mean:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}]" if mean is not None and "low" in s else v.get("why", "")[:90].replace("|", "/")) + f" | {s.get('units', '')} |")
        t.append("")
    open(os.path.join(OUT, "CLAIMS.md"), "w").write("\n".join(t) + "\n")
    print(count)


if __name__ == "__main__":
    main()
