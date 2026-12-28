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
          "own edits": ("Does learning from its own edits pay? 24 fresh lineages", "WS6, 9", "Same eight settings, written by Claude. Informed by the family above; only fresh lineages count. Most of every step comes from lineages that flip one switch; 'accumulating' loses its lower end when any one of eleven lineages is left out."),
          "beliefs": ("Rejecting knowledge that does not apply", "WS4", "'Rejects' means costs less than 0.1 log loss: tools of the wrong memory are still taken up, less often and for little."), "delayed value": ("Experiments whose value shows later", "WS5", "All six networks take the safe small reading; such a learner also passes 'does not gamble' (ledger V30). In 'one head gambles' the arms also differ in who finishes the training branches."),
          "judging computations": ("Learned judge of new computations", "WS4, 6", ""),
          "memory": ("Memory of discovered computations", "WS7", "Every mechanism of these worlds is in the list of 80 computations that the exhaustive search tries, and all worlds share a family of 14 mechanisms (V19): the claims are about new combinations. The learner looks two steps ahead, except in 'selection and combination', where it does not; with lookahead that claim would fail at 24 rows (V25)."),
          "own operations": ("Operations made by the learner itself", "WS6, 7, 9", "How operations are found, pooled, merged and revised was written by Claude; the operations are the learner's."),
          "buying information": ("Real purchases of information", "WS1, 5", "Credit rule, actions and costs were written by Claude. Interval over training seeds; a claim also needs the one over 43 sources of problems. The two plans without trials are buying three blind and stopping by the own checked loss; a better one found afterwards is 0.009 [0.004, 0.014] behind the learner (V35)."),
          "expectations": ("A learner whose expectations grow with its experience", "WS4, 8, 9", "All domains consist of functions of two inputs with one covariance per domain; that form and the way of estimating it were given by Claude. Averages of four domains: the learner loses to the best usual kernel in one of them (waves). None of the 31 usual kernels has a direction; with such ones added there is no lead over the best chosen kernel, only of learning on top of it (`VERIFICATION.md` V9). A second reading is worth more than twice the experience in two of four (V41). Rereading converges: 0.13, 0.07, then 0.02 and 0.01."),
          "new domains": ("A third level: a new kind of domain after a life in others", "WS4, 8, 9", "Functions of two inputs; five kinds of domains, their form, the mixture and its estimation were written by Claude. The person's kernels were written with the new kinds in view, which favours them."),
          "discovery": ("Discoveries made possible by learned expectations", "WS4, 6, 7, 9", "Same given form of functions as above; how operations are found and stored was written by Claude."),
          "real training": ("Investigations of real network training", "WS1, 5, 8, 9", "88 targets; every outcome is a real training from a fresh start, looked up for whoever asks for it. Set of 256 rules, list builder and rule of choice were written by Claude. The first claim rests on convolutional networks (0.40); without them it would fail (0.030): for real tables and recurrent networks the interval over targets reaches zero (V39). 'Improves how it investigates' compares equal numbers of trainings, but the better chooser has seen more of them; the family below separates the two."),
          "research generations": ("Does research on real training improve itself from generation to generation?", "WS9", "Recursive improvement is claimed only if the second, third and fourth claim hold together (`PREREG_HEIRS.md`): a descendant has seen more trainings than its frozen ancestor."),
          "written networks": ("Networks written by a network", "WS2, 3, 10", "Invented mechanisms and real tables, 8 and 32 labelled rows. The strongest conventional learner is a tuned mixture of all of them (V37). Costs: processor time for 128 problems on a machine shared by several jobs; the network answers them in one batch, the conventional learners one after another, and the practice of the writer (hours) is not in it. Blind: a network trained without the rows; it shows what is possible without evidence, not what the seeing one uses."),
          "delayed value, repaired": ("Experiments whose value shows later, with products of action and situation", "WS5", "The repair was found on development seeds after the family above had failed (V30, V36); only the fresh seeds count.")}


def word(v):
    return {"VALID": v["result"], "NOT_TESTED": "NOT TESTED", "CONTAMINATED": "CONTAMINATED"}[v["execution"]]


def ungrouped(names):
    """Claims that no group lists: they would be counted at the top and shown nowhere (that happened to six families, 2026-12-28)"""
    return [k for k in names if k.split(":")[0] not in GROUPS]


def main():
    if ungrouped(V.MANIFEST):
        raise SystemExit(f"claims without a group: {ungrouped(V.MANIFEST)}")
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
