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
          "invention": ("Learned inventor of programs", "WS4, 6", ""), "improvers": ("Improvers whose discoveries are the next improver's tools", "WS7, 9", "Only the memory changes between generations."),
          "transfer": ("A judge trained in one domain and used in another (real tables)", "WS8", ""),
          "self-editing": ("Improvers that edit their own search procedure", "WS6, 9", "The settings and their ranges are written by Claude; the learner only chooses among them."),
          "beliefs": ("Rejecting knowledge that does not apply", "WS4", ""), "delayed value": ("Experiments whose value shows later", "WS5", ""),
          "judging computations": ("Learned judge of new computations", "WS4, 6", ""), "memory": ("Memory of discovered computations", "WS7", "")}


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
            mean = next((s[q] for q in ("mean", "average") if q in s), None)
            t.append(f"| {k.split(': ', 1)[1]} | {word(v)} | " + (f"{mean:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}]" if mean is not None and "low" in s else v.get("why", "")[:90].replace("|", "/")) + f" | {s.get('units', '')} |")
        t.append("")
    open(os.path.join(OUT, "CLAIMS.md"), "w").write("\n".join(t) + "\n")
    print(count)


if __name__ == "__main__":
    main()
