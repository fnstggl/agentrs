"""prepare.py, unchanged, with one record more (R000022/F65): whenever it stores weights, the digest of every row goes into prepare_NAME_marks.json in the same moment and by the same process, with
the step size and seed of the row, so that a later reader can tell which weights belong to which label. prepare.py itself is bound to the registered lineages and must not change while they run.
Also written down in the same moment (R000023/F69): for every mark one seal per row over step size, seed, digest of the weights and the scores they were given, and the ordered recipients of the
bench that gave them, so that scores that pick a step size cannot change places later.
python prepare_marked.py NAME ... (as prepare.py)"""
import hashlib
import json
import os
import runpy
import sys

from learn import mark

from swm2.fleet import records as RD


def labels(argv):
    """[[step size, seed]] in the order prepare.py makes its rows, from its own arguments."""
    opt = dict(x.split("=") for x in argv if "=" in x)
    a = [x for x in argv if "=" not in x]
    lrs, first, rows = [float(x) for x in a[5].split(",")], int(a[6]), 64 // int(opt.get("each", 1))
    return [[l, first + s] for l in lrs for s in range(rows // len(lrs))]


def seal(label, weights, scores):
    """One row of one mark: whose weights got which scores."""
    return hashlib.sha256(json.dumps([list(label), weights, {k: scores[k] for k in sorted(scores)}], sort_keys=True).encode()).hexdigest()[:16]


def seals(rows, weights, marks):
    return [seal(r, w, {k: v[i] for k, v in marks.items() if len(v) == len(rows)}) for i, (r, w) in enumerate(zip(rows, weights))]


def noted(argv):
    """-> replacements for records.keep and records.save."""
    usual, store, book, sealed, lab = RD.keep, RD.save, {}, {}, labels(argv)
    me = f"prepare_{argv[0]}"

    def write(bench=None):
        store(f"{me}_marks", {"arguments": argv, "rows": lab, "marks": book, "seals": sealed, "bench": bench})

    def save(name, obj):
        if name == me and "marks" in obj:
            if [list(r) for r in obj["rows"]] != lab:
                raise SystemExit("other rows than the arguments say")
            bench = sys._getframe(1).f_globals.get("bench")                                  # the very bench that has just given the scores
            for a, m in obj["marks"].items():
                if str(a) in book and str(a) not in sealed:
                    sealed[str(a)] = seals(lab, book[str(a)], m)
            write(None if bench is None else {"salt": str(bench.salt), "judged on": bench.dev.digest, "recipients": [[mark(r) for r in s] for s in bench.rec]})
        store(name, obj)

    def keep(name, obj):
        if name == f"prepare_{argv[0]}":
            if len(obj["P"]) != len(lab):
                raise SystemExit("another number of rows than the arguments say")
            book[str(int(obj["a"]))] = [mark(x) for x in obj["P"]]
            write()
        usual(name, obj)
    return keep, save


if __name__ == "__main__":
    RD.keep, RD.save = noted(sys.argv[1:])
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prepare.py")
    sys.argv[0] = here
    runpy.run_path(here, run_name="__main__")
