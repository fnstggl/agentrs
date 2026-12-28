"""prepare.py, unchanged, with one record more (R000022/F65): whenever it stores weights, the digest of every row goes into prepare_NAME_marks.json in the same moment and by the same process, with
the step size and seed of the row, so that a later reader can tell which weights belong to which label. prepare.py itself is bound to the registered lineages and must not change while they run.
python prepare_marked.py NAME ... (as prepare.py)"""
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


def noted(argv):
    usual, book, lab = RD.keep, {}, labels(argv)

    def keep(name, obj):
        if name == f"prepare_{argv[0]}":
            if len(obj["P"]) != len(lab):
                raise SystemExit("another number of rows than the arguments say")
            book[str(int(obj["a"]))] = [mark(x) for x in obj["P"]]
            RD.save(f"{name}_marks", {"arguments": argv, "rows": lab, "marks": book})
        usual(name, obj)
    return keep


if __name__ == "__main__":
    RD.keep = noted(sys.argv[1:])
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prepare.py")
    sys.argv[0] = here
    runpy.run_path(here, run_name="__main__")
