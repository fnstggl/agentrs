"""Resumable runner. ``python run.py list [pattern]`` or ``python run.py go <pattern> [procs]``. Finished jobs are skipped; delete a record to repeat it."""
import fnmatch
import sys

from swm2.discovery import diagnostics as D
from swm2.discovery import records as R


def jobs():
    J = {}
    for s in range(5):
        J[f"B.shortcut.with_cue.{s}"] = (D.shortcut, (1, s))
        J[f"B.shortcut.cue_randomised.{s}"] = (D.shortcut, (0, s))
        J[f"E.history.{s}"] = (D.history, (s,))
    for e in D.ENVS:
        for s in range(3):
            J[f"C.delayed.{e}.{s}"] = (D.delayed, (e, s))
            J[f"C.scratch.{e}.{s}"] = (D.from_scratch, (e, s))
    return J


def one(j):
    f, a = jobs()[j]
    return R.execute(j, f, a)


if __name__ == "__main__":
    cmd, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "*")
    todo = [j for j in jobs() if fnmatch.fnmatch(j, pat)]
    if cmd == "list":
        for j in todo:
            print("done" if R.done(j) else "open", j)
    else:
        from multiprocessing import get_context
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        with get_context("fork").Pool(n, maxtasksperchild=1) as p:
            for r in p.imap_unordered(one, [j for j in todo if not R.done(j)]):
                print(*r, flush=True)
