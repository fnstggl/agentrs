"""Which records and weights a program of the queue leaves behind, and how they are recognised (R000026/F72, R000027/F72). An exit code says that a program ended, not that its result is there.
 at the start and at the end of an attempt   its parent process (jobs.py child) takes the digests of these files; both go into the note of the attempt, with the command
 done                                        exit code 0; every file changed during this attempt, is still the one of the note, and the record is whole and of the kind that the command asks for
 before anything that waits is started       the files are still those
A time stamp decides nothing. What a record means is still for its own reader, which every consumer runs again. A job that ended without such a note (started before 2026-12-28 05:10 UTC) can only
be settled by hand and is marked legacy. Programs that are not known here: only the exit code counts, and the book says so."""
import hashlib
import json
import os


def options(a):
    return dict(x.split("=", 1) for x in a if "=" in x)


def prepared(a):
    """prepare.py NAME FAMILY WIDTH DEEP STEPS RATES FIRST [each=..]"""
    end, rates, first, each = a[4], [float(x) for x in a[5].split(",")], int(a[6]), int(options(a).get("each", 1))

    def test(d):
        rows, m = [tuple(r) for r in d["rows"]], d["marks"][end]
        want = {(l, s) for l in rates for s in range(first, first + 64 // each // len(rates))}
        return (d["planned"], d["family"], d["width"], d["deep"], d["each"]) == (int(end), a[1], int(a[2]), float(a[3]), each) and len(rows) == len(want) and set(rows) == want \
            and {"young", "mature", "networks"} <= set(m) and all(len(v) == len(rows) for v in m.values())
    return test


def learnt(a):
    """learn.py WIDTH FAMILY STEPS TAG GUARD GUARD [write] [terms] [blind] [lr..] [n=..] [seeds..]"""
    rates = [float(x) for x in next((x[2:] for x in a if x.startswith("lr")), "3e-3,1e-2").split(",")]
    n, first = int(options(a).get("n", 64 // len(rates))), next((int(x[5:]) for x in a if x.startswith("seeds")), 0)

    def test(d):
        want = {("blind" not in a, l, s) for l in rates for s in range(first, first + n)}
        last = d["curve"][a[2]]["last"]
        return (d["planned"], d["family"], d["width"], int(d["write"]) > 12) == (int(a[2]), a[1], int(a[0]), "write" in a) and (d.get("form") == "terms") == ("terms" in a) \
            and {tuple(r) for r in d["rows"]} == want and len(d["rows"]) == len(want) == len(d["weights"]["rows"]) and d["weights"]["step"] == int(a[2]) and set(last) == {"near", "develop"} and all(len(v) == len(want) for v in last.values())
    return test


def expected(cmd):
    """[(record, test of wholeness, has weights)] or None if this program is not known."""
    p, a = cmd[0], [str(x) for x in cmd[1:]]
    whole = lambda d: d.get("complete") is True
    if p == "together.py":
        parts = [expected(x.split(":", 1)[1].split()) for x in a]
        return None if None in parts else sum(parts, [])
    if p in ("prepare.py", "prepare_marked.py"):
        return [(f"prepare_{a[0]}", prepared(a), True)] + [(f"prepare_{a[0]}_marks", lambda d: a[4] in d["marks"] and a[4] in d["seals"] and d["arguments"] == a, False)] * (p != "prepare.py")
    if p == "learn.py" and len(a) > 3:
        return [(f"learn_{a[1]}_{a[0]}_{a[3]}", learnt(a), True)]
    if p == "lineages.py" and a[0] == "run":
        return [(f"lineages_{a[1]}", lambda d: whole(d) and len(d["gens"]) == d["generations"] > 0 and d["name"] == a[1] and d["lineages"][0] == int(a[3]), False)]
    if p in ("confirm3.py", "confirm3b.py") and a[0] == "run":
        return [(f"confirm_{a[1]}", lambda d: sorted(d["loss"]) == sorted(d["bound"]) == ["changed", "home", "other"] and len({tuple(sorted(v)) for v in d["loss"].values()}) == 1, False)]
    if p in ("confirm3.py", "confirm3b.py") and a[0] == "replay":
        return [(f"confirm_{a[1]}_replay", lambda d: bool(d["bound"]) and len(d["batches"]) == 2, False)]
    if p == "capacity.py":
        return [(f"capacity_{a[0]}_{a[1]}", lambda d: bool(d["exam"]) and d["problems"] == d["steps"] * d["B"] and d["steps"] == int(options(a).get("steps", 6000)), True)]
    if p == "size.py":
        return [("size_improver", whole, False)] if "improver" in a else [("size", lambda d: "last weights" in d["reading"] and set(d["cells"]) == set(d["loss"]), False)]
    if p == "cells.py":
        return [("cells_terms" if "terms" in a else "cells", whole, False)]
    if p == "orders.py":
        if a[0] in ("read", "cost"):
            return [("orders" if a[0] == "read" else "orders_cost", whole, False)]
        t = expected(a[1:])
        return t + [(t[0][0] + "_order", lambda d: d["order"] == int(a[0]) and d["arguments"] == a[1:] and len(d["trace"]) == int(a[4]), False)]
    if p == "donor.py":
        return [("donor_joint", whole, False)]
    if p == "trials.py":
        if a[0] == "read":
            return [("trials", whole, False)]
        t = expected(a[1:])
        return t + [(t[0][0] + "_trials", lambda d: d["trials"] == int(a[0]) and d["arguments"] == a[1:], False)]
    if p == "scaled.py":
        return [("scaled", whole, False)]
    if p.startswith("../v3/"):                                                               # v3: program NAME ..; one record that repeats its arguments, weights from the programs that train
        k = p[6:-3]
        name = a[1] if k in ("everything", "invent") else a[0]                               # these two take their mode first, then NAME
        return [(f"v3_{k}_{name}", lambda d: whole(d) and d["arguments"] == a, k == "train")]
    if p == "join.py":
        return [(f"prepare_{a[0]}", lambda d: bool(d["rows"]), True)]
    return None


def digest(f):
    if not os.path.exists(f):
        return None
    h = hashlib.sha256()
    with open(f, "rb") as x:
        while b := x.read(1 << 22):
            h.update(b)
    return h.hexdigest()[:16]


def files(cmd):
    return [n + e for n, _, w in expected(cmd) or [] for e in ((".json", ".pt") if w else (".json",))]


def digests(cmd, runs):
    return {f: digest(os.path.join(runs, f)) for f in files(cmd)}


def same(records, runs):
    """What is no longer the file that was accepted."""
    return [f for f, h in (records or {}).items() if digest(os.path.join(runs, f if "." in f else f + ".json")) != h]      # names without ending: books of before 05:10 UTC


def made(cmd, runs, note=None):
    """-> ({file: digest}, [what is wrong]); ({}, None) for an unknown program. ``note``: what the parent of the attempt wrote down; None: legacy, by hand only."""
    want = expected(cmd)
    if want is None:
        return {}, None
    now, bad = digests(cmd, runs), []
    bad += [f"{f}: not there" for f, h in now.items() if h is None]
    if note is not None:
        if note.get("cmd") != list(cmd):
            bad.append("the note is of another command")
        bad += [f"{f}: not written by this attempt" for f, h in now.items() if h is not None and note.get("before", {}).get(f, "?") in (h, "?")]
        bad += [f"{f}: changed after this attempt" for f, h in now.items() if h is not None and note.get("after", {}).get(f) != h]
    for name, whole, _ in want:
        try:
            if now[name + ".json"] and not whole(json.load(open(os.path.join(runs, name + ".json")))):
                bad.append(f"{name}: not whole, or not what the command asks for")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            bad.append(f"{name}: {type(e).__name__}")
    return now, bad
