"""Which record a program of the queue leaves behind and how it is recognised as whole (R000026/F72). An exit code says that a program ended, not that its result is there. A job whose program is
known here is done only if every record was written after this very attempt began, can be read and is whole; the digest of each goes into the book. What a record means is still for its own reader,
which every consumer runs again. Programs that are not known here: only the exit code counts, and the book says so."""
import hashlib
import json
import os


def expected(cmd):
    """[(record, test of wholeness)] or None if this program is not known."""
    p, a = cmd[0], [str(x) for x in cmd[1:]]
    whole = lambda d: d.get("complete") is True
    if p == "together.py":
        parts = [expected(x.split(":", 1)[1].split()) for x in a]
        return None if None in parts else sum(parts, [])
    if p in ("prepare.py", "prepare_marked.py"):
        end = a[4]
        out = [(f"prepare_{a[0]}", lambda d: end in d["marks"] and all(len(v) == len(d["rows"]) for v in d["marks"][end].values()))]
        return out + [(f"prepare_{a[0]}_marks", lambda d: end in d["marks"] and end in d["seals"])] * (p != "prepare.py")
    if p == "learn.py":
        tag = f"learn_{a[1]}_{a[0]}" + (f"_{a[3]}" if len(a) > 3 else "")
        return [(tag, lambda d: d["planned"] == int(a[2]) and a[2] in d["curve"] and all(len(v) == len(d["rows"]) for v in d["curve"][a[2]]["last"].values()))]
    if p == "lineages.py" and a[0] == "run":
        return [(f"lineages_{a[1]}", lambda d: whole(d) and len(d["gens"]) == d["generations"])]
    if p in ("confirm3.py", "confirm3b.py") and a[0] == "run":
        return [(f"confirm_{a[1]}", lambda d: sorted(d["loss"]) == sorted(d["bound"]) == ["changed", "home", "other"] and len({tuple(sorted(v)) for v in d["loss"].values()}) == 1)]
    if p in ("confirm3.py", "confirm3b.py") and a[0] == "replay":
        return [(f"confirm_{a[1]}_replay", lambda d: bool(d["bound"]) and len(d["batches"]) == 2)]
    if p == "capacity.py":
        return [(f"capacity_{a[0]}_{a[1]}", lambda d: bool(d["exam"]) and d["problems"] == d["steps"] * d["B"])]
    if p == "size.py":
        return [("size_improver", whole)] if "improver" in a else [("size", lambda d: "last weights" in json.dumps(list(d.get("reading", {}))) and set(d["cells"]) == set(d["loss"]))]
    if p == "cells.py":
        return [("cells_terms" if "terms" in a else "cells", whole)]
    if p == "join.py":
        return [(f"prepare_{a[0]}", lambda d: bool(d["rows"]))]
    return None


def made(cmd, start, runs):
    """-> ({record: digest}, [what is missing or not whole]); ({}, None) for an unknown program."""
    want = expected(cmd)
    if want is None:
        return {}, None
    good, bad = {}, []
    for name, whole in want:
        f = os.path.join(runs, name + ".json")
        try:
            if os.path.getmtime(f) < start:
                bad.append(f"{name}: older than this attempt")
                continue
            b = open(f, "rb").read()
            if whole(json.loads(b)):
                good[name] = hashlib.sha256(b).hexdigest()[:16]
            else:
                bad.append(f"{name}: not whole")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            bad.append(f"{name}: {type(e).__name__}")
    return good, bad
