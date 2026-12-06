"""Grammar-level upper bound on the default-budget skeleton support (size <= 8, depth <= 4, BOOL root), using the
same canonicalisation as law.structure (same-operator associative chains flattened, then ops -> arity classes, all
children sorted). The generator's degeneracy filters (constant / passthrough nodes, double negation, trivial roots)
can only remove skeletons from this set. Compares with the REF vocabulary in the raw worlds.jsonl."""
import json, sys, functools, itertools
INT_OPS = {"ADD": 2, "SUB": 2, "MUL": 2, "MIN": 2, "MAX": 2, "SHR": 1, "ITE": 3}
BOOL_OPS = {"LT": 2, "EQ": 2, "AND": 2, "OR": 2, "NOT": 1}
ASSOC = {"ADD", "MUL", "MIN", "MAX", "AND", "OR"}
CLS = {"ADD": "A", "SUB": "A", "MUL": "A", "MIN": "A", "MAX": "A", "SHR": "U", "ITE": "T", "LT": "C", "EQ": "C", "AND": "B", "OR": "B", "NOT": "N"}
ARGT = {"ADD": "II", "SUB": "II", "MUL": "II", "MIN": "II", "MAX": "II", "SHR": "I", "ITE": "BII", "LT": "II", "EQ": "II", "AND": "BB", "OR": "BB", "NOT": "B"}
def ser(t): return t[0] if not t[1] else t[0] + "(" + ",".join(ser(c) for c in t[1]) + ")"
@functools.lru_cache(None)
def trees(typ, n, d):
    """set of op-level trees (op, children) with exactly n nodes and depth <= d (leaves = ('x', ()))."""
    out = set()
    if n == 1 and typ == "I":
        out.add(("x", ()))
    if d <= 1 or n < 2:
        return frozenset(out)
    ops = INT_OPS if typ == "I" else BOOL_OPS
    for op, ar in ops.items():
        types = ARGT[op]
        for split in compositions(n - 1, ar):
            for kids in itertools.product(*[trees(types[j], split[j], d - 1) for j in range(ar)]):
                out.add((op, tuple(kids)))
    return frozenset(out)
def compositions(n, k):
    if k == 1:
        if n >= 1: yield (n,)
        return
    for i in range(1, n):
        for rest in compositions(n - i, k - 1): yield (i,) + rest
def canon(t):
    op, kids = t
    if not kids: return t
    kids = [canon(c) for c in kids]
    if op in ASSOC:
        flat = []
        for c in kids: flat.extend(c[1] if c[0] == op else [c])
        kids = flat
    return (op, tuple(kids))
def skel(t):
    op, kids = t
    if not kids: return ("x", ())
    return (CLS[op], tuple(sorted((skel(c) for c in kids), key=ser)))
S = set()
for n in range(3, 9):
    for t in trees("B", n, 4):
        S.add(ser(skel(canon(t))))
V = {f for l in open(sys.argv[1]) for r in [json.loads(l)] if r["set"] == "REF" for f in r["fp"]["skeleton"]}
print(json.dumps({"grammar_skeletons_size<=8_depth<=4": len(S), "REF_vocabulary": len(V), "REF_not_in_grammar_set": sorted(V - S),
                  "grammar_not_in_REF": len(S - V), "examples_not_in_REF": sorted(S - V, key=len)[:25]}, indent=1))
