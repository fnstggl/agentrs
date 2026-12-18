"""$0 probe of factor-level verification: does some (segmenter, predicate[, negation]) from the learned libraries
reproduce EXACTLY which objects change between input and output, on every demonstration of a task? (the selection
factor alone, verified against data -- independent of the action and of whole-program equivalence)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from swm2.cl.library import Library
from swm2.carc.sandbox import run_programs
from swm2.cl.solve import _expand

T = json.load(open('/home/user/carc/ca100/tasks.json')); S = json.load(open('/home/user/carc/ca100/selection.json'))
libs = [Library.load(json.load(open('/home/user/carc/ca100/lib_fit_grouped2.json'))['library']),
        Library.load(json.load(open('/home/user/carc/ca100/lib_pertask.json'))['library'])]
PROBE = r'''
import json
_EX = __EX__
_SEG = [__SEG__]
_PRED = [__PRED__]
_PD = __PD__
def _changed(x, y, objs):
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        return None
    return frozenset(i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o))
def transform(arg):
    hits = 0
    for seg in _SEG:
        try:
            OB = [seg([r[:] for r in x]) for x, _ in _EX]
        except Exception:
            continue
        tgt = [_changed(x, y, o) for (x, y), o in zip(_EX, OB)]
        if any(t is None for t in tgt) or not any(tgt) or all(len(t) == len(o) for t, o in zip(tgt, OB)):
            continue
        for pi, pred in enumerate(_PRED):
            for pp in _PD[pi]:
                try:
                    sel = [frozenset(i for i, ob in enumerate(o) if pred(ob, o, x, **pp)) for (x, _), o in zip(_EX, OB)]
                except Exception:
                    continue
                if sel == tgt:
                    return [[1, _SEG.index(seg), pi, _PD[pi].index(pp), 0]]
                if [frozenset(range(len(o))) - s for s, o in zip(sel, OB)] == tgt:
                    return [[1, _SEG.index(seg), pi, _PD[pi].index(pp), 1]]
    return [[0, 0, 0, 0, 0]]
'''
def probe(tid, lib):
    t = T[tid]
    segs = [n for n, e in lib.entries.items() if e["kind"] == "objects"]
    preds = [n for n, e in lib.entries.items() if e["kind"] == "predicate"]
    if not preds:
        return None
    cols = sorted({c for p in t["train"] for g in p for r in g for c in r})
    pd = [_expand(lib.entries[n].get("domain") or {}, cols)[:40] for n in preds]
    src = lib.source(segs + preds) + "\n\n" + (PROBE.replace("__EX__", json.dumps(t["train"])).replace("__SEG__", ", ".join(segs))
                                                .replace("__PRED__", ", ".join(preds)).replace("__PD__", json.dumps(pd)))
    g, e = run_programs([src], [{}], wall_s=90, call_s=60)[0][0]
    if e is not None or not g or g[0][0] != 1:
        return None
    _, si, pi, ppi, neg = g[0]
    return {"seg": segs[si], "pred": preds[pi], "pp": pd[pi][ppi], "neg": bool(neg)}
out = {}
for name, ids in (("held_B", S["held_B"]),):
    def first(tid):
        for li, L in enumerate(libs):
            m = probe(tid, L)
            if m:
                return tid, {**m, "lib": li}
        return tid, None
    with ThreadPoolExecutor(max_workers=8) as ex:
        out.update(dict(ex.map(first, ids)))
json.dump(out, open("/home/user/carc/ca100/selection_matches.json", "w"), indent=1)
print("matched", sum(v is not None for v in out.values()), "of", len(out))
