"""Items 2 + 3 (ABSTRACTION ACQUISITION, DEDUP) on a learned part library (default lib_pe_online.json).

Static (AST, no execution):
  - every part's parameter domain (PartEngine._admit stores domain {} -> no parameters can ever be searched);
  - anti-unification by masking: (a) literal-masked (numbers/strings -> K, own name -> F), (b) additionally
    alpha-renamed (every identifier -> v0, v1, ... in order of appearance); parts sharing a masked form differ only in
    literals (a) or in literals + naming (b), i.e. ONE parameterised part covers the cluster;
  - pairwise token similarity of alpha-renamed code (difflib) for near-duplicates;
  - hard-coded colour literals (int 1..9 compared against a colour-like expression).
Behavioural (sandbox):
  - every predicate under each base segmenter, every action on up to 3 objects per segmenter, on the TRAIN inputs of
    the 262 selected tasks (exp, held_B, held_C, stream) [+ optionally all 1591 tasks];
  - classes of parts with identical behaviour on all probes (redundant parts _sig cannot see, learn.py:210-215);
  - greedy number of probe grids needed to separate all behaviourally distinct parts; fragile distinctions;
  - parametric-family membership: is a learned predicate identical on all probes to has_colour(K), size==K, ... ?
    is a learned action identical to delete / recolour(K)?
"""
from __future__ import annotations

import argparse
import ast
import collections
import difflib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor

from p1common import lib_entries, run_programs, save, sel, tasks

from swm2.cl.library import Library
from swm2.cl.objrule import BASE_OBJECTS

SEGS = [e["name"] for e in BASE_OBJECTS]
NS: dict = {}
for e in BASE_OBJECTS:
    exec(e["code"], NS)  # repository code (architecture segmenters), not generated code

HASH = r'''
def _h(v):
    s = str(v)
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % 1000000007
    return [int(d) for d in str(h).zfill(10)]
'''

PRED_DRV = HASH + r'''
_SEGS = [__SEGS__]
def transform(g):
    rows = []
    for seg in _SEGS:
        try:
            objs = seg([r[:] for r in g])
        except Exception:
            objs = []
        objs = objs[:120]
        vals = []
        for o in objs:
            try:
                vals.append(1 if __P__(o, objs, g) else 0)
            except Exception:
                vals.append(2)
        n = len(vals)
        rows.append([n // 100, n // 10 % 10, n % 10] + [8] * 27)
        for i in range(0, n, 30):
            ch = vals[i:i + 30]
            rows.append(ch + [8] * (30 - len(ch)))
    return rows
'''

ACT_DRV = HASH + r'''
_SEGS = [__SEGS__]
def transform(g):
    rows = []
    for seg in _SEGS:
        try:
            objs = seg([r[:] for r in g])
        except Exception:
            objs = []
        idx = sorted({0, len(objs) // 2, len(objs) - 1}) if objs else []
        for k in range(3):
            if k >= len(idx):
                rows.append([8] * 10)
                continue
            try:
                out = __A__([r[:] for r in g], objs[idx[k]], objs)
                rows.append(_h(out))
            except Exception as e:
                rows.append(_h("E" + type(e).__name__))
    return rows
'''


def py_hash(v) -> str:
    s = str(v)
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % 1000000007
    return str(h).zfill(10)


# ------------------------------------------------------------------------------------------- static analysis
class _Mask(ast.NodeTransformer):
    def __init__(self, own: str, alpha: bool) -> None:
        self.own, self.alpha, self.map = own, alpha, {}

    def _n(self, name: str) -> str:
        if name == self.own:
            return "F"
        if not self.alpha or name in dir(__builtins__) or name in SEGS:
            return name
        return self.map.setdefault(name, f"v{len(self.map)}")

    def visit_Constant(self, node):
        if isinstance(node.value, bool) or node.value is None:
            return node
        if isinstance(node.value, (int, float, str)):
            return ast.copy_location(ast.Name(id="K", ctx=ast.Load()), node)
        return node

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        # drop docstrings
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
        self.generic_visit(node)
        return node


def masked(code: str, own: str, alpha: bool) -> str:
    t = ast.parse(code)
    t = _Mask(own, alpha).visit(t)
    return ast.unparse(t)


def colour_literals(code: str) -> bool:
    """an int literal 1..9 used in a comparison (==, !=, in) -- the typical hard-coded colour of a narrow answer"""
    t = ast.parse(code)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare):
            for c in [n.left] + n.comparators:
                for m in ast.walk(c):
                    if isinstance(m, ast.Constant) and isinstance(m.value, int) and not isinstance(m.value, bool) \
                            and 1 <= m.value <= 9:
                        return True
    return False


def static(entries: list[dict]) -> dict:
    parts = [e for e in entries if e["kind"] in ("predicate", "action")]
    out = {"n_parts": len(parts), "kinds": dict(collections.Counter(e["kind"] for e in parts)),
           "empty_domain": sum(not e.get("domain") for e in parts),
           "hard_coded_colour_literal": {k: sum(colour_literals(e["code"]) for e in parts if e["kind"] == k)
                                         for k in ("predicate", "action")}}
    for alpha in (False, True):
        groups = collections.defaultdict(list)
        for e in parts:
            groups[(e["kind"], masked(e["code"], e["name"], alpha))].append(e["name"])
        multi = [v for v in groups.values() if len(v) > 1]
        out["alpha_renamed" if alpha else "literal_masked"] = {
            "classes": len(groups), "parts_in_multi_classes": sum(len(v) for v in multi),
            "multi_classes": [sorted(v) for v in multi]}
    # near-duplicates by token similarity of alpha-renamed code WITH literals kept
    toks = {}
    for e in parts:
        s = masked(e["code"], e["name"], True).replace("K", "K")
        toks[e["name"]] = (e["kind"], s.split())
    sims = []
    for a, b in itertools.combinations(sorted(toks), 2):
        if toks[a][0] != toks[b][0]:
            continue
        r = difflib.SequenceMatcher(None, toks[a][1], toks[b][1], autojunk=False).ratio()
        sims.append((round(r, 3), a, b))
    sims.sort(reverse=True)
    out["similarity_pairs_ge_0.9"] = sum(s >= 0.9 for s, _, _ in sims)
    out["similarity_pairs_ge_0.8"] = sum(s >= 0.8 for s, _, _ in sims)
    out["similarity_pairs_ge_0.7"] = sum(s >= 0.7 for s, _, _ in sims)
    out["similarity_top"] = sims[:15]
    # parts with at least one partner >= 0.8
    near = {a for s, a, b in sims if s >= 0.8} | {b for s, a, b in sims if s >= 0.8}
    out["parts_with_partner_ge_0.8"] = len(near)
    return out


# ------------------------------------------------------------------------------------------- behaviour
def probe_grids(scope: str) -> list:
    T = tasks()
    if scope == "probes":  # the 4 tiny grids learn._sig / _contract_ok use
        from swm2.cl.learn import PROBES
        return [g for g in PROBES]
    if scope == "all":
        ids = sorted(T)
    else:
        S = sel()
        ids = list(dict.fromkeys(S["exp"] + S["held_B"] + S["held_C"] + S["stream"]))
    gs = []
    for t in ids:
        for x, _ in T[t]["train"]:
            gs.append(x)
    return gs


def decode_pred(g) -> list:
    out, i = [], 0
    for _ in SEGS:
        n = g[i][0] * 100 + g[i][1] * 10 + g[i][2]
        i += 1
        vals = []
        while len(vals) < n:
            vals += [v for v in g[i] if v != 8][: n - len(vals)]
            i += 1
        out.append(tuple(vals))
    return out


def run_part(lib: Library, e: dict, grids: list, chunk: int, full_src: bool) -> list:
    src = lib.source(None if full_src else [e["name"]] + SEGS)
    drv = (PRED_DRV.replace("__P__", e["name"]) if e["kind"] == "predicate" else ACT_DRV.replace("__A__", e["name"])) \
        .replace("__SEGS__", ", ".join(SEGS))
    res = []
    for i in range(0, len(grids), chunk):
        part = grids[i:i + chunk]
        r = run_programs([src + "\n\n" + drv], part, wall_s=60 + 6 * len(part), call_s=6.0, mem_mb=256)[0]
        for g, err in r:
            if err is not None:
                res.append(("ERR", err[:60]))
            elif e["kind"] == "predicate":
                res.append(tuple(decode_pred(g)))
            else:
                res.append(tuple("".join(map(str, row)) for row in g))
    return res


def families(grids: list) -> dict:
    """behaviour of simple parametric predicate families, same encoding as PRED_DRV (computed here: our own code)."""
    fam = collections.defaultdict(list)
    for g in grids:
        h, w = len(g), len(g[0])
        per = collections.defaultdict(list)
        for s in SEGS:
            objs = NS[s]([r[:] for r in g])[:120]
            sizes = [len(o) for o in objs]
            cols = [collections.Counter(c for _, _, c in o).most_common(1)[0][0] for o in objs]
            cc = collections.Counter(cols)
            for k in range(1, 10):
                per[f"has_colour={k}"].append(tuple(int(any(c == k for _, _, c in o)) for o in objs))
                per[f"main_colour={k}"].append(tuple(int(c == k) for c in cols))
            for k in range(1, 13):
                per[f"size=={k}"].append(tuple(int(z == k) for z in sizes))
                per[f"size>={k}"].append(tuple(int(z >= k) for z in sizes))
            mx, mn = (max(sizes), min(sizes)) if sizes else (0, 0)
            per["largest"].append(tuple(int(z == mx) for z in sizes))
            per["smallest"].append(tuple(int(z == mn) for z in sizes))
            per["touches_border"].append(tuple(int(any(r in (0, h - 1) or c in (0, w - 1) for r, c, _ in o)) for o in objs))
            per["rarest_colour"].append(tuple(int(cc[c] == min(cc.values())) for c in cols) if cols else ())
            per["commonest_colour"].append(tuple(int(cc[c] == max(cc.values())) for c in cols) if cols else ())
            per["single_cell"].append(tuple(int(z == 1) for z in sizes))
            per["wider_than_tall"].append(tuple(int((max(c for _, c, _ in o) - min(c for _, c, _ in o)) >
                                                    (max(r for r, _, _ in o) - min(r for r, _, _ in o))) for o in objs))
            per["taller_than_wide"].append(tuple(int((max(c for _, c, _ in o) - min(c for _, c, _ in o)) <
                                                     (max(r for r, _, _ in o) - min(r for r, _, _ in o))) for o in objs))
            per["unique_shape"].append(tuple(
                int(sum(1 for p in objs if sorted((r - min(a for a, _, _ in p), c - min(b for _, b, _ in p)) for r, c, _ in p)
                        == sorted((r - min(a for a, _, _ in o), c - min(b for _, b, _ in o)) for r, c, _ in o)) == 1)
                for o in objs))
        for k, v in per.items():
            fam[k].append(tuple(v))
    return fam


def act_families(grids: list) -> dict:
    fam = collections.defaultdict(list)
    for g in grids:
        bg = max(range(10), key=lambda c: sum(r.count(c) for r in g))
        per = collections.defaultdict(list)
        for s in SEGS:
            objs = NS[s]([r[:] for r in g])
            idx = sorted({0, len(objs) // 2, len(objs) - 1}) if objs else []
            for k in range(3):
                if k >= len(idx):
                    for f in ["delete"] + [f"recolour={c}" for c in range(10)] + ["identity"]:
                        per[f].append("8" * 10)
                    continue
                o = objs[idx[k]]
                out = [r[:] for r in g]
                for r, c, _ in o:
                    out[r][c] = bg
                per["delete"].append(py_hash(out))
                for col in range(10):
                    out = [r[:] for r in g]
                    for r, c, _ in o:
                        out[r][c] = col
                    per[f"recolour={col}"].append(py_hash(out))
                per["identity"].append(py_hash([r[:] for r in g]))
        for f, v in per.items():
            fam[f].append(tuple(v))
    return fam


def greedy_separate(vecs: dict, n_probes: int) -> dict:
    """minimum (greedy) number of probe indices that separate every pair of behaviourally distinct parts."""
    names = sorted(vecs)
    classes = collections.defaultdict(list)
    for n in names:
        classes[vecs[n]].append(n)
    reps = [v[0] for v in classes.values()]
    pairs = {(a, b) for a, b in itertools.combinations(reps, 2)}
    chosen = []
    diff = {p: {i for i in range(n_probes) if vecs[p[0]][i] != vecs[p[1]][i]} for p in pairs}
    fragile = {k: sum(len(d) <= k for d in diff.values()) for k in (1, 2, 5, 10)}
    left = set(pairs)
    while left:
        cnt = collections.Counter(i for p in left for i in diff[p])
        if not cnt:
            break
        i, _ = cnt.most_common(1)[0]
        chosen.append(i)
        left = {p for p in left if i not in diff[p]}
    return {"distinct_classes": len(reps), "redundant_classes": {k[:0] or "|".join(v): len(v) for k, v in classes.items() if len(v) > 1},
            "probes_needed_greedy": len(chosen), "pairs": len(pairs), "fragile_pairs_separated_by_le_k_probes": fragile,
            "min_separating_probes_hist": dict(collections.Counter(min(len(d), 20) for d in diff.values()))}


def behaviour(entries: list[dict], grids: list, workers: int, chunk: int, full_src: bool) -> dict:
    lib = Library([dict(e) for e in entries])
    parts = [e for e in entries if e["kind"] in ("predicate", "action")]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = dict(zip([e["name"] for e in parts], ex.map(lambda e: run_part(lib, e, grids, chunk, full_src), parts)))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="lib_pe_online.json")
    ap.add_argument("--scope", default="sel", choices=["sel", "all", "probes"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=80)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    entries = lib_entries(a.lib)
    out = {"lib": a.lib, "static": static(entries)}
    print(json.dumps(out["static"], indent=1)[:4000])
    grids = probe_grids(a.scope)
    out["n_probe_grids"] = len(grids)
    beh = behaviour(entries, grids, a.workers, a.chunk, full_src=False)
    kinds = {e["name"]: e["kind"] for e in entries}
    errs = {n: sum(1 for v in r if v and v[0] == "ERR") for n, r in beh.items()}
    out["probe_errors"] = {n: c for n, c in errs.items() if c}
    for kind in ("predicate", "action"):
        vecs = {n: tuple(r) for n, r in beh.items() if kinds[n] == kind}
        out[f"behaviour_{kind}"] = greedy_separate(vecs, len(grids))
        # restricted to the default segmenter (objects_by_colour_4), which the engine tries first
        if kind == "predicate":
            v4 = {n: tuple(x[0] if x and x[0] != "ERR" else x for x in r) for n, r in beh.items() if kinds[n] == kind}
            out["behaviour_predicate_seg4_only"] = greedy_separate(v4, len(grids))
    # parametric families
    fam = families(grids)
    fam_hit = {}
    for n, r in beh.items():
        if kinds[n] != "predicate":
            continue
        hits = [f for f, v in fam.items() if tuple(v) == tuple(tuple(x) if x[0] != "ERR" else x for x in r)]
        hits4 = [f for f, v in fam.items() if tuple(x[0] for x in v) == tuple(x[0] if x[0] != "ERR" else None for x in r)]
        fam_hit[n] = {"all_segs": hits, "seg4": hits4}
    out["pred_family_members"] = {n: v for n, v in fam_hit.items() if v["all_segs"] or v["seg4"]}
    out["pred_family_count"] = {"all_segs": sum(bool(v["all_segs"]) for v in fam_hit.values()),
                                "seg4": sum(bool(v["seg4"]) for v in fam_hit.values()), "of": len(fam_hit)}
    afam = act_families(grids)
    ahit = {}
    for n, r in beh.items():
        if kinds[n] != "action":
            continue
        flat = tuple(x for row in r for x in (row if row[0] != "ERR" else ("ERR",) * 9))
        ahit[n] = [f for f, v in afam.items() if tuple(x for row in v for x in row) == flat]
    out["act_family_members"] = {n: v for n, v in ahit.items() if v}
    out["act_family_count"] = {"n": sum(bool(v) for v in ahit.values()), "of": len(ahit)}
    save(f"item23_{a.lib.replace('.json', '')}_{a.scope}{a.tag}.json", out)
    show = {k: v for k, v in out.items() if k not in ("static",)}
    print(json.dumps(show, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
