"""FIT, don't append: consolidation of experience into a shared factored library + a learned recogniser.

1. consolidate(): JOINT refactoring of all experienced solutions (batches through `learn.compress`), each batch
   written in terms of the library fitted so far. Every experienced task's solution is re-expressed in the current
   vocabulary (its CANONICAL program). An update is kept only if the canonical program reproduces the task's
   demonstrations and its original test outputs exactly (retention constraint: nothing previously solved is lost).
   Learned entries that no canonical program uses are RETIRED from search (kept for dependencies), so search space
   tracks what experience supports instead of everything ever written.
2. Recogniser (parametric, small): which library entries a task needs, from generic task features. Trained FROM
   SCRATCH at every consolidation on the full replay set: the canonical decompositions of all experienced tasks plus
   DREAMED tasks (canonical programs with one library call swapped for another entry of the same kind, run on real
   experienced inputs: labelled examples of the learned task space, generated without any external label). Full
   replay means no catastrophic forgetting; and the recogniser only ORDERS search and selection -- verification
   still decides correctness -- so an error in it costs speed, never a stored ability.
"""
from __future__ import annotations

import json
import math
import random
import re
from typing import Any

import numpy as np

from swm2.carc.sandbox import run_programs

from .features import _objects, features, struct_vec
from .learn import compress, used_names
from .library import Library


# ------------------------------------------------------------------------------------------- consolidation
def consolidate(chat: Any, lib: Library, items: list[dict[str, Any]], *, batch: int = 8, step: int = 0,
                rng_seed: int = 0) -> dict[str, Any]:
    """items: [{key, pairs, tests, program, test_outs}]. Mutates lib. -> {canonical: {key: program}, report}."""
    order = items[:]
    random.Random(rng_seed).shuffle(order)  # mix tasks so a batch spans several kinds of rule
    canonical: dict[str, str] = {}
    rep = {"batches": [], "usd": 0.0}
    for b in range(0, len(order), batch):
        cr = compress(chat, lib, order[b:b + batch], step=step + b)
        rep["usd"] += cr.get("usd", 0.0)
        canonical.update(cr.get("programs", {}))
        rep["batches"].append({"verified": len(cr.get("verified", [])), "admitted": len(cr.get("admitted", [])),
                               "proposed": cr.get("proposed", 0), "parse": cr.get("parse", True)})
    for it in items:  # tasks whose refactoring did not verify keep their original program (retention)
        canonical.setdefault(it["key"], it["program"])
    usage = usage_of(lib, canonical)
    retired = [n for n, e in lib.entries.items() if e["origins"] != ["base"] and usage.get(n, 0) == 0]
    for n in lib.entries:
        lib.entries[n]["retired"] = n in retired
        lib.entries[n]["stats"]["canonical_uses"] = usage.get(n, 0)
    rep.update(canonical_in_library=sum(bool(used_names(lib, p)) for p in canonical.values()),
               retired=len(retired), active=len(lib.entries) - len(retired), usd=round(rep["usd"], 4))
    return {"canonical": canonical, "report": rep}


def usage_of(lib: Library, canonical: dict[str, str]) -> dict[str, int]:
    use: dict[str, int] = {}
    for p in canonical.values():
        for n in set(used_names(lib, p)):
            use[n] = use.get(n, 0) + 1
    return use


# ------------------------------------------------------------------------------------------- task features
def task_vec(pairs: list[list[Any]]) -> dict[str, float]:
    """Generic description of a task's demonstrations (no learned component)."""
    v = dict(struct_vec(pairs))
    for t in features(pairs):
        v["tok:" + t] = 1.0
    sizes_in, sizes_out = [], []
    for x, y in pairs:
        sizes_in.append(_objects(x))
        sizes_out.append(_objects(y))
        bg = max(range(10), key=lambda c: sum(r.count(c) for r in x))
        cx = [sum(r.count(c) for r in x) for c in range(10)]
        cy = [sum(r.count(c) for r in y) for c in range(10)]
        tot_x, tot_y = sum(cx), sum(cy)
        for c in range(10):
            if c == bg:
                continue
            v["col_gain"] = v.get("col_gain", 0.0) + max(0, cy[c] / tot_y - cx[c] / tot_x) / len(pairs)
            v["col_loss"] = v.get("col_loss", 0.0) + max(0, cx[c] / tot_x - cy[c] / tot_y) / len(pairs)
        if len(x) == len(y) and len(x[0]) == len(y[0]):
            rows = sum(any(a != b for a, b in zip(rx, ry)) for rx, ry in zip(x, y)) / len(x)
            cols = sum(any(x[i][j] != y[i][j] for i in range(len(x))) for j in range(len(x[0]))) / len(x[0])
            v["rows_changed"] = v.get("rows_changed", 0.0) + rows / len(pairs)
            v["cols_changed"] = v.get("cols_changed", 0.0) + cols / len(pairs)
    v["log_obj_in"] = math.log1p(sum(sizes_in) / len(sizes_in))
    v["log_obj_out"] = math.log1p(sum(sizes_out) / len(sizes_out))
    return v


# ------------------------------------------------------------------------------------------- dreams
def dream(lib: Library, canonical: dict[str, str], inputs: list[Any], *, n_per: int = 6, seed: int = 0,
          max_total: int = 400) -> list[dict[str, Any]]:
    """Synthetic labelled tasks from the learned task space: swap ONE library call in a canonical program for another
    active entry of the same kind, run the mutant on real experienced inputs (sandbox), keep non-trivial outputs."""
    rng = random.Random(seed)
    active = {k: [n for n, e in lib.entries.items() if e["kind"] == k and not e.get("retired")]
              for k in ("stage", "predicate", "action", "objects", "helper")}
    jobs = []
    for key, prog in canonical.items():
        used = [n for n in used_names(lib, prog) if re.search(rf"\b{n}\b", prog)]
        swappable = [n for n in used if len(active.get(lib.entries[n]["kind"], [])) > 1]
        for _ in range(n_per):
            if not swappable:
                break
            a = rng.choice(swappable)
            b = rng.choice([m for m in active[lib.entries[a]["kind"]] if m != a])
            mutant = re.sub(rf"\b{a}\b", b, prog)
            xs = rng.sample(inputs, k=min(3, len(inputs)))
            jobs.append((mutant, xs))
    rng.shuffle(jobs)
    out = []
    for mutant, xs in jobs[:max_total]:
        names = used_names(lib, mutant)
        res = run_programs([lib.source(names) + "\n\n" + mutant], xs, wall_s=30)[0]
        pairs = [[x, g] for x, (g, e) in zip(xs, res) if e is None and g is not None]
        if len(pairs) >= 2 and any(x != y for x, y in pairs):
            out.append({"pairs": pairs, "labels": sorted(set(names))})
    return out


# ------------------------------------------------------------------------------------------- recogniser
class Recognizer:
    """One-vs-rest logistic regression from task features to 'entry used'. Small, retrained from scratch each
    consolidation on real canonical decompositions + dreams (weighted)."""

    def __init__(self, obj: dict[str, Any] | None = None) -> None:
        o = obj or {}
        self.feats: list[str] = o.get("feats", [])
        self.labels: list[str] = o.get("labels", [])
        self.mu = np.array(o.get("mu", []), dtype=float)
        self.sd = np.array(o.get("sd", []), dtype=float)
        self.W = np.array(o.get("W", []), dtype=float)
        self.b = np.array(o.get("b", []), dtype=float)

    def export(self) -> dict[str, Any]:
        return {"feats": self.feats, "labels": self.labels, "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "W": self.W.tolist(), "b": self.b.tolist()}

    def _X(self, vs: list[dict[str, float]]) -> np.ndarray:
        X = np.array([[v.get(f, 0.0) for f in self.feats] for v in vs], dtype=float)
        return (X - self.mu) / self.sd

    def fit(self, vecs: list[dict[str, float]], labels: list[list[str]], weights: list[float],
            l2: float = 1.0, iters: int = 600, lr: float = 0.3) -> "Recognizer":
        self.feats = sorted(set().union(*vecs))
        self.labels = sorted(set().union(*map(set, labels)))
        X = np.array([[v.get(f, 0.0) for f in self.feats] for v in vecs], dtype=float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        Y = np.array([[1.0 if l in ls else 0.0 for l in self.labels] for ls in labels])
        w = np.array(weights, dtype=float)[:, None]
        W = np.zeros((X.shape[1], Y.shape[1]))
        b = np.log((Y * w).sum(0) + 0.5) - np.log(((1 - Y) * w).sum(0) + 0.5)
        for _ in range(iters):
            P = 1 / (1 + np.exp(-(X @ W + b)))
            G = (P - Y) * w
            W -= lr * (X.T @ G / w.sum() + l2 * W / len(X))
            b -= lr * G.sum(0) / w.sum()
        self.W, self.b = W, b
        return self

    def scores(self, pairs: list[list[Any]]) -> dict[str, float]:
        if not self.labels:
            return {}
        p = 1 / (1 + np.exp(-(self._X([task_vec(pairs)]) @ self.W + self.b)))[0]
        return dict(zip(self.labels, p.tolist()))


def train_recognizer(lib: Library, canonical: dict[str, str], task_pairs: dict[str, list], dreams: list[dict[str, Any]],
                     dream_weight: float = 0.3) -> Recognizer:
    vecs, labs, ws = [], [], []
    for key, prog in canonical.items():
        vecs.append(task_vec(task_pairs[key]))
        labs.append(sorted(set(used_names(lib, prog))))
        ws.append(1.0)
    for d in dreams:
        vecs.append(task_vec(d["pairs"]))
        labs.append(d["labels"])
        ws.append(dream_weight)
    return Recognizer().fit(vecs, labs, ws)


__all__ = ["consolidate", "usage_of", "task_vec", "dream", "Recognizer", "train_recognizer", "fit_global", "fit_grouped",
           "finalize_fit"]


# ------------------------------------------------------------------------------------------- global fitting (v2)
GLOBAL = """You design a SHARED LIBRARY for grid puzzles (a grid is a list of rows of integers 0-9). Below are VERIFIED \
programs, each solving a different puzzle. Many puzzles are built from the same few ingredients: a way of finding \
cells/objects/regions (segmentation), a way of SELECTING some of them (a property), and an ACTION applied to the \
selected ones -- with different parameters (colours, directions, sizes). Your job: find those shared ingredients.

Write library functions so that EVERY program can be rewritten as a SHORT composition of them, and so that each \
function is used by SEVERAL programs (a function used by one program only is a failure unless nothing else fits). \
Use this shared object interface so selections and actions recombine:
- an object is a list of (row, col, colour) tuples (it can be a connected shape, a line, a band, or any cell set);
- kind objects:   def f(grid, **params) -> list of objects
- kind predicate: def f(obj, objs, grid, **params) -> bool
- kind action:    def f(grid, obj, objs, **params) -> NEW grid (does one thing to that object)
- kind stage:     def f(grid, **params) -> grid ;  kind helper: any other reusable function
Already defined: apply_rule(grid, objects_fn, predicate_fn, action_fn, op={}, pp={}, ap={}, negate=False) and \
select_crop(grid, objects_fn, predicate_fn, op={}, pp={}, negate=False). Every parameter needs a small finite \
domain (a list of values, or "colour"). Standard library only; never modify an input grid.

Reply in EXACTLY this format, nothing else:
FUNCTION <name> | <kind> | <domain as JSON, {} if none> | <one-line doc>
```python
def <name>(...):
    ...
```
(repeat for every function), then for every program one line:
USES <puzzle id>: <comma-separated function names>"""

REWRITE = """Rewrite the verified program below as a SHORT `transform(grid)` that calls the LIBRARY functions listed \
(they are already defined; apply_rule and select_crop too). Keep its behaviour exactly. Use library functions for \
everything they cover; add only minimal glue code. Reply with ONE ```python block defining transform."""


def _parse_global(text: str) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    fns = []
    for m in re.finditer(r"FUNCTION\s+([a-z_][a-z0-9_]*)\s*\|\s*(\w+)\s*\|\s*(\{.*?\})\s*\|\s*(.*?)\n\s*```(?:python)?\n(.*?)```",
                         text or "", re.S):
        name, kind, dom, doc, code = m.groups()
        try:
            dom = json.loads(dom)
        except ValueError:
            dom = {}
        if kind not in ("stage", "helper", "objects", "predicate", "action") or f"def {name}" not in code:
            continue
        if not isinstance(dom, dict) or not all(v == "colour" or isinstance(v, list) for v in dom.values()):
            dom = {}
        fns.append({"name": name, "kind": kind, "domain": dom if kind != "helper" else {}, "doc": doc.strip()[:200],
                    "code": code.rstrip()})
    uses = {}
    for m in re.finditer(r"USES\s+([^:\n]+):\s*(.*)", text or ""):
        uses[m.group(1).strip()] = [x.strip() for x in m.group(2).split(",") if x.strip()]
    return fns, uses


def fit_global(chat: Any, lib: Library, items: list[dict[str, Any]], *, step: int = 0, workers: int = 6,
               max_tokens: int = 32000, finalize: bool = True) -> dict[str, Any]:
    """Global fitting: (1) ONE call sees every verified program and proposes a shared typed library; (2) each program
    is rewritten against it and kept only if it reproduces its task exactly; (3) entries no rewritten program uses
    are retired. -> {canonical, report}."""
    from concurrent.futures import ThreadPoolExecutor

    from .learn import _sig
    from .solve import program_of, render, shape
    parts = []
    for it in items:
        x, y = it["pairs"][0]
        parts.append(f"PUZZLE {it['key']} (example: input {shape(x)} -> output {shape(y)})\n```python\n{it['program']}\n```")
    res = chat([{"role": "system", "content": GLOBAL}, {"role": "user", "content": "\n\n".join(parts)}], max_tokens=max_tokens)
    usd = float(getattr(getattr(res, "usage", None), "cost_usd", 0.0) or 0.0)
    fns, uses = _parse_global(getattr(res, "text", "") or "")
    admitted = []
    for f in fns:
        if f["name"] in lib.entries:
            continue
        sig = _sig(f, lib.source() + "\n\n" + "\n\n".join(g["code"] for g in fns if g is not f))
        if not sig:
            continue
        name, _ = lib.admit({**f, "sig": sig}, origin="global", step=step)
        admitted.append(name)
    for n in admitted:
        lib.entries[n]["deps"] = lib.deps_of(lib.entries[n]["code"], n)
    api_all = lib.api([n for n in lib.entries])

    def rewrite(it):
        planned = [n for n in uses.get(it["key"], []) if n in lib.entries]
        api = lib.api(lib.closure(planned)) if planned else api_all
        msgs = [{"role": "system", "content": REWRITE},
                {"role": "user", "content": f"LIBRARY:\n{api}\n\nVERIFIED PROGRAM:\n```python\n{it['program']}\n```"}]
        cost = 0.0
        for attempt in range(2):
            r = chat(msgs, max_tokens=12000)
            cost += float(getattr(getattr(r, "usage", None), "cost_usd", 0.0) or 0.0)
            prog = program_of(getattr(r, "text", "") or "")
            if not prog:
                continue
            names = used_names(lib, prog)
            out = run_programs([lib.source(names) + "\n\n" + prog], [x for x, _ in it["pairs"]] + list(it["tests"]))[0]
            demo_ok = all(e is None and g == y for (g, e), (_, y) in zip(out[:len(it["pairs"])], it["pairs"]))
            test_ok = [g for g, _ in out[len(it["pairs"]):]] == list(it["test_outs"])
            if demo_ok and test_ok and names:
                return it["key"], prog, cost
            bad = "it does not reproduce the original behaviour" if not (demo_ok and test_ok) else "it calls no library function"
            msgs = msgs + [{"role": "assistant", "content": getattr(r, "text", "") or ""},
                           {"role": "user", "content": f"That rewrite fails: {bad}. Fix it; reply with one ```python block."}]
        return it["key"], None, cost
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(rewrite, items))
    canonical = {k: p for k, p, _ in outs if p}
    usd += sum(c for _, _, c in outs)
    if not finalize:
        return {"canonical": canonical, "report": {"proposed": len(fns), "admitted": len(admitted), "rewritten": len(canonical),
                                                   "programs": len(items), "usd": round(usd, 4),
                                                   "finish_ok": bool(fns)}}
    for it in items:
        canonical.setdefault(it["key"], it["program"])
    return {"canonical": canonical, "report": finalize_fit(lib, canonical, usd=usd, extra={"proposed": len(fns), "admitted": len(admitted)})}


def finalize_fit(lib: Library, canonical: dict[str, str], *, usd: float = 0.0, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Usage over ALL canonical programs; retire learned entries no canonical program uses."""
    usage = usage_of(lib, canonical)
    for n, e in lib.entries.items():
        e["stats"]["canonical_uses"] = usage.get(n, 0)
        e["retired"] = e["origins"] != ["base"] and usage.get(n, 0) == 0
        for k, p in canonical.items():
            if n in used_names(lib, p) and k not in e["stats"]["used_tasks"]:
                e["stats"]["used_tasks"].append(k)
    learned = [e for e in lib.entries.values() if e["origins"] != ["base"]]
    rep = {**(extra or {}), "programs": len(canonical),
           "rewritten_into_library": sum(bool(used_names(lib, p)) for p in canonical.values()),
           "active": sum(not e.get("retired") for e in learned), "retired": sum(bool(e.get("retired")) for e in learned),
           "reused_by_2plus": sum(e["stats"]["canonical_uses"] >= 2 for e in learned),
           "kinds_active": {k: sum(e["kind"] == k and not e.get("retired") for e in learned)
                            for k in ("stage", "helper", "objects", "predicate", "action")}, "usd": round(usd, 4)}
    return rep


def _tokens(prog: str) -> set[str]:
    return set(re.findall(r"[a-z_][a-z0-9_]{2,}", prog)) - {"def", "for", "return", "range", "len", "grid", "transform",
                                                           "and", "not", "else", "elif", "while", "true", "false", "none"}


def fit_grouped(chat: Any, lib: Library, items: list[dict[str, Any]], *, group: int = 5, workers: int = 6) -> dict[str, Any]:
    """Similarity-grouped joint fitting: programs that look alike (code vocabulary + structural task description) are
    fitted together, group by group, each group written in terms of the library fitted so far; usage and retirement
    are computed once over ALL canonical programs."""
    from .features import nearest
    vecs = {it["key"]: task_vec(it["pairs"]) for it in items}
    toks = {it["key"]: _tokens(it["program"]) for it in items}
    left = [it["key"] for it in items]
    by = {it["key"]: it for it in items}
    groups = []
    while left:
        seed = left[0]
        others = left[1:]
        if not others:
            groups.append([seed])
            break
        near = dict(nearest(vecs[seed], [vecs[k] for k in others], len(others)))
        sim = {k: 0.5 * near.get(i, 0.0) + 0.5 * len(toks[seed] & toks[k]) / max(1, len(toks[seed] | toks[k]))
               for i, k in enumerate(others)}
        g = [seed] + sorted(others, key=lambda k: -sim[k])[:group - 1]
        groups.append(g)
        left = [k for k in left if k not in g]
    canonical: dict[str, str] = {}
    usd, reps = 0.0, []
    for gi, g in enumerate(groups):
        r = fit_global(chat, lib, [by[k] for k in g], step=gi, workers=workers, finalize=False)
        canonical.update(r["canonical"])
        usd += r["report"]["usd"]
        reps.append(r["report"])
    for it in items:
        canonical.setdefault(it["key"], it["program"])
    rep = finalize_fit(lib, canonical, usd=usd, extra={"groups": len(groups),
                                                       "group_reports": reps})
    return {"canonical": canonical, "report": rep}
