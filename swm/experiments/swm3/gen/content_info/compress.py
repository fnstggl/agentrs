"""content_info (b)+(c): how much information can a library of programs carry about a NEW family's correct program?

Experimenter only, free (no sandbox, no model). Reads $CI_SCRATCH/progs.jsonl (extract.py) and the stream final state.

Targets: distinct correct programs of the 24 held-out families (<= 2 per family: one per model where possible).
Libraries (lists of program texts), each at matched BYTE size B (x-axis, also expressed as k program-units):
  STREAM   verified programs of the 25 stream families (one per family; f200r final state) [+ HELPERS variant]
  EVAL     correct programs of the OTHER held-out families (leave-one-family-out)
  BASE     inconsistent proposals of the OTHER held-out families from arms whose prompts held no stream knowledge
           (A, A_esc, R_gen); same model mixture, same boilerplate and style, no correctness: proxy of what the
           generator's own prior already carries (theta)
  STDLIB   Python standard-library function definitions (generic Python of the same size)
Measures for a target p and library L:
  zlib preset-dictionary gain   G = bits(p) - bits(p | zdict=L)   (window 32 KB; B <= 30 KB)
  normalised gain               G / bits(p)
  AST sub-tree share            share of p's sub-trees of >= m nodes (names, args, constants abstracted) that occur
                                in L (m = 5, 10, 20)
Vocabulary vs structure: (R) library identifiers renamed to random per-unit tokens (vocabulary removed);
(N) both library and target alpha-normalised (names by first occurrence): structure only.
Part (c): the same measures (full STREAM, EVAL, BASE) for Haiku proposals of no-knowledge arms by outcome
(correct / consistent-but-wrong / inconsistent), family-clustered.
Outputs: count-only JSON in swm/results/swm3/gen/content_info/ (families as ordinals; no programs).
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import random
import statistics
import sys
import zlib
from collections import defaultdict
from pathlib import Path

SCR = Path(os.environ.get("CI_SCRATCH", "/tmp/claude-0/s/454347990715/scratchpad/ci"))
RES = Path("/home/user/agentrs/swm/results/swm3/gen/content_info")
CLEAN_ARMS = {"A", "A_esc", "R_gen"}
BUILTINS = set(dir(builtins))
DRAWS = 8
SIZES_K = [1, 2, 4, 8, 12, 16, 20]          # library size in program-units of the mean unit length (bytes = k * U)


# ----------------------------------------------------------------------------------------------- text transforms
class _Rename(ast.NodeTransformer):
    """Rename user identifiers. mode 'rand': random tokens per unit; mode 'alpha': by first occurrence."""

    def __init__(self, mode: str, rng: random.Random):
        self.mode, self.rng, self.m = mode, rng, {}

    def _n(self, name: str) -> str:
        if name in BUILTINS or name == "transform":
            return name
        if name not in self.m:
            if self.mode == "alpha":
                self.m[name] = f"v{len(self.m)}"
            else:
                self.m[name] = "".join(self.rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(7))
        return self.m[name]

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node


_REN: dict = {}


def renamed(src: str, mode: str, seed: int) -> str:
    key = (src, mode, seed)
    if key not in _REN:
        _REN[key] = rename(src, mode, hash(src) & 0xFFFF if mode == "rand" else 0)
    return _REN[key]


def rename(src: str, mode: str, seed: int = 0) -> str:
    try:
        t = ast.parse(src)
    except SyntaxError:
        return src
    try:
        return ast.unparse(_Rename(mode, random.Random(seed)).visit(t))
    except Exception:  # noqa: BLE001
        return src


def canon(src: str) -> str:
    """Docstrings/comments removed, formatting normalised (ast.unparse), names kept."""
    try:
        t = ast.parse(src)
    except SyntaxError:
        return src
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return ast.unparse(t)


# ----------------------------------------------------------------------------------------------- measures
def zbits(p: bytes, zdict: bytes | None = None) -> int:
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, zdict) if zdict else \
        zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return 8 * len(c.compress(p) + c.flush())


def _shape(n: ast.AST) -> tuple[str, int]:
    """Abstracted sub-tree string and its node count."""
    if isinstance(n, ast.Name):
        return "N", 1
    if isinstance(n, ast.arg):
        return "A", 1
    if isinstance(n, ast.Constant):
        return "K", 1
    parts, size = [type(n).__name__], 1
    for f, v in ast.iter_fields(n):
        if f in ("ctx", "type_comment", "lineno", "col_offset", "end_lineno", "end_col_offset"):
            continue
        if isinstance(v, ast.AST):
            s, k = _shape(v); parts.append(s); size += k
        elif isinstance(v, list):
            sub = []
            for x in v:
                if isinstance(x, ast.AST):
                    s, k = _shape(x); sub.append(s); size += k
            parts.append("[" + ",".join(sub) + "]")
        elif f in ("attr", "op"):
            parts.append(str(v))
        elif f in ("name",):
            parts.append("F")
    return "(" + " ".join(parts) + ")", size


def subtrees(src: str, m: int) -> set[str]:
    try:
        t = ast.parse(src)
    except SyntaxError:
        return set()
    out = set()
    for n in ast.walk(t):
        if isinstance(n, (ast.expr, ast.stmt)):
            s, k = _shape(n)
            if k >= m:
                out.add(s)
    return out


# ----------------------------------------------------------------------------------------------- data
def load():
    rows = [json.loads(x) for x in (SCR / "progs.jsonl").read_text().splitlines()]
    for r in rows:
        r["ctext"] = canon(r["prog"]) if r["prog"] else None
    state = json.loads(Path("/home/user/carc/runs/f200r_ours/final-state.json").read_text())["stores"]
    stream = [canon(mem[0]["program"]) for _, mem in sorted(state["ens"].items()) if mem]
    helpers = [canon(h["code"]) for _, h in sorted(state["knowledge"]["helpers"].items())]
    # targets: <= 2 distinct correct programs per family, one per model first
    targets = defaultdict(list)
    for model in ("haiku", "opus"):
        for r in sorted((r for r in rows if r["correct"] and r["ctext"]), key=lambda r: (r["run"], r["step"], r["order"])):
            if r["model"] == model and not any(t["model"] == model for t in targets[r["fam"]]):
                targets[r["fam"]].append(r)
    # EVAL units: one correct program per family (haiku if any, else opus) -- used leave-one-family-out
    eval_unit = {f: ts[0]["ctext"] for f, ts in targets.items()}
    # BASE units: inconsistent proposals of no-knowledge arms, pooled per family (several per family for draws)
    base_pool = defaultdict(list)
    for r in rows:
        if r["arm"] in CLEAN_ARMS and r["ctext"] and r.get("parse_ok") and not r["consistent"]:
            base_pool[r["fam"]].append(r["ctext"])
    # STDLIB units: function definitions of generic modules
    std = []
    import difflib, textwrap, heapq, statistics as st_mod, fractions, calendar, string, bisect, colorsys, \
        shlex, csv, pprint, json as js, ipaddress  # noqa: E401,F401
    for mod in (difflib, textwrap, heapq, st_mod, fractions, calendar, bisect, colorsys, shlex, csv, pprint,
                ipaddress, js.decoder, js.encoder):
        try:
            text = Path(mod.__file__).read_text()
            t = ast.parse(text)
        except Exception:  # noqa: BLE001
            continue
        for n in ast.walk(t):
            if isinstance(n, ast.FunctionDef):
                seg = ast.get_source_segment(text, n)
                if seg and 200 < len(seg) < 4000:
                    std.append(canon(seg))
    return rows, targets, eval_unit, base_pool, stream, helpers, std


def build(units: list[str], nbytes: int, rng: random.Random) -> tuple[str, list[str]] | None:
    """Concatenate randomly ordered units until nbytes; truncate. None if the units cannot fill nbytes (so that
    every library compared at a size really has that size)."""
    u = units[:]
    rng.shuffle(u)
    out, n = [], 0
    for x in u:
        out.append(x)
        n += len(x) + 2
        if n >= nbytes:
            break
    if n < nbytes:
        return None
    return "\n\n".join(out)[:nbytes], out


_SUB: dict[tuple[str, int], frozenset] = {}


def unit_sub(u: str, m: int) -> frozenset:
    key = (u, m)
    if key not in _SUB:
        _SUB[key] = frozenset(subtrees(u, m))
    return _SUB[key]


def lib_sub_of(units: list[str]) -> dict[int, set]:
    return {m: set().union(*[unit_sub(u, m) for u in units]) for m in (5, 10, 20)}


def measure(p: str, lib: str, lib_sub: dict[int, set]) -> dict:
    pb = p.encode()
    b0 = zbits(pb)
    b1 = zbits(pb, lib.encode()[-32768:]) if lib else b0
    out = {"bits": b0, "gain": b0 - b1, "ngain": (b0 - b1) / b0}
    for m in (5, 10, 20):
        ts = unit_sub(p, m)
        ls = lib_sub[m]
        out[f"ast{m}"] = (len(ts & ls) / len(ts)) if ts else None
    return out


def boot(vals_by_fam: dict[int, float], n: int = 4000, seed: int = 1) -> tuple[float, float, float]:
    fams = [f for f, v in vals_by_fam.items() if v is not None]
    if not fams:
        return (float("nan"),) * 3
    x = [vals_by_fam[f] for f in fams]
    rng = random.Random(seed)
    bs = sorted(statistics.fmean(rng.choice(x) for _ in fams) for _ in range(n))
    return statistics.fmean(x), bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


# ----------------------------------------------------------------------------------------------- main analyses
def scaling(rows, targets, eval_unit, base_pool, stream, helpers, std) -> dict:
    U = int(statistics.fmean(len(x) for x in stream))
    rng = random.Random(11)
    res = {"unit_bytes": U, "curves": {}}
    kinds = ["STREAM", "EVAL", "BASE", "STDLIB", "STREAM_R", "EVAL_R", "BASE_R", "STREAM_N", "EVAL_N", "BASE_N"]
    acc = {kd: {k: defaultdict(list) for k in SIZES_K} for kd in kinds}
    for f, ts in sorted(targets.items()):
        ev = [eval_unit[g] for g in eval_unit if g != f]
        for t in ts:
            p = t["ctext"]
            pN = rename(p, "alpha")
            for k in SIZES_K:
                nb = k * U
                for d in range(DRAWS):
                    seed = hash((f, t["model"], k, d)) & 0xFFFFFF
                    r = random.Random(seed)
                    base_units = []
                    for g in base_pool:
                        if g != f and base_pool[g]:
                            base_units += r.sample(base_pool[g], min(2, len(base_pool[g])))
                    libs = {"STREAM": build(stream, nb, random.Random(seed)), "EVAL": build(ev, nb, random.Random(seed)),
                            "BASE": build(base_units, nb, random.Random(seed)), "STDLIB": build(std, nb, random.Random(seed))}
                    for kd in ("STREAM", "EVAL", "BASE"):
                        src_units = {"STREAM": stream, "EVAL": ev, "BASE": base_units}[kd]
                        libs[kd + "_R"] = build([renamed(u, "rand", 1) for u in src_units], nb, random.Random(seed))
                        libs[kd + "_N"] = build([renamed(u, "alpha", 0) for u in src_units], nb, random.Random(seed))
                    for kd, L in libs.items():
                        if L is None or k * U > 32768:
                            continue
                        mm = measure(pN if kd.endswith("_N") else p, L[0], lib_sub_of(L[1]))
                        acc[kd][k][(f, t["model"])].append(mm)
            print("target", f, t["model"], flush=True)
    for kd in kinds:
        res["curves"][kd] = {}
        for k in SIZES_K:
            per_t = {key: {m: statistics.fmean([x[m] for x in v if x[m] is not None] or [float("nan")])
                           for m in ("gain", "ngain", "ast5", "ast10", "ast20", "bits")}
                     for key, v in acc[kd][k].items() if v}
            # family-level: mean over the family's targets
            fam = defaultdict(list)
            for (f, _), v in per_t.items():
                fam[f].append(v)
            fam_mean = {f: {m: statistics.fmean(x[m] for x in vs) for m in vs[0]} for f, vs in fam.items()}
            res["curves"][kd][k] = {m: boot({f: v[m] for f, v in fam_mean.items()}) for m in
                                    ("gain", "ngain", "ast5", "ast10", "ast20")}
            res["curves"][kd][k]["n_fam"] = len(fam_mean)
            res["curves"][kd][k]["_fam"] = {f: {m: round(v[m], 4) for m in v} for f, v in fam_mean.items()}
    return res


def contrasts(res: dict) -> dict:
    """Paired family-level differences (X - BASE) at each size."""
    out = {}
    for kd in ("STREAM", "EVAL", "STDLIB", "STREAM_R", "EVAL_R", "STREAM_N", "EVAL_N"):
        base = "BASE" + kd[len(kd.rstrip("_RN")):] if kd.endswith(("_R", "_N")) else "BASE"
        if kd == "STDLIB":
            base = "BASE"
        out[f"{kd}-{base}"] = {}
        for k in SIZES_K:
            a = res["curves"][kd].get(k, {}).get("_fam", {})
            b = res["curves"][base].get(k, {}).get("_fam", {})
            fams = sorted(set(a) & set(b))
            if not fams:
                continue
            out[f"{kd}-{base}"][k] = {m: boot({f: a[f][m] - b[f][m] for f in fams}) for m in ("ngain", "ast10", "ast20")}
    return out


def outcome_split(rows, eval_unit, base_pool, stream) -> dict:
    """(c) Haiku proposals of no-knowledge arms by outcome: overlap with the FULL stream library, the EVAL library
    (LOFO) and a byte-matched BASE library."""
    U = int(statistics.fmean(len(x) for x in stream))
    nb = min(25 * U, 30000)
    rng = random.Random(5)
    stream_lib = build(stream, nb, rng)[0]
    st_sub = lib_sub_of(stream)
    groups = {"correct": lambda r: r["correct"], "cons_wrong": lambda r: r["consistent"] and not r["correct"],
              "inconsistent": lambda r: not r["consistent"]}
    per = {g: defaultdict(list) for g in groups}
    pool = [r for r in rows if r["arm"] in CLEAN_ARMS and r["model"] == "haiku" and r["ctext"] and r.get("parse_ok")]
    # cap inconsistent per family to keep it cheap
    by_f = defaultdict(list)
    for r in pool:
        by_f[r["fam"]].append(r)
    libs_eval, libs_base, sub_eval, sub_base = {}, {}, {}, {}
    for f in range(24):
        ev = [eval_unit[g] for g in eval_unit if g != f]
        evb = build(ev, nb, random.Random(f)) or ("\n\n".join(ev), ev)
        libs_eval[f] = evb[0]
        rr = random.Random(f)
        bu = []
        for g in base_pool:
            if g != f and base_pool[g]:
                bu += rr.sample(base_pool[g], min(3, len(base_pool[g])))
        bb = build(bu, nb, random.Random(f))
        libs_base[f] = bb[0]
        sub_eval[f] = lib_sub_of(evb[1])
        sub_base[f] = lib_sub_of(bb[1])
    for f, rs in by_f.items():
        r2 = random.Random(f)
        inc = [r for r in rs if not r["consistent"]]
        r2.shuffle(inc)
        keep = [r for r in rs if r["consistent"]] + inc[:30]
        for r in keep:
            g = next(k for k, fn in groups.items() if fn(r))
            p = r["ctext"]
            a = measure(p, stream_lib, st_sub)
            b = measure(p, libs_eval[f], sub_eval[f])
            c = measure(p, libs_base[f], sub_base[f])
            per[g][f].append({"stream_ngain": a["ngain"], "eval_ngain": b["ngain"], "base_ngain": c["ngain"],
                              "stream_ast10": a["ast10"], "eval_ast10": b["ast10"], "base_ast10": c["ast10"],
                              "stream_ast20": a["ast20"], "base_ast20": c["ast20"], "eval_ast20": b["ast20"],
                              "chars": len(p)})
    out = {}
    for g, d in per.items():
        fam = {f: {m: statistics.fmean([x[m] for x in v if x[m] is not None] or [float("nan")]) for m in v[0]}
               for f, v in d.items() if v}
        out[g] = {"n_fam": len(fam), "n_prog": sum(len(v) for v in d.values()),
                  **{m: boot({f: v[m] for f, v in fam.items()}) for m in next(iter(fam.values()))},
                  "_fam": fam}
    # paired within families: correct vs consistent-wrong, correct vs inconsistent
    for a, b in (("correct", "cons_wrong"), ("correct", "inconsistent"), ("cons_wrong", "inconsistent")):
        fa, fb = out[a]["_fam"], out[b]["_fam"]
        fams = sorted(set(fa) & set(fb))
        out[f"{a}-{b}"] = {"n_fam": len(fams), **{m: boot({f: fa[f][m] - fb[f][m] for f in fams}) for m in
                                                     ("stream_ngain", "eval_ngain", "base_ngain", "stream_ast10",
                                                      "base_ast10", "eval_ast10", "stream_ast20", "base_ast20",
                                                      "chars")}}
        # excess over BASE (style-controlled)
        out[f"{a}-{b}"]["stream_minus_base_ngain"] = boot(
            {f: (fa[f]["stream_ngain"] - fa[f]["base_ngain"]) - (fb[f]["stream_ngain"] - fb[f]["base_ngain"]) for f in fams})
        out[f"{a}-{b}"]["stream_minus_base_ast10"] = boot(
            {f: (fa[f]["stream_ast10"] - fa[f]["base_ast10"]) - (fb[f]["stream_ast10"] - fb[f]["base_ast10"]) for f in fams})
    for g in groups:
        out[g]["_fam"] = {str(f): {m: round(x, 4) for m, x in v.items()} for f, v in out[g]["_fam"].items()}
    return out


def main() -> None:
    rows, targets, eval_unit, base_pool, stream, helpers, std = load()
    RES.mkdir(parents=True, exist_ok=True)
    info = {"n_target_fams": len(targets), "n_targets": sum(len(v) for v in targets.values()),
            "targets_by_model": {m: sum(1 for v in targets.values() for t in v if t["model"] == m) for m in ("haiku", "opus")},
            "n_stream_units": len(stream), "n_helpers": len(helpers), "n_std_units": len(std),
            "n_base_fams": len(base_pool), "mean_target_chars": statistics.fmean(len(t["ctext"]) for v in targets.values() for t in v),
            "mean_stream_chars": statistics.fmean(len(x) for x in stream)}
    print(info, flush=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "scaling"):
        sc = scaling(rows, targets, eval_unit, base_pool, stream, helpers, std)
        sc["contrasts"] = contrasts(sc)
        sc["info"] = info
        (RES / "scaling.json").write_text(json.dumps(sc, indent=1, default=str))
    if which in ("all", "outcome"):
        oc = outcome_split(rows, eval_unit, base_pool, stream)
        oc["info"] = info
        (RES / "outcome.json").write_text(json.dumps(oc, indent=1, default=str))


if __name__ == "__main__":
    main()


def calibration(rows) -> dict:
    """Dynamic range of the proxy: gain from ONE unit that is (a) another correct program of the SAME family
    (different text), (b) an inconsistent proposal of the SAME family (no-knowledge arms), (c) a correct program of
    ANOTHER family, (d) a stream program. Unit-for-unit, family-clustered."""
    state = json.loads(Path("/home/user/carc/runs/f200r_ours/final-state.json").read_text())["stores"]
    stream = [canon(mem[0]["program"]) for _, mem in sorted(state["ens"].items()) if mem]
    corr = defaultdict(list)
    for r in rows:
        if r["correct"] and r["ctext"] and r["ctext"] not in corr[r["fam"]]:
            corr[r["fam"]].append(r["ctext"])
    inc = defaultdict(list)
    for r in rows:
        if r["arm"] in CLEAN_ARMS and r["ctext"] and r.get("parse_ok") and not r["consistent"]:
            inc[r["fam"]].append(r["ctext"])
    rng = random.Random(3)
    per = defaultdict(dict)
    for f, cs in corr.items():
        if len(cs) < 2:
            continue
        vals = defaultdict(list)
        for i, p in enumerate(cs[:4]):
            sib = [c for j, c in enumerate(cs) if j != i]
            others = [c for g, v in corr.items() if g != f for c in v[:1]]
            for _ in range(6):
                for name, u in (("same_fam_correct", rng.choice(sib)), ("same_fam_inconsistent", rng.choice(inc[f])),
                                ("other_fam_correct", rng.choice(others)), ("stream", rng.choice(stream))):
                    m = measure(p, u, lib_sub_of([u]))
                    vals[name].append(m)
        for name, v in vals.items():
            per[name][f] = {k: statistics.fmean(x[k] for x in v if x[k] is not None) for k in ("ngain", "ast10", "ast20")}
    out = {name: {"n_fam": len(d), **{k: boot({f: v[k] for f, v in d.items()}) for k in ("ngain", "ast10", "ast20")}}
           for name, d in per.items()}
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "calib":
    rows, *_ = load()
    (RES / "calibration.json").write_text(json.dumps(calibration(rows), indent=1))
