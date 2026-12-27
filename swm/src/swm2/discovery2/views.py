"""Tables from the saved records, nothing else. Every function takes no input but the records and says how many of the planned ones it found. Clusters = kinds of worlds (or tasks), averaged over trainings first."""
from __future__ import annotations

import re

import numpy as np

from . import rec as R
from .rec import boot


def have(pattern):
    """{job: result} of valid records whose name matches."""
    import os
    out = {}
    for f in sorted(os.listdir(R.RUNS)):
        j = f[:-5]
        if f.endswith(".json") and re.fullmatch(pattern, j) and R.done(j):
            out[j] = R.result(j)
    return out


def lg(x):
    return np.log(np.asarray(x, float) + 0.01)


def pooled(X, by):
    """X: list over trainings of [worlds, ...] on the same worlds -> mean over trainings, cluster interval, one number per training."""
    A = np.mean(X, 0)
    by = np.asarray(by)
    return {"mean": boot(A, by), "by training": [round(float(np.mean([x[by == g].mean() for g in np.unique(by)])), 4) for x in X], "by kind": {str(g): round(float(A[by == g].mean()), 3) for g in np.unique(by)}, "n": len(A)}


def e4():
    """Neural learners on the generic worlds: log error at every number of runs, and paired differences against Basis."""
    D = have(r"E4\.test\..*")
    arms = {}
    for j, r in D.items():
        a = re.sub(r"\.s\d$", "", j[8:])
        arms.setdefault(a, {})[j[-1] if re.search(r"\.s\d$", j) else "0"] = r
    out = {}
    for s in ("fresh", "dev"):
        ref = {k: np.array(v[s]["x"]) for k, v in arms.get("basis", {}).items() if s in v}
        for a, T in arms.items():
            T = {k: v[s] for k, v in T.items() if s in v}
            if not T:
                continue
            f, ks = next(iter(T.values()))["fam"], next(iter(T.values()))["ks"]
            C = {k: np.array(v["x"]) for k, v in T.items()}
            q = {"error": {str(k): boot(np.mean([c[:, i] for c in C.values()], 0), f)[0] for i, k in enumerate(ks)}, "trainings": len(T)}
            both = [k for k in C if k in ref]
            if a != "basis" and both:
                q["better than basis"] = pooled([(ref[k] - C[k])[:, :].mean(1) for k in both], f)
            out[f"{s}.{a}"] = q
    return out


def nets(exp, split="dev", base=None):
    """All ``<exp>.test.<arm>.s<seed>`` tables: error per number of runs and mean gain over ``base`` with the same seed."""
    D, arms = have(re.escape(exp) + r"\.test\..*"), {}
    for j, r in D.items():
        m = re.fullmatch(re.escape(exp) + r"\.test\.(.*?)(?:\.s(\d))?", j)
        if split in r:
            arms.setdefault(m.group(1), {})[m.group(2) or "0"] = r[split]
    out = {}
    for a, T in arms.items():
        f, ks = next(iter(T.values()))["fam"], next(iter(T.values()))["ks"]
        X = {k: np.array(v["x"]) for k, v in T.items()}
        q = {"error": {str(k): boot(np.mean([x[:, i] for x in X.values()], 0), f) for i, k in enumerate(ks)}, "all": pooled([x.mean(1) for x in X.values()], f), "trainings": len(T)}
        if base and a != base and base in arms:
            both = [k for k in X if k in arms[base]]
            if both:
                q[f"gain over {base}"] = pooled([(np.array(arms[base][k]["x"]) - X[k]).mean(1) for k in both], f)
        out[a] = q
    return out


# ---- E1 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def e1(ks=(0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32)):
    """Corrected against old learner on the same histories of 0-32 runs; all kinds of worlds separately."""
    D = have(r"E1\.long\..*")
    C = {j[8:]: r["sets"] for j, r in D.items()}
    out = {"curves": {}, "gain over old": {}}
    for a, S in C.items():
        out["curves"][a] = {}
        for s, v in S.items():
            x, f = lg(v["curve"]), np.array(v["family"])
            out["curves"][a][s] = {str(k): round(float(np.mean([x[f == g, k].mean() for g in np.unique(f)])), 3) for k in ks if k < x.shape[1]}
    for a in ("credit", "runs", "full"):
        for s in ("known", "combos", "laws", "simulators", "crucible"):
            q = [i for i in "012" if f"{a}.s{i}" in C and f"old.s{i}" in C]
            if q:
                f = C[f"old.s{q[0]}"][s]["family"]
                d = [lg(C[f"old.s{i}"][s]["curve"]) - lg(C[f"{a}.s{i}"][s]["curve"]) for i in q]
                out["gain over old"][f"{a}.{s}"] = {"1": pooled([x[:, 1] for x in d], f)["mean"], "2-4": pooled([x[:, 2:5].mean(1) for x in d], f)["mean"], "6-10": pooled([x[:, 6:11].mean(1) for x in d], f)["mean"], "16-32": pooled([x[:, 16:].mean(1) for x in d], f)["mean"], "trainings": len(q)}
    return out


def revision():
    D = have(r"E1\.revision\.study\..*")
    rows = [r for d in D.values() for r in d["rows"]]
    if not rows:
        return {}
    out, M = {}, list(rows[0]["e"])
    for k in ("stable", "global", "local", "apparent", "return", "sensor"):
        R_ = [r for r in rows if r["kind"] == k]
        by = [r["family"] for r in R_]
        E = {m: np.array([r["e"][m] for r in R_]) for m in M}
        out[k] = {m: {"after": {n: round(float(E[m][:, n - 1].mean()), 3) for n in (1, 2, 4, 6, 8, 10)}, "gain over all": boot((E["all"] - E[m])[:, 5:].mean(1), by),
                      "good kept": None if m == "robust" else round(float(np.mean([r["good evidence kept"][m] for r in R_])), 3),
                      "wrong kept": None if m == "robust" or R_[0]["wrong evidence kept"][m] is None else round(float(np.mean([r["wrong evidence kept"][m] for r in R_ if r["wrong evidence kept"][m] is not None])), 3)} for m in M} | {"n": len(R_)}
    return out


def growth():
    rows = [r for d in have(r"E1\.growth\..*").values() for r in d["rows"]]
    keep = [d["preserved"] for d in have(r"E1\.growth\..*").values() if d["preserved"]]
    out = {"largest change by attaching": max([max(v["belief"], v["36 step prediction"], v["weights of old runs"]) for p in keep for v in p.values()], default=None)}
    for u in ("solve", "law", "revised"):
        R_ = [r for r in rows if r["updater"] == u]
        if R_:
            by = [r["family"] for r in R_]
            f = lambda g: np.array([np.mean(r["x"][g]) for r in R_])
            out[u] = {"fixed": boot(f("none"), by)} | {g: {"gain": boot(f("none") - f(g), by), "invented": round(float(np.mean([r["made"].get(g) is not None for r in R_])), 3)} for g in ("own", "unrelated", "shuffled", "noise")}
            out[u]["own by kind"] = {k: round(float(np.mean((f("none") - f("own"))[np.array(by) == k])), 3) for k in sorted(set(by))}
            out[u]["n"] = len(R_)
    return out


# ---- E2 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def rows_of(pattern):
    return [r for d in have(pattern).values() for r in d["rows"]]


def choosing(R_, puzzle, base="focus"):
    """End result of every way of choosing; learned ones pooled over their trainings."""
    if not R_:
        return {}
    names = [k for k in R_[0] if isinstance(R_[0][k], dict)]
    R_ = [r for r in R_ if all(n in r for n in names)]
    by = [r["task"] if puzzle else r["cluster"] for r in R_]
    arms = {}
    for n in names:
        arms.setdefault(re.sub(r"\.s\d$", "", n), []).append(n)
    b = np.array([r[base]["end"] for r in R_])
    out = {}
    for a, N in arms.items():
        X = [np.array([r[n]["end"] for r in R_]) for n in N]
        out[a] = {"end": pooled(X, by)["mean"], f"minus {base}": pooled([x - b for x in X], by)["mean"], "by training": [round(float(x.mean()), 3) for x in X], "experiments": round(float(np.mean([len(r[n]["cost"]) for n in N for r in R_])), 2), "spent": round(float(np.mean([sum(r[n]["cost"]) for n in N for r in R_])), 2)}
        if puzzle and R_[0][N[0]].get("acts"):
            out[a]["first is scan or warm"] = round(float(np.mean([r[n]["acts"][0] in ("scan", "warm") for n in N for r in R_ if r[n]["acts"]])), 3)
    return dict(out, n=len(R_))


def e2():
    out = {k: choosing(rows_of(rf"E2\.eval\.{k}\.\d+"), True) for k in ("puzzle2", "puzzle3", "puzzle2g5", "puzzle3g5")}
    return out | {k: choosing(rows_of(rf"E2\.eval\.{k}\.\d+"), False) for k in ("physical", "physical_far", "physical_planN", "own", "wide")}


# ---- E3 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def surprise(pattern=r"E3\.surprise\..*"):
    R_ = list(have(pattern).values())
    if not R_:
        return {}
    ks, by = R_[0]["ks"], [r["family"] for r in R_]
    f = lambda a: np.array([np.mean(r["x"][a]) for r in R_])
    out = {"pairs": len(R_), "invented something": round(float(np.mean([bool(r["ideas"]) for r in R_])), 3), "candidates": float(np.mean([r["looked"] for r in R_]))}
    for a in ("idea", "random", "wrong", "oracle"):
        out[f"{a}: gain in the next world of the kind"] = boot(f("without.same") - f(f"{a}.same"), by)
    out["idea: gain in a world of another kind"] = boot(f("without.other") - f("idea.other"), by)
    out["error by runs"] = {a: {k: round(float(np.mean([r["x"][a][i] for r in R_])), 3) for i, k in enumerate(ks)} for a in ("without.same", "idea.same", "oracle.same", "random.same", "wrong.same")}
    out["by kind"] = {k: {"pairs": by.count(k), "found": sum(bool(r["ideas"]) for r in R_ if r["family"] == k), "gain": round(float((f("without.same") - f("idea.same"))[np.array(by) == k].mean()), 3), "oracle gain": round(float((f("without.same") - f("oracle.same"))[np.array(by) == k].mean()), 3),
                          "ideas": [i for r in R_ if r["family"] == k for i in r["ideas"]][:8]} for k in sorted(set(by))}
    return out


def exams(pattern, base=None, split="dev"):
    D = {j.split(".exam.")[1]: r["sets"][split] for j, r in have(pattern).items() if split in r["sets"]}
    arms, out = {}, {}
    for j, r in D.items():
        m = re.fullmatch(r"(.*?)\.s(\d)(\..*)?", j)
        arms.setdefault(m.group(1) + (m.group(3) or "") if m else j, {})[m.group(2) if m else "0"] = r
    for a, T in arms.items():
        f = next(iter(T.values()))["fam"]
        out[a] = pooled([np.array(r["x"]).mean(1) for r in T.values()], f)
        out[a]["by runs"] = np.mean([r["mean"] for r in T.values()], 0).round(3).tolist()
        if base in D:
            out[a][f"gain over {base}"] = pooled([(np.array(D[base]["x"]) - np.array(r["x"])).mean(1) for r in T.values()], f)
    return out


def e3():
    g = R.result("E3.gating")["rows"] if R.done("E3.gating") else []
    return {"surprise": surprise(), "after a life": surprise(r"E3\.surprise_after_life\..*"), "exam": exams(r"E3\.exam\..*", "quiet"), "gating": {f: [round(float(np.median([q["z"] for q in g if q["family"] == f])), 2), round(float(np.median([abs(q["size"]) for q in g if q["family"] == f])), 4)] for f in sorted({q["family"] for q in g})}}


def e5():
    return {"nets": nets("E5"), "lives": exams(r"E5\.exam\..*")}


# ---- E6, E7 --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def e6():
    out = {"predictors": nets("E6", "ml_dev", "none360"), "small data": nets("E6", "ml_dev", "none20"), "keeps physics": nets("E6", "dev", "all360")}
    for t in ("fresh", "physics", "fresh20", "physics20", "zero"):
        out[f"policy with {t} predictor"] = choosing(rows_of(rf"E6\.square\.{t}\.\d+"), False)
    r = rows_of(r"E6\.library\.\d+")
    if r:
        by = [q["family"] for q in r]
        out["library"] = {k: boot([np.mean(q["none"]) - np.mean(q[k]) for q in r], by) for k in r[0] if k not in ("world", "family", "none")}
    return out


def e7(which="dev"):
    """Cost in full runs until the goal. Every method may use either kind of training; ratio of geometric means against tuned AdamW."""
    B = rows_of(rf"E7\.base\.{which}")
    if not B:
        return {}
    L_ = {}
    for j, d in have(r"E7\.learner\..*").items():
        a = re.fullmatch(r"E7\.learner\.(.*)\.\d+", j).group(1)
        for r in d["rows"]:
            for k, v in r.items():
                if isinstance(v, list):
                    L_.setdefault(f"{a} {k}", {})[r["problem"], r["start"]] = v[0]
    key = [(r["problem"], r["start"]) for r in B]
    X = {k: np.array([r[k][0] for r in B]) for k, v in B[0].items() if isinstance(v, list)}
    X |= {k: np.array([v.get(q, np.nan) for q in key]) for k, v in L_.items()}
    ref, by = np.log(np.maximum(X["tuned adamw"], 1 / 36)), [r["problem"] for r in B]
    out = {}
    for k, x in X.items():
        g = np.isfinite(x)
        if g.sum():
            y = np.log(np.maximum(x[g], 1 / 36))
            c = boot(y - ref[g], np.array(by)[g])
            out[k] = {"runs": round(float(np.exp(y.mean())), 3), "times tuned adamw": [round(float(np.exp(v)), 3) for v in c], "failed": round(float((x[g] >= 12).mean()), 3), "n": int(g.sum())}
    return out


# ---- E8, E9 --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def trials(exp):
    """{(arm, target): {replicate: gain}} on worlds no search saw."""
    out = {}
    for j, d in have(re.escape(exp) + r"\.trial\..*").items():
        a, t, _ = re.fullmatch(re.escape(exp) + r"\.trial\.(.*)\.([a-z_]+)\.(\d+)", j).groups()
        for r in d["rows"]:
            out.setdefault((a, t), {})[r["rep"]] = r
    return out


def e8():
    T, out = trials("E8"), {}
    for (a, t), v in sorted(T.items(), key=lambda q: (q[0][1], q[0][0])):
        g = [r["gain"] for r in v.values()]
        q = {"gain": boot(g), "each": [round(x, 3) for x in g], "changed": round(float(np.mean([bool(r["kept"]) for r in v.values()])), 2), "tried": round(float(np.mean([r["tried"] for r in v.values()])), 1)}
        u = T.get(("uniform", t), {})
        c = [k for k in v if k in u]
        if a != "uniform" and c:
            q["minus uniform"] = boot([v[k]["gain"] - u[k]["gain"] for k in c])
        q["best"] = max(({"gain": round(r["gain"], 3), "kept": [(k["slot"], k["program"]) for k in r["kept"]]} for r in v.values()), key=lambda z: z["gain"])
        out[f"{t}.{a}"] = q
    return out


def e9():
    """Paired by target and replicate; clusters = lineages (three), the independent unit of improvers."""
    T, out = trials("E9"), {}
    targets = sorted({t for _, t in T})
    base = {t: {k: r["gain"] for k, r in T.get(("I0", t), {}).items()} for t in targets}
    out["I0"] = {t: boot(list(v.values())) for t, v in base.items() if v}
    arms = sorted({re.sub(r"\.s\d", "", a) for a, _ in T if a != "I0"})
    for a in arms:
        rows = []
        for (b, t), v in T.items():
            if re.sub(r"\.s\d", "", b) == a:
                rows += [(re.search(r"\.s(\d)", b).group(1), t, r["gain"] - base[t][k]) for k, r in v.items() if k in base.get(t, {})]
        if rows:
            out[a] = {"minus I0": boot([x[2] for x in rows], [x[0] for x in rows]), "by target": {t: round(float(np.mean([x[2] for x in rows if x[1] == t])), 3) for t in sorted({x[1] for x in rows})}, "by lineage": {s: round(float(np.mean([x[2] for x in rows if x[0] == s])), 3) for s in sorted({x[0] for x in rows})}, "n": len(rows)}
    return out


def repaired(part="learn"):
    """Improvers on damaged and on healthy learners: gain over the untrained one, paired by problem; clusters = lineage and learner."""
    out = {}
    for kind in ("damaged", "healthy"):
        D = {k: r for k, r in have(rf"E9\.exam\.{part}\.{'healthy' + chr(92) + '.' if kind == 'healthy' else ''}[a-z_]+\.s\d").items() if (".healthy." in k) == (kind == "healthy")}
        rows = [(k.rsplit(".s", 1)[1], x["base"], a, v["gain"] - x["arms"]["I0"]["gain"], x["arms"]["I0"]["gain"], x["lost"]) for k, r in D.items() for x in r["rows"] for a, v in x["arms"].items()]
        for a in dict.fromkeys(x[2] for x in rows):
            z = [x for x in rows if x[2] == a]
            q = {"minus I0": boot([x[3] for x in z], [x[0] + x[1] for x in z]), "by learner": {b: round(float(np.mean([x[3] for x in z if x[1] == b])), 3) for b in dict.fromkeys(x[1] for x in z)}, "problems": len(z)}
            out[f"{kind}: {a}"] = q if a != "I0" else {"gain": boot([x[4] for x in z], [x[0] + x[1] for x in z]), "damage": round(float(np.mean([x[5] for x in z])), 3), "problems": len(z)}
    return out


# ---- E10 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def e10():
    from . import sustain as Y
    D, arms = have(r"E10\.exam\..*"), {}
    for j, r in D.items():
        n = re.sub(r"\.\d+$", "", j[9:])
        m = re.fullmatch(r"(.*?)\.s(\d)(?:\.w(\d+))?", n)
        a, s, w = (m.group(1), m.group(2), int(m.group(3)) if m.group(3) else None) if m else (n, "0", 0)
        arms.setdefault((a, w), {})[s] = r
    out = {}
    for (a, w), T in sorted(arms.items(), key=lambda q: (q[0][0], q[0][1] or 0)):
        r0 = next(iter(T.values()))
        by = [r["family"] for r in r0["rows"]]
        E = [np.array([r["e"] for r in T[s]["rows"]]) for s in T]
        q = {"worlds": w, "lives": len(T), "area": pooled([e[:, 1:].mean(1) for e in E], by), "start": round(float(E[0][:, 0].mean()), 4), "storage": r0["storage"]}
        for g in Y.GOALS:
            c = [np.array([Y.cost(x, r0["ks"], g) for x in e]) for e in E]
            q[f"experiments to {g}"] = pooled(c, by)["mean"]
            q[f"reached {g}"] = round(float(np.mean([(x < Y.CAP).mean() for x in c])), 3)
        out[f"{a}.w{w}" if w is not None else a] = q
    for a in ("library", "net", "counts", "episodes", "both"):
        W = sorted(w for b, w in arms if b == a and w is not None)
        base = arms.get(("base", 0), {}).get("0")
        if len(W) >= 3 and base:
            S = set.intersection(*[set(arms[a, w]) for w in W])
            for g in Y.GOALS[1:2]:
                C = [[np.mean([Y.cost(r["e"], base["ks"], g) for r in base["rows"]])] + [np.mean([Y.cost(r["e"], base["ks"], g) for r in arms[a, w][s]["rows"]]) for w in W] for s in sorted(S)]
                if C and len(W) >= 3:
                    out[f"shape of {a}"] = {"worlds": [0] + W, "cost by life": np.round(C, 2).tolist(), **Y.fits([0] + W, C)}
    p = {k: choosing(rows_of(rf"E10\.policy\.eval\.{k}"), True) for k in ("puzzle2", "puzzle3g5")}
    return out | {"investigation": p}


# ---- diagnosis, bridge to ordinary sequence learning, adequacy ----------------------------------------------------------------------------------------------------------------------------
def limits(prefix="E4"):
    """What binds a learner: evidence, sensors or representation. Both halves of the worlds joined."""
    D, arms = have(re.escape(prefix) + r"\.limits\..*\.\d+"), {}
    for d in D.values():
        for t, r in d["arms"].items():
            arms.setdefault(re.sub(r"\.s\d$", "", t[3:]), []).append((d, r))
    out, X = {}, {}
    for a, Q in arms.items():
        f = sum((d["fam"] for d, _ in Q if True), [])
        x = np.concatenate([np.array(r["x"]) for _, r in Q])
        ks = Q[0][0]["ks"]
        X[a] = (x, f, ks)
        out[a] = {"error": {str(k): boot(x[:, i], f) for i, k in enumerate(ks)}, f"{ks[-2]} to {ks[-1]} runs": boot(x[:, -2] - x[:, -1], f), "by kind": {g: np.round(x[np.array(f) == g].mean(0), 2).tolist() for g in sorted(set(f))}, "worlds": len(f)}
        s = [boot([r["perfect sensors at 12"][0]], [0])[0] for d, r in Q if d["sensors measured"]]
        if s:
            out[a]["perfect sensors at 12 runs"] = round(float(np.mean(s)), 3)
    for a, (x, f, ks) in X.items():
        if "basis" in X and a != "basis" and X["basis"][0].shape == x.shape:
            out[a]["gain over basis"] = {str(k): boot(X["basis"][0][:, i] - x[:, i], f) for i, k in enumerate(ks)}
    return out


def sequence():
    """Small Transformer and GRU trained from scratch in each world against the learner that sees the same demonstrations once."""
    R_ = rows_of(r"E4\.sequence\..*")
    if not R_:
        return {}
    f, out = [r["family"] for r in R_], {}
    for k in R_[0]["by demonstrations"]:
        q = R_[0]["by demonstrations"][k]
        out[k] = {m: {p: boot([r["by demonstrations"][k][m][p] for r in R_], f) for p in ("all", "length seen", "longer")} | {"multiplications": float(np.exp(np.mean([np.log(r["by demonstrations"][k][m]["multiplications"]) for r in R_]))), "seconds": round(float(np.mean([r["by demonstrations"][k][m]["seconds"] for r in R_])), 2)} for m in q}
    return out


def doubt(pre="E4"):
    """Coverage of the learner's own intervals, also where the evidence cannot decide."""
    from . import doubt as D
    out = {}
    for k in ("basis", "kernel"):
        R_ = list(have(rf"{re.escape(pre)}\.doubt\.{k}\.s\d").values())
        if R_:
            out[k] = dict(D.table([r for x in R_ for r in x["rows"]], R_[0]["ks"]), trainings=len(R_), worlds=len(R_[0]["rows"]), blind=sum("blind" in r for r in R_[0]["rows"]))
    return out


def terrain():
    """The surroundings of the first improver: is there anything to find, and how many measurements does it take?"""
    from . import terrain as T
    out = {}
    for k, n in (("0", "written by hand"), ("1", "one random edit"), ("3", "three random edits")):
        r = [x for d in have(rf"E9\.terrain\.{k}\.\d+").values() for x in d["rows"]]
        if len(r) > 2:
            out[n] = T.judge(r)
            m = sorted(((float(np.mean(x["gain"])), float(np.std(x["gain"], ddof=1) / np.sqrt(len(x["gain"]))), x["edit"]) for x in r), key=lambda q: -q[0])
            out[n]["best and worst"] = [[round(a, 3), round(b, 3), c] for a, b, c in (m if k == "0" else m[:4] + m[-2:])]
    return out


def adequacy():
    """Was training long, big and fast enough? Validation error at every checkpoint of every training of a neural learner."""
    out = {}
    for j, r in have(r"(E4|E5|E10)\.train\..*").items():
        if isinstance(r, dict) and r.get("valid"):
            v = [(int(a), round(float(b.get("dev", next(iter(b.values())))), 4)) for a, b in r["valid"]]
            out[j.replace(".train", "")] = {"validation": v, "still improving": bool(len(v) > 1 and v[-2][1] - v[-1][1] > 0.02), "numbers": r.get("numbers")}
    return out


ALL = {"E1": e1, "E1 revision": revision, "E1 growth": growth, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7, "E8": e8, "E9": e9, "E9 learning": repaired, "E9 lines": lambda: repaired("lines"), "E9 raw lines": lambda: repaired("raw"), "E10": e10, "limits": limits, "sequence": sequence, "doubt": doubt, "terrain": terrain, "adequacy": adequacy}


def write(name="development", which=None):
    import os
    t = {k: f() for k, f in ALL.items() if not which or k in which}
    os.makedirs(os.path.join(R.ROOT, "tables"), exist_ok=True)
    R.write_json(os.path.join(R.ROOT, "tables", name + ".json"), t)
    return t
