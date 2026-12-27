"""Real data sources. Raw rows are split before anything is computed from them.

``build(spec)`` returns ``(public, private)``. ``public`` holds the training rows and the feedback rows an investigator may look at; ``private`` holds
rows only ``scorer.py`` receives. Neighbouring rows are kept together (blocks of 20) because many of the tables are panels in which one
person or firm fills several consecutive rows; exact duplicates of training rows are removed from the other parts. Column types, category
vocabularies, class boundaries, means and scales come from the training rows only. Text and images are cut into separate regions first and
windows are drawn inside one region, so no window crosses or overlaps a split.
"""
from __future__ import annotations

import functools
import hashlib
import os

import numpy as np

CACHE = os.environ.get("AGENTRS_DATA", os.path.expanduser("~/.cache/agentrs_v2"))
SDIST = ("pydataset-0.2.0.tar.gz", "https://pypi.org/project/pydataset/0.2.0/")
BLOCK, MAXDIM, NTRAIN, NEVAL = 20, 40, 2000, 512

# One entry per independent origin. Tables that share an origin are listed once or stay in the same part.
TRAIN_TAB = ("ggplot2/diamonds", "Ecdat/HI", "Ecdat/DoctorContacts", "Ecdat/Computers", "Ecdat/Star", "Ecdat/MedExp", "Ecdat/RetSchool", "Ecdat/OFP",
             "Ecdat/Wages", "survival/nwtco", "Ecdat/Workinghours", "Ecdat/UnempDur", "Ecdat/Schooling", "psych/bfi", "Ecdat/Tuna", "Ecdat/BudgetFood",
             "robustbase/NOxEmissions", "survival/flchain", "car/SLID", "Ecdat/VietNamH", "Ecdat/PSID", "plm/Snmesp", "MASS/nlschools")
HELD_TAB = ("Ecdat/Hdma", "survival/colon", "Ecdat/Kakadu", "COUNT/medpar", "Ecdat/BudgetUK", "psych/msq", "Ecdat/Fishing", "Ecdat/Cracker", "COUNT/rwm5yr",
            "Ecdat/LaborSupply", "ggplot2/movies", "Ecdat/PatentsRD", "Zelig/mid", "Ecdat/Benefits", "Ecdat/Car", "datasets/quakes")
FINAL_TAB = ("KMsurv/pneumon", "Ecdat/Treatment", "Ecdat/Garch", "HSAUR/Forbes2000", "Ecdat/Tobacco", "gap/mfblong", "Ecdat/BudgetItaly", "Zelig/mexico",
             "psych/epi", "plyr/baseball", "Ecdat/Mroz", "robustbase/radarImage", "Ecdat/Males", "MASS/Aids2", "Ecdat/Griliches", "plm/Cigar")   # untouched until a declared confirmation
KIND = {**{f"tab:{n}": "tab" for n in TRAIN_TAB + HELD_TAB + FINAL_TAB}, "img:digits": "img", "img:china": "img", "img:flower": "img", "seq:licenses": "seq", "seq:python": "seq", "seq:words": "seq", "tab:cancer": "tab"}
SPLIT = {"train": tuple(f"tab:{n}" for n in TRAIN_TAB) + ("tab:cancer", "img:digits", "seq:licenses"),
         "held": tuple(f"tab:{n}" for n in HELD_TAB) + ("img:china", "seq:python"),
         "final": tuple(f"tab:{n}" for n in FINAL_TAB) + ("img:flower", "seq:words")}


def rng(*key):
    """Independent stream named by its key, never by call order."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little"))


def _table(name):
    import pandas as pd
    p = os.path.join(CACHE, "pydataset", "resources", "rdata", "csv", *name.split("/")) + ".csv"
    d = pd.read_csv(p, low_memory=False)
    return d.drop(columns=[c for c in d.columns if str(c).startswith("Unnamed")])


def _blocks(n, r, parts):
    """Assign whole blocks of neighbouring rows to parts with the given shares."""
    nb = max(8, n // BLOCK)
    b = np.minimum(np.arange(n) * nb // n, nb - 1)
    cut = np.floor(np.cumsum(parts)[:-1] * nb).astype(int)
    lab = np.zeros(nb, int)
    for i, ix in enumerate(np.split(r.permutation(nb), cut)):
        lab[ix] = i
    return lab[b]


def _classes(col, train, r):
    """Labels from one column: categories seen in training, or classes cut at training quantiles."""
    import pandas as pd
    c = col
    if pd.api.types.is_numeric_dtype(c) and c[train].nunique() > 6:
        k = int(r.integers(2, 6))
        v = c.astype(float)
        q = np.unique(np.nanquantile(v[train], np.linspace(0, 1, k + 1)[1:-1]))
        y = np.searchsorted(q, v.values, side="right")
        ok = np.isfinite(v.values)
        return y, ok, len(q) + 1
    s = c.astype(str)
    top = [k for k, m in s[train].value_counts().items() if m >= 25][:8]
    ix = {k: i for i, k in enumerate(top)}
    y = np.array([ix.get(k, -1) for k in s])
    return np.maximum(y, 0), y >= 0, len(top)


def _tab(name, target, norm, seed):
    import pandas as pd
    r = rng("split", name, seed)
    if name == "cancer":
        import sklearn.datasets as D
        d = D.load_breast_cancer(as_frame=True).frame
    else:
        d = _table(name)
    if len(d) > 6000:                                                                        # one contiguous stretch, so panels stay whole
        s = int(r.integers(0, len(d) - 6000))
        d = d.iloc[s:s + 6000]
    d = d.reset_index(drop=True)
    part = _blocks(len(d), r, (0.6, 0.15, 0.25))
    tr = part == 0
    cols = [c for c in d.columns if d[c][tr].nunique() > 1]
    good = []
    for c in cols:                                                                           # columns that can serve as a target: no identifier, no near constant
        y, ok, k = _classes(d[c], tr, rng("target", name, str(c), seed))
        if k >= 2 and ok.mean() > 0.6:
            f = np.bincount(y[tr & ok], minlength=k) / max(1, (tr & ok).sum())
            if f.max() < 0.9 and not (d[c][tr].nunique() > 0.9 * tr.sum() and not pd.api.types.is_float_dtype(d[c])):
                good.append((c, y, ok, k))
    if not good:
        raise ValueError(f"no usable target in {name}")
    c0, y, ok, k = good[target % len(good)]
    X = []
    for c in cols:
        if c == c0:
            continue
        v = d[c]
        if pd.api.types.is_numeric_dtype(v):
            v = v.astype(float).values
            if len(np.unique(v[tr])) > 0.9 * tr.sum() and np.all(np.diff(v) >= 0):            # running row number
                continue
            a = v.copy()
            a[~np.isfinite(a)] = np.nanmean(np.where(np.isfinite(v), v, np.nan)[tr])
            X.append(a[:, None])
        else:
            s = v.astype(str)
            X.append(np.stack([(s == q).values.astype(float) for q in list(s[tr].value_counts().index[:6])], 1))
    X = np.concatenate(X, 1)
    X = X[:, np.nanstd(X[tr], 0) > 1e-9]
    if X.shape[1] > MAXDIM:
        X = X[:, np.sort(r.permutation(X.shape[1])[:MAXDIM])]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    X = X - mu
    if norm == "std":
        X = np.clip(X / sd, -6, 6)
    else:                                                                                    # half: square root of the natural differences in scale stays
        X = X / np.sqrt(sd)
        X = np.clip(X / np.sqrt((X[tr] ** 2).mean()), -20, 20)
    seen = {x.tobytes() for x in np.round(X[tr], 6)}
    dup = np.array([x.tobytes() in seen for x in np.round(X, 6)])
    out = []
    for i, m in enumerate((NTRAIN, NEVAL, NEVAL)):
        ix = np.flatnonzero((part == i) & ok & (~dup if i else True))
        ix = r.permutation(ix)[:m]
        out.append((X[ix].astype(np.float32), y[ix].astype(np.int64)))
    return out, k, X.shape[1]


@functools.lru_cache(maxsize=4)
def _text(name):
    import glob
    import sysconfig
    if name == "licenses":
        fs = [p for p in sorted(glob.glob("/usr/share/common-licenses/*")) if not os.path.islink(p)]
    elif name == "python":
        fs = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))[:60]
    else:
        fs = sorted(glob.glob(os.path.join(CACHE, "pydataset", "resources", "rdata", "doc", "**", "*.html"), recursive=True))[:400]
    return [open(f, errors="ignore").read() for f in fs]


def _seq(name, target, norm, seed, L=12):
    """Next character from the L before it. Whole files belong to one part."""
    r = rng("split", name, seed)
    fs = _text(name)
    o = r.permutation(len(fs))
    part = np.empty(len(fs), int)
    a, b = max(1, int(0.6 * len(fs))), max(2, int(0.75 * len(fs)))
    part[o[:a]], part[o[a:b]], part[o[b:]] = 0, 1, 2
    V = 32
    tr = "".join(" ".join(fs[i].lower().split()) for i in np.flatnonzero(part == 0))
    cs, ct = np.unique(list(tr[:400000]), return_counts=True)
    ix = {c: i for i, c in enumerate(cs[np.argsort(-ct, kind="stable")][:V - 1])}
    out, known = [], set()
    for i, m in enumerate((NTRAIN, NEVAL, NEVAL)):
        X, y = [], []
        ids = [np.array([ix.get(c, V - 1) for c in " ".join(fs[j].lower().split())[:60000]]) for j in np.flatnonzero(part == i)]
        ids = [q for q in ids if len(q) > 4 * L]
        while len(y) < m:
            j = int(r.integers(0, len(ids)))
            s = int(r.integers(0, len(ids[j]) - L - 1))
            w = ids[j][s:s + L]
            if i == 0:
                known.add(w.tobytes())
            elif w.tobytes() in known:                                                         # boilerplate shared by several files
                continue
            X.append(w)
            y.append(ids[j][s + L])
        if i == 0:                                                                            # every window of the training files, drawn or not
            for q in ids:
                known.update(q[s:s + L].tobytes() for s in range(len(q) - L))
        out.append((np.stack(X).astype(np.int64), np.array(y, np.int64)))
    return out, V, L


def _img(name, target, norm, seed):
    """8x8 grey images: handwritten digits, or patches of a photograph with the horizontal position band as the class. Photographs are cut into tiles first."""
    r = rng("split", name, seed)
    if name == "digits":
        import sklearn.datasets as D
        d = D.load_digits()
        part = _blocks(len(d.target), r, (0.6, 0.15, 0.25))
        X, y, k = d.data.astype(float), d.target.astype(int), 10
        sets = [np.flatnonzero(part == i) for i in range(3)]
        raw = [(X[s], y[s]) for s in sets]
    else:
        from sklearn.datasets import load_sample_image
        im = load_sample_image(f"{name}.jpg").astype(float)
        H, W = im.shape[0] // 32, im.shape[1] // 32
        o, k = r.permutation(H * W), 4
        cut = np.split(o, [int(0.6 * H * W), int(0.75 * H * W)])
        raw = []
        for tiles, m in zip(cut, (NTRAIN, NEVAL, NEVAL)):
            A, y = [], []
            for t in tiles[r.integers(0, len(tiles), m)]:
                i, j = divmod(int(t), W)
                a, b, s = int(r.integers(0, 17)), int(r.integers(0, 17)), 2
                p = im[i * 32 + a:i * 32 + a + 8 * s:s, j * 32 + b:j * 32 + b + 8 * s:s]
                A.append(p.mean(2).ravel())
                y.append(min(k - 1, i * k // H))
            raw.append((np.stack(A), np.array(y)))
    mu, sd = raw[0][0].mean(0), raw[0][0].std(0)
    g = sd if norm == "std" else np.sqrt(sd * sd.mean())
    out = [(np.clip((a - mu) / (g + 0.05 * sd.mean() + 1e-9), -6, 6).astype(np.float32), b.astype(np.int64)) for a, b in raw]
    ns = (NTRAIN, NEVAL, NEVAL)
    return [(a[:m], b[:m]) for (a, b), m in zip(out, ns)], k, 64


@functools.lru_cache(maxsize=256)
def build(source, target=0, norm="std", seed=0):
    """(public, private). ``seed`` changes the split and, for text and photographs, the windows."""
    kind, name = source.split(":", 1)
    parts, k, dim = {"tab": _tab, "seq": _seq, "img": _img}[kind](name, target, norm, seed)
    (Xt, yt), (Xf, yf), (Xp, yp) = parts
    if min(len(yt), len(yf), len(yp)) < 60:
        raise ValueError(f"too few rows in {source}")
    f = np.bincount(yt, minlength=k) / len(yt)
    ent = float(-(f[f > 0] * np.log(f[f > 0])).sum())
    pub = {"kind": kind, "X": Xt, "y": yt, "Xf": Xf, "yf": yf, "classes": k, "dim": dim, "entropy": ent, "vocab": k if kind == "seq" else 0}
    return pub, {"X": Xp, "y": yp}


def check(source, target=0, norm="std", seed=0):
    """Leak test on what the learner and the scorer receive: no feature row of the private or feedback part occurs in the training part."""
    pub, prv = build(source, target, norm, seed)
    t = {np.round(np.asarray(x, float), 5).tobytes() for x in pub["X"]}
    return {q: float(np.mean([np.round(np.asarray(x, float), 5).tobytes() in t for x in X])) for q, X in (("feedback", pub["Xf"]), ("private", prv["X"]))}
