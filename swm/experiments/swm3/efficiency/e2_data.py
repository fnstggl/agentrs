"""E2a data: circuits grouped into families, three sets, and the held-out scoring vectors of every circuit.

    python e2_data.py            # writes /home/user/carc/eff/e2/data.pkl and results/swm3/efficiency/e2_sets.json (names and counts only)

Sets (see PROTOCOL.md):
    training      every family that contains a cycle-12 design circuit (choosers, update rules and fixed-method selection are fitted here)
    exploratory   the families that contained only cycle-12 test circuits (they informed earlier design, so results here are exploratory)
    confirmation  families that cycle 12 never used, from the MCNC, LGSynth91 (two-level), IWLS93, LGSynth89 and EPFL archives on disk
A family is the leading alphabetic stem of a circuit's name ("new" removed, version suffixes removed): max128 / max512 / max1024 are one family,
C432 ... C7552 and c8 are one family, apla / newapla / newapla1 are one family. Duplicates across sources are kept once.
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import effcommon as C                                                                        # noqa: F401

import numpy as np

from effcommon import RAW, RES
from swm2.sl import bools as B

CIRC, ARCH, OUT = Path("/home/user/carc/p8/circ"), Path("/home/user/carc/cand/mcnc"), RAW / "e2"
SOURCES = ("LGSynth91", "IWLS93", "MCNC", "LGSynth89", "EPFL")                               # first source wins for a name
MAX_OUT, N_SCORE_NET, SCORE_FRAC, MIN_N, MAX_N_TABLE = 24, 4096, 0.25, 4, 16


def family(name: str) -> str:
    b = name.lower().split(".")[0]
    b = re.sub(r"^\d+-", "", b)
    b = re.sub(r"_(split|col|m)$", "", b)
    if b.startswith("new") and len(b) > 4:
        b = b[3:]
    s = re.match(r"[a-z_]+", b)
    s = s[0].rstrip("_") if s else b
    return {"xcpla": "cpla", "tpla": "pla"}.get(s, s) or b


def score_mask(name: str, n: int) -> np.ndarray:
    """Held-out scoring vectors of a table circuit: the same for all its outputs, never queryable."""
    N = 1 << n
    r = np.random.default_rng([2026, 12, 25, sum(map(ord, name)), n]).permutation(N)
    m = np.zeros(N, bool)
    m[r[:max(16, int(N * SCORE_FRAC))]] = True
    return m


def score_vectors(name: str, n: int) -> np.ndarray:
    return np.random.default_rng([2026, 12, 26, sum(map(ord, name)), n]).integers(0, 2, (N_SCORE_NET, n), dtype=np.uint8)


def table_outputs(name: str, n: int, outs: list) -> list:
    """Keep distinct outputs that are not an input, its complement or a constant; at most 24 neighbouring ones."""
    N = 1 << n
    sm = score_mask(name, n)
    full = (1 << N) - 1
    atoms = {B.domain(n).ATOMS[f"x{i + 1}"] for i in range(n)} if n <= MAX_N_TABLE else set()
    atoms |= {full & ~a for a in atoms}
    keep, seen = [], set()
    for on, care in outs:
        on &= care
        if (on, care) in seen or on in atoms and care == full:
            continue
        seen.add((on, care))
        from swm2.al.boolean import bits_of
        o, c = bits_of(on, N), bits_of(care, N)
        sp, sn = int((o & c & sm).sum()), int((~o & c & sm).sum())
        keep.append({"on": on, "care": care, "score_pos": sp, "score_neg": sn})
    keep = [k for k in keep if k["score_pos"] > 0 and k["score_neg"] > 0]                   # balanced error needs both classes
    s = int(np.random.default_rng([42, n, len(keep)]).integers(max(1, len(keep) - MAX_OUT + 1)))
    return keep[s:s + MAX_OUT]


def net_outputs(name: str, n: int, net: tuple) -> list:
    from swm2.al.boolean import bits_of, int_of
    X = score_vectors(name, n)
    cols = [int_of(X[:, i]) for i in range(n)]
    sims = B.simulate(net, cols, (1 << len(X)) - 1)
    keep, seen = [], set(cols) | {((1 << len(X)) - 1) & ~c for c in cols}
    for j, v in enumerate(sims):
        if v in seen:
            continue
        seen |= {v, ((1 << len(X)) - 1) & ~v}
        b = bits_of(v, len(X))
        if 0 < b.sum() < len(X):
            keep.append({"out": j, "score_pos": int(b.sum()), "score_neg": int(len(X) - b.sum())})
    s = int(np.random.default_rng([42, n, len(keep)]).integers(max(1, len(keep) - MAX_OUT + 1)))
    return keep[s:s + MAX_OUT]


def circuit_entry(name: str, text: str, kind: str, src: str) -> dict | None:
    try:
        if kind == "pla":
            i = re.search(r"^\s*\.i\s+(\d+)", text, re.M)
            if not i or not MIN_N <= int(i[1]) <= MAX_N_TABLE:
                return None
            n, outs = B.read_pla(text)
            if not MIN_N <= n <= MAX_N_TABLE:
                return None
            return {"family": family(name), "source": src, "n": n, "kind": "table", "outputs": table_outputs(name, n, outs)}
        net = B.read_blif(text)
        n = len(net[0])
        if n < MIN_N:
            return None
        if n <= 14:
            full = (1 << (1 << n)) - 1
            sims = B.simulate(net, [B.domain(n).ATOMS[f"x{i + 1}"] for i in range(n)], full)
            return {"family": family(name), "source": src, "n": n, "kind": "table", "outputs": table_outputs(name, n, [(s, full) for s in sims])}
        return {"family": family(name), "source": src, "n": n, "kind": "net", "net": net, "outputs": net_outputs(name, n, net)}
    except (ValueError, KeyError, RecursionError, MemoryError):
        return None


def main():
    esp = pickle.load((CIRC / "splits.pkl").open("rb"))
    ml = pickle.load((CIRC / "ml.pkl").open("rb"))
    old = {s: list(esp[s]) + list(ml[s]) for s in ("design", "test")}
    train_fam = {family(n) for n in old["design"]}
    used_fam = train_fam | {family(n) for n in old["test"]}
    sets = {"training": {}, "exploratory": {}, "confirmation": {}}
    raw_esp = {**esp["design"], **esp["test"]}
    raw_ml = {**ml["design"], **ml["test"]}
    for name in sorted(raw_esp):                                                             # the cycle-12 circuits, rebuilt with scoring vectors
        n, outs = raw_esp[name]
        e = {"family": family(name), "source": "Espresso", "n": n, "kind": "table", "outputs": table_outputs(name, n, outs)}
        sets["training" if e["family"] in train_fam else "exploratory"][name] = e
    for name in sorted(raw_ml):
        n, N, cols, keep, net = raw_ml[name]
        if name in sets["training"] or name in sets["exploratory"]:
            continue
        if n <= 14:
            full = (1 << (1 << n)) - 1
            sims = B.simulate(net, [B.domain(n).ATOMS[f"x{i + 1}"] for i in range(n)], full)
            e = {"family": family(name), "source": "LGSynth91", "n": n, "kind": "table", "outputs": table_outputs(name, n, [(s, full) for s in sims])}
        else:
            e = {"family": family(name), "source": "LGSynth91", "n": n, "kind": "net", "net": net, "outputs": net_outputs(name, n, net)}
        sets["training" if e["family"] in train_fam else "exploratory"][name] = e
    import py7zr
    found = {}
    for src in SOURCES:
        with py7zr.SevenZipFile(ARCH / f"{src}.7z", "r") as z:
            names = [f for f in z.getnames() if (f.endswith(".pla") or f.endswith(".blif")) and "equential" not in f]
        for f in names:
            nm, ext = f.rsplit("/", 1)[-1].rsplit(".", 1)
            if family(nm) in used_fam or nm in found:
                continue
            found[nm] = (src, f, ext)
    by_src = {}
    for nm, (src, f, ext) in found.items():
        by_src.setdefault(src, []).append((nm, f, ext))
    for src, items in by_src.items():
        dest = ARCH.parent / "conf" / src
        with py7zr.SevenZipFile(ARCH / f"{src}.7z", "r") as z:
            z.extract(path=dest, targets=[f for _, f, _ in items])
        for nm, f, ext in items:
            text = (dest / f).read_text(errors="replace")
            e = circuit_entry(nm, text, ext, src)
            if e is not None and e["outputs"]:
                sets["confirmation"][nm] = e
    groups = {}                                                                              # the same function set under two names counts once
    for nm in sorted(sets["confirmation"]):
        e = sets["confirmation"][nm]
        sig = (e["n"], tuple(sorted((o.get("on"), o.get("care"), o.get("score_pos")) for o in e["outputs"])))
        if sig in groups:
            del sets["confirmation"][nm]
        else:
            groups[sig] = nm
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "data.pkl").open("wb") as h:
        pickle.dump(sets, h)
    summary = {}
    for s, d in sets.items():
        outs = [o for e in d.values() for o in e["outputs"]]
        sparse = sum(min(o["score_pos"], o["score_neg"]) < 8 for o in outs)
        summary[s] = {"circuits": len(d), "families": len({e["family"] for e in d.values()}), "outputs": len(outs), "sparse outputs (a class under 8 scoring vectors)": sparse,
                      "table circuits": sum(e["kind"] == "table" for e in d.values()), "families list": sorted({e["family"] for e in d.values()}),
                      "circuits list": {nm: [e["family"], e["source"], e["n"], len(e["outputs"])] for nm, e in sorted(d.items())}}
        print(s, {k: v for k, v in summary[s].items() if "list" not in k})
    (RES / "e2_sets.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
