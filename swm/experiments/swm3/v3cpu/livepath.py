"""An independent check of the GPU worker's live path (F137 to F140), written from the description of its files alone, not from its program: who stopped when, which labels were seen, whether the stated worth foretells the stops, whether reruns are the same artifact.
livepath.py PUBLIC REPLIES ANSWERS GRAPHS -> a list of findings with yes or no; nothing here says anything about quality"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import deployment as DE                                                                      # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402

LOTS = ((0, 8), (8, 16), (16, 24))                                                           # labels bought at each stop: 8, 8, 8 after the prefix of 8


def reached(z, a):
    """Labels in all at which this arm stopped, from the rows that left the shop -> [pairs, 2]"""
    return DE.NE.FIRST + z[f"released:{a}"].astype(bool).sum(-1)


def checks(z, graphs, lots=3, bundle=8):
    S, out = DE.seen(z), {}
    names = [q[4:] for q in z if q.startswith("arm:")]
    out["arms, and arms refused"] = [len(names), sorted(a for a in names if not S[a]["allowed"])]
    out["says used but it neither left the shop nor was read"] = sorted(a for a in names if f"released:{a}" in z and f"fitted:{a}" in z and (z[f"used:{a}"].astype(bool) & ~(z[f"released:{a}"].astype(bool) | z[f"fitted:{a}"].astype(bool))).any())
    out["fit read a row that never left the shop"] = sorted(a for a in names if f"released:{a}" in z and f"fitted:{a}" in z and (z[f"fitted:{a}"].astype(bool) & ~z[f"released:{a}"].astype(bool)).any())
    live = [a for a in names if f"worth:{a}" in z]
    out["stops, labels in all"] = {a: reached(z, a).tolist() for a in live}
    out["stops are whole lots"] = all(((reached(z, a) - DE.NE.FIRST) % bundle == 0).all() for a in live)
    out["bought agrees with the shop"] = {a: bool((z[f"bought:{a}"] == z[f"released:{a}"].astype(bool).sum(-1)).all()) for a in live if f"bought:{a}" in z}
    same = [("forced", "maker own at 32, after@32"), ("forced, restored", "forced"), ("live, poisoned", "live"), ("live, own signal", "live"), ("planted graph", "forced")]
    out["same artifact"] = {f"{a} = {b}": DE.alike(z, a, b, graphs) for a, b in same if f"arm:{a}" in z and f"arm:{b}" in z}
    # worth asked at the first decision before any reply: the same for both twins, and the same number as the fixed run foresaw
    w = z["worth:live"]
    out["first worth alike in the twins"] = float(np.abs(w[:, 0, 0] - w[:, 1, 0]).max())
    fixed = np.stack([z[f"gain:maker own@{n}"] for n in (8, 16, 24)], -1)
    at = np.stack([reached(z, "live") >= DE.NE.FIRST + bundle * j for j in range(lots)], -1)
    d = np.where(at, np.abs(w - fixed), 0)
    out["worth of the live run against the fixed run at every decision reached"] = {"largest difference": float(np.nanmax(d)), "decisions reached": int(at.sum()), "said where not reached": int((~at & np.isfinite(w) & (w != 0)).sum())}
    return out


def rule(z, a="live"):
    """Is there one threshold per lot that parts the decisions to go on from the decisions to stop? -> [(largest worth at a stop, smallest worth at going on)] a lot"""
    w, n, out = z[f"worth:{a}"], (reached(z, a) - DE.NE.FIRST) // 8, []
    for j in range(w.shape[-1]):
        stop, on = w[..., j][n == j], w[..., j][n > j]
        out.append([float(stop.max()) if stop.size else None, float(on.min()) if on.size else None, bool(not stop.size or not on.size or stop.max() < on.min())])
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    z, g = dict(np.load(a[2])), dict(np.load(a[3]))
    r = checks(z, g)
    r["one threshold a lot parts stopping from going on"] = {q[6:]: rule(z, q[6:]) for q in z if q.startswith("worth:")}
    print(json.dumps({"read_with": receipt, **r}, indent=1))
