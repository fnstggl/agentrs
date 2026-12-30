"""Independent grading of the GPU worker's crossed panels (F141, F142), written from the description of its files, not from its program: the mask of questions beyond the border from the public rows, the choices from candidates and beliefs, the losses from the
opened labels, units = histories.   panels.py PUBLIC PRIVATE PANELS"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import pins, revise as RV                                                    # noqa: E402

FIRST, SOLD, FLOOR = 8, 64, 1e-4


def beyond(here, d):
    """Rows of one problem (8 of the prefix, 64 for sale, the questions) -> the questions on the side of the rows for sale. One column parts prefix and sale; the description of the packet says that half of the questions lie on either side, which places the
    border. Second value: how many columns part them; third: questions in the gap, where the rows alone would not say"""
    a, b, q = here[:FIRST, :d], here[FIRST:FIRST + SOLD, :d], here[FIRST + SOLD:, :d]
    up, down = b.min(0) - a.max(0), a.min(0) - b.max(0)                                      # width of the gap if the sale lies above, below
    gap = np.maximum(up, down)
    j = int(np.argmax(np.where(gap > 0, gap / here[:, :d].std(0), -np.inf)))
    far = np.zeros(len(q), bool)
    far[np.argsort(-q[:, j] if up[j] > 0 else q[:, j])[:len(q) // 2]] = True
    low, high = sorted((b[:, j].min(), a[:, j].max())) if up[j] > 0 else sorted((a[:, j].min(), b[:, j].max()))
    return far, int((gap > 0).sum()), (q[:, j] > low) & (q[:, j] < high)


def scores(belief, cand, mask):
    """What a belief expects of every candidate on the masked questions: [twins, questions, 4], [twins, candidates, questions, 4] -> [twins, candidates]"""
    return (np.einsum("bqk,bcqk->bcq", belief, np.log(np.maximum(cand, FLOOR))) * mask[:, None]).sum(2)


def grade(pub, prv, z):
    some, H = z["pairs"], z["history"]
    x = pub["here_half"].astype(np.float32) * pub["here_scale"] + pub["here_zero"]
    got = [beyond(x[p], int(pub["d"][p])) for p in some]
    mine, near = np.stack([g[0] for g in got]).repeat(2, 0), np.stack([g[2] for g in got]).repeat(2, 0)
    away, y, h = prv["away"][some].repeat(2, 0).astype(bool), prv["yq"][some].reshape(-1, 256).astype(int), H.repeat(2)
    out = {"mask": {"columns that part prefix and sale (most in a problem)": max(g[1] for g in got), "questions where my mask and theirs differ": int((mine != z["mask:outside"]).sum()), "questions in the gap, placed only by the announced halves": int(near.sum()),
                    "my mask against the truth": int((mine != away).sum()), "their mask against the truth": int((z["mask:outside"] != away).sum()), "random mask as large as theirs": bool((z["mask:as many by chance"].sum(1) == z["mask:outside"].sum(1)).all())}}
    names, L = [str(q) for q in z["sizes"]] if "sizes" in z else [], {}
    loss = lambda p, on: -(np.log(np.maximum(np.take_along_axis(p, y.reshape(len(y), *(1,) * (p.ndim - 3), 256, 1), p.ndim - 1)[..., 0], FLOOR)) * on.reshape(len(y), *(1,) * (p.ndim - 3), 256)).sum(-1) / on.sum(1).reshape(len(y), *(1,) * (p.ndim - 3))
    for t in ("16", "32"):
        c = z[f"candidates:normal@{t}"].astype(np.float64)
        each = loss(c, away)
        L["best of the 64 in hindsight", t], L["median of the 64", t] = each.min(1), np.median(each, 1)
        for b in ("normal", "normal again", "large", "two normal"):
            B = z[f"belief:{b}@{t}"].astype(np.float64)
            L[f"belief of {b}", t] = loss(B, away)
            for m, on in (("all", np.ones_like(mine)), ("outside", mine), ("as many by chance", z["mask:as many by chance"])):
                s = scores(B, c, on)
                pick = s.argmax(1)
                key = f"normal, ranked by {b}, {m}"
                theirs = z[f"choice:{key}@{t}"]
                r = out.setdefault("choices rebuilt", {}).setdefault(f"{b}, {m}, {t}", {})
                r["same choice"] = int((pick == theirs).sum())
                r["largest loss of score by their choice where not"] = round(float((s.max(1) - np.take_along_axis(s, theirs[:, None], 1)[:, 0]).max()), 4)
                if f"score:{key}@{t}" in z:
                    r["largest difference of score"] = round(float(np.abs(s - z[f"score:{key}@{t}"]).max()), 4)
                L[key, t] = np.take_along_axis(each, pick[:, None], 1)[:, 0]
                L[key + ", inside", t] = np.take_along_axis(loss(c, ~away), pick[:, None], 1)[:, 0]
                if m == "outside":                                                           # forecasts inside the border exchanged between candidates: the choice may not move
                    turned = np.where(mine[:, None, :, None], c, c[:, ::-1])
                    r["moved by forecasts inside"] = int((scores(B, turned, on).argmax(1) != pick).sum())
    say = lambda d: [round(float(v), 4) for v in RV.interval([d[h == q].mean() for q in sorted(set(h.tolist()))])]
    out["loss beyond the border"] = {f"{k} @{t}": round(float(np.mean([v[h == q].mean() for q in set(h.tolist())])), 4) for (k, t), v in L.items()}
    R = lambda m, b="normal": f"normal, ranked by {b}, {m}"
    out["better than"] = {f"{a} over {b} @{t}": say(L[b, t] - L[a, t]) for t in ("16", "32") for a, b in ((R("outside"), R("all")), (R("outside"), R("as many by chance")), (R("outside") + ", inside", R("all") + ", inside"), (R("all", "large"), R("all")), (R("all", "two normal"), R("all")),
                                                                                                        ("best of the 64 in hindsight", R("all")), (R("all"), "median of the 64"), ("belief of normal", R("all")))}
    # how much of the room between the chosen one and the best in hindsight is luck: best on half of the questions beyond the border, judged on the other half
    r = np.random.default_rng(0)
    for t in ("16", "32"):
        c, d = z[f"candidates:normal@{t}"].astype(np.float64), []
        for _ in range(20):
            half = r.random(away.shape) < .5
            a, b = loss(c, away & half), loss(c, away & ~half)
            d.append(np.take_along_axis(b, scores(z[f"belief:normal@{t}"].astype(np.float64), c, np.ones_like(mine)).argmax(1)[:, None], 1)[:, 0] - np.take_along_axis(b, a.argmin(1)[:, None], 1)[:, 0])
        out.setdefault("room for choosing that is no luck of the questions: best on one half, judged on the other", {})[t] = say(np.mean(d, 0))
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    print(json.dumps({"read_with": receipt, **grade(*[dict(np.load(f)) for f in sys.argv[1:4]])}, indent=1))
