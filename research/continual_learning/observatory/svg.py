"""Minimal SVG chart primitives. Colours are CSS classes resolved by the page's light/dark tokens (html.CSS), so one
SVG serves both themes. Charts are pure functions of a derivation's JSON output.

Colour roles (dataviz reference palette): categorical slots s1..s4 for at most four highlighted series (direct-labelled),
every other series muted grey; sequential one-hue blue ramp for magnitude (heatmap); status "critical" red for
regressions; violet for intentional revision; neutral grey for not-yet-learned; hatched surface for not-evaluated.
"""
from __future__ import annotations

import base64
import html
import io
import math
from typing import Optional

import numpy as np

W_DEFAULT, H_DEFAULT = 640, 300
M = dict(l=64, r=150, t=16, b=44)          # right margin hosts direct labels


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fnum(v: float) -> str:
    """Compact tick / tooltip number formatting (inside SVG only)."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1e5 or a < 1e-3:
        return f"{v:.1e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")
    if a >= 100:
        return f"{v:,.0f}"
    return f"{v:.3g}"


class Scale:
    def __init__(self, lo, hi, a, b, log=False):
        self.log = log
        if log:
            lo, hi = max(lo, 1e-300), max(hi, 1e-300)
            if lo == hi:
                lo, hi = lo / 10, hi * 10
            self.lo, self.hi = math.log10(lo), math.log10(hi)
        else:
            if lo == hi:
                pad = abs(lo) * 0.1 or 1.0
                lo, hi = lo - pad, hi + pad
            self.lo, self.hi = lo, hi
        self.a, self.b = a, b

    def __call__(self, v):
        x = math.log10(max(v, 1e-300)) if self.log else v
        return self.a + (x - self.lo) / (self.hi - self.lo) * (self.b - self.a)

    def ticks(self, n=5):
        from matplotlib.ticker import LogLocator, MaxNLocator
        if self.log:
            t = LogLocator(base=10, numticks=n + 2).tick_values(10 ** self.lo, 10 ** self.hi)
            t = [v for v in t if 10 ** self.lo * 0.999 <= v <= 10 ** self.hi * 1.001]
            if len(t) > 7:
                t = t[:: int(math.ceil(len(t) / 6))]
            return t
        t = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]).tick_values(self.lo, self.hi)
        return [v for v in t if self.lo - 1e-12 * abs(self.hi - self.lo) <= v <= self.hi + 1e-12 * abs(self.hi - self.lo)]


def _finite(vals):
    return [v for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]


def _domain(vals, log=False, include_zero=False, pad=0.04):
    v = _finite(vals)
    if log:
        v = [x for x in v if x > 0]
    if not v:
        return (1, 10) if log else (0, 1)
    lo, hi = min(v), max(v)
    if include_zero and not log:
        lo, hi = min(lo, 0), max(hi, 0)
    if not log and hi > lo:
        d = (hi - lo) * pad
        lo, hi = lo - d, hi + d
    return lo, hi


def _axes(xs: Scale, ys: Scale, W, H, x_label, y_label, x_int=False):
    out = []
    for t in ys.ticks():
        y = ys(t)
        out.append(f'<line class="grid" x1="{M["l"]}" x2="{W - M["r"]}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{M["l"] - 6}" y="{y + 4:.1f}" text-anchor="end">{esc(fnum(t))}</text>')
    for t in xs.ticks():
        if x_int and abs(t - round(t)) > 1e-9:
            continue
        x = xs(t)
        out.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{H - M["b"]}" y2="{H - M["b"] + 4}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{H - M["b"] + 16}" text-anchor="middle">{esc(fnum(t))}</text>')
    out.append(f'<line class="axis" x1="{M["l"]}" x2="{W - M["r"]}" y1="{H - M["b"]}" y2="{H - M["b"]}"/>')
    out.append(f'<text class="lab" x="{(M["l"] + W - M["r"]) / 2:.1f}" y="{H - 6}" text-anchor="middle">{esc(x_label)}</text>')
    out.append(f'<text class="lab" transform="translate(14,{(M["t"] + H - M["b"]) / 2:.1f}) rotate(-90)" '
               f'text-anchor="middle">{esc(y_label)}</text>')
    return out


def _spread_labels(items, min_gap=13, top=0, bottom=1e9):
    """items: list of [y, text, cls]; nudges label y positions apart (simple sweep)."""
    items.sort(key=lambda it: it[0])
    for i in range(1, len(items)):
        if items[i][0] - items[i - 1][0] < min_gap:
            items[i][0] = items[i - 1][0] + min_gap
    over = items[-1][0] - bottom if items else 0
    if over > 0:
        for it in items:
            it[0] -= over
    return items


def line_chart(series: list, x_label: str, y_label: str, W=W_DEFAULT, H=H_DEFAULT, xlog=False, ylog=False,
               y_domain=None, refs: Optional[list] = None, x_int=True, label=None) -> str:
    """series: dicts {name, x, y, lo?, hi?, slot (1..4) or None (muted)}; refs: [{y, label}] horizontal references."""
    allx = [v for s in series for v in s["x"]]
    ally = [v for s in series for v in s["y"]] + [v for s in series for v in (s.get("lo") or []) + (s.get("hi") or [])]
    ally += [r["y"] for r in refs or []]
    xd = _domain(allx, xlog, pad=0)
    yd = y_domain or _domain(ally, ylog)
    xs = Scale(xd[0], xd[1], M["l"], W - M["r"], xlog)
    ys = Scale(yd[0], yd[1], H - M["b"], M["t"], ylog)
    out = [f'<svg class="viz" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(label or y_label)}" '
           f'xmlns="http://www.w3.org/2000/svg">']
    out += _axes(xs, ys, W, H, x_label, y_label, x_int=x_int and not xlog)
    for r in refs or []:
        y = ys(r["y"])
        out.append(f'<line class="ref" x1="{M["l"]}" x2="{W - M["r"]}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{M["l"] + 4}" y="{y - 4:.1f}">{esc(r["label"])}</text>')
    labels = []
    ordered = [s for s in series if not s.get("slot")] + [s for s in series if s.get("slot")]
    for s in ordered:
        pts = [(x, y) for x, y in zip(s["x"], s["y"]) if y is not None and x is not None
               and (not ylog or y > 0) and (not xlog or x > 0)]
        if not pts:
            continue
        cls = f's{s["slot"]}' if s.get("slot") else "mute"
        if s.get("lo") and s.get("hi"):
            band = [(x, lo, hi) for x, lo, hi in zip(s["x"], s["lo"], s["hi"]) if lo is not None and hi is not None
                    and (not ylog or lo > 0)]
            if len(band) > 1 and s.get("slot"):
                d = "M" + " L".join(f"{xs(x):.1f},{ys(hi):.1f}" for x, lo, hi in band)
                d += " L" + " L".join(f"{xs(x):.1f},{ys(lo):.1f}" for x, lo, hi in reversed(band)) + " Z"
                out.append(f'<path class="band b{s["slot"]}" d="{d}"/>')
        d = "M" + " L".join(f"{xs(x):.1f},{ys(y):.1f}" for x, y in pts)
        out.append(f'<g><title>{esc(s["name"])}</title><path class="ln {cls}" d="{d}"/>')
        if len(pts) <= 60 and s.get("slot"):
            for x, y in pts:
                out.append(f'<circle class="hit" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="9"><title>{esc(s["name"])}: '
                           f'{esc(x_label)} {esc(fnum(x))}, {esc(fnum(y))}</title></circle>')
            if s.get("slot") and len(pts) <= 30:
                for x, y in pts:
                    out.append(f'<circle class="pt {cls}" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="2.5"/>')
        out.append("</g>")
        if s.get("slot"):
            labels.append([ys(pts[-1][1]) + 4, s["name"], cls])
    for y, text, cls in _spread_labels(labels, bottom=H - M["b"]):
        out.append(f'<text class="dl" x="{W - M["r"] + 6}" y="{y:.1f}">{esc(_trunc(text, 22))}</text>')
    out.append("</svg>")
    return "".join(out)


def _trunc(s, n):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def scatter_chart(points: list, x_label: str, y_label: str, front: list, W=W_DEFAULT, H=320, xlog=False, ylog=False,
                  x_better="high", y_better="high", label=None) -> str:
    """points: dicts {name, x, y, xlo?, xhi?, ylo?, yhi?}; front = indices of non-dominated points (highlighted)."""
    pts = [p for p in points if p.get("x") is not None and p.get("y") is not None
           and (not xlog or p["x"] > 0) and (not ylog or p["y"] > 0)]
    xd = _domain([p["x"] for p in pts], xlog)
    yd = _domain([p["y"] for p in pts], ylog)
    xs = Scale(xd[0], xd[1], M["l"], W - M["r"], xlog)
    ys = Scale(yd[0], yd[1], H - M["b"], M["t"], ylog)
    out = [f'<svg class="viz" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(label or y_label)}" '
           f'xmlns="http://www.w3.org/2000/svg">']
    out += _axes(xs, ys, W, H, x_label, y_label, x_int=False)
    fr = [points[i] for i in front if points[i] in pts]
    if len(fr) > 1:
        fr_s = sorted(fr, key=lambda p: p["x"])
        d = "M" + " L".join(f"{xs(p['x']):.1f},{ys(p['y']):.1f}" for p in fr_s)
        out.append(f'<path class="ln s1 front" d="{d}"/>')
    labels = []
    for i, p in enumerate(points):
        if p not in pts:
            continue
        on = i in front
        cx, cy = xs(p["x"]), ys(p["y"])
        cls = "s1" if on else "mute"
        out.append(f'<g><title>{esc(p["name"])}: {esc(x_label)} {esc(fnum(p["x"]))}; {esc(y_label)} '
                   f'{esc(fnum(p["y"]))}{" (Pareto-optimal)" if on else ""}</title>'
                   f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="12"/>'
                   f'<circle class="dot {cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="{5 if on else 4}"/></g>')
        if on:
            labels.append([cy + 4, p["name"], cx])
    labels.sort(key=lambda it: it[0])
    for k in range(1, len(labels)):
        if labels[k][0] - labels[k - 1][0] < 12 and abs(labels[k][2] - labels[k - 1][2]) < 120:
            labels[k][0] = labels[k - 1][0] + 12
    for y, text, cx in labels[:8]:
        anchor = "start" if cx < W - M["r"] - 80 else "end"
        dx = 8 if anchor == "start" else -8
        out.append(f'<text class="dl" x="{cx + dx:.1f}" y="{y:.1f}" text-anchor="{anchor}">{esc(_trunc(text, 24))}</text>')
    out.append("</svg>")
    return "".join(out)


def dot_ci_chart(rows: list, x_label: str, W=W_DEFAULT, xlog=False, label=None, ref=None) -> str:
    """Horizontal seed-level dot plot: rows {name, seeds: [v], mean, lo, hi, slot?}. Learners on the y axis."""
    rh = 20
    H = M["t"] + M["b"] + rh * max(1, len(rows))
    left = 210
    vals = [v for r in rows for v in r["seeds"]] + [r.get("lo") for r in rows] + [r.get("hi") for r in rows]
    if ref is not None:
        vals.append(ref["x"])
    xd = _domain(vals, xlog)
    xs = Scale(xd[0], xd[1], left, W - 24, xlog)
    out = [f'<svg class="viz" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(label or x_label)}" '
           f'xmlns="http://www.w3.org/2000/svg">']
    for t in xs.ticks():
        x = xs(t)
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{M["t"]}" y2="{H - M["b"]}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{H - M["b"] + 16}" text-anchor="middle">{esc(fnum(t))}</text>')
    out.append(f'<text class="lab" x="{(left + W - 24) / 2:.1f}" y="{H - 8}" text-anchor="middle">{esc(x_label)}</text>')
    if ref is not None:
        x = xs(ref["x"])
        out.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{M["t"]}" y2="{H - M["b"]}"/>')
        out.append(f'<text class="tick" x="{x + 3:.1f}" y="{M["t"] + 8}">{esc(ref["label"])}</text>')
    for k, r in enumerate(rows):
        y = M["t"] + rh * k + rh / 2
        cls = f's{r["slot"]}' if r.get("slot") else "ink"
        out.append(f'<text class="rowlab" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{esc(_trunc(r["name"], 30))}</text>')
        if r.get("lo") is not None and r.get("hi") is not None and (not xlog or r["lo"] > 0):
            out.append(f'<line class="ci {cls}" x1="{xs(r["lo"]):.1f}" x2="{xs(r["hi"]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        for v in r["seeds"]:
            if v is None or (xlog and v <= 0):
                continue
            out.append(f'<circle class="seed {cls}" cx="{xs(v):.1f}" cy="{y:.1f}" r="3.5"><title>{esc(r["name"])} seed '
                       f'value {esc(fnum(v))}</title></circle>')
        if r.get("mean") is not None and (not xlog or r["mean"] > 0):
            mx = xs(r["mean"])
            ci = (f'; 95% t-interval {fnum(r["lo"])} to {fnum(r["hi"])}' if r.get("lo") is not None else
                  "; one seed, no interval")
            out.append(f'<g><title>{esc(r["name"])}: mean {esc(fnum(r["mean"]))}{esc(ci)} (n={len(r["seeds"])})</title>'
                       f'<rect class="hit" x="{left}" y="{y - rh / 2:.1f}" width="{W - 24 - left}" height="{rh}"/>'
                       f'<line class="meanmark {cls}" x1="{mx:.1f}" x2="{mx:.1f}" y1="{y - 7:.1f}" y2="{y + 7:.1f}"/></g>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------------------------------------------- heatmaps
RAMP_LIGHT = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
              "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
RAMP_DARK = list(reversed(RAMP_LIGHT))   # low values recede toward the dark surface
NYL_RGBA = {"light": (0xe2, 0xe2, 0xe2, 255), "dark": (0x3a, 0x3a, 0x3a, 255)}
REG_RGBA = (0xdc, 0x3c, 0x3d, 255)       # status critical (same in both modes)
REV_RGBA = {"light": (0x6a, 0x4c, 0xe2, 255), "dark": (0x98, 0x87, 0xef, 255)}


def _hex(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (255,)


def _ramp(vals01, ramp):
    cols = np.array([_hex(c) for c in ramp], float)
    pos = np.clip(vals01, 0, 1) * (len(ramp) - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(ramp) - 1)
    f = (pos - i0)[..., None]
    return cols[i0] * (1 - f) + cols[i1] * f


def _png(rgba: np.ndarray) -> str:
    from matplotlib.image import imsave
    buf = io.BytesIO()
    imsave(buf, (rgba / 255.0).clip(0, 1), format="png")
    return base64.b64encode(buf.getvalue()).decode()


CELL_CHARS = "0123456789abc"


def heatmap_images(cells: list):
    """cells: one string per evaluation row (derivation `heatmap`): '0'..'c' = retained, ramp bin; 'N' = not yet
    learned; '.' = not evaluated; 'X' = regression; 'V' = intentional revision. Returns PNG (light, dark), tasks on
    the vertical axis (oldest at top), training time horizontal, one pixel per cell."""
    K, T = len(cells), len(cells[0])
    out = []
    for mode, ramp in (("light", RAMP_LIGHT), ("dark", RAMP_DARK)):
        pal = {c: _hex(ramp[i]) for i, c in enumerate(CELL_CHARS)}
        pal.update({"N": NYL_RGBA[mode], ".": (0, 0, 0, 0), "X": REG_RGBA, "V": REV_RGBA[mode]})
        img = np.zeros((T, K, 4), float)
        for k, row in enumerate(cells):
            img[:, k, :] = [pal[ch] for ch in row]
        out.append(_png(img))
    return out


def heatmap_svg(data: dict, label=None, tips=True) -> str:
    """data: output of derivation `heatmap`."""
    cells = data["cells"]
    K, T = data["K"], data["T"]
    light, dark = heatmap_images(cells)
    pw = int(min(520, max(140, 18 * K)))
    ph = int(min(420, max(110, 6 * T)))
    ml, mt, mb, mr = 46, 8, 36, 10
    Wt, Ht = ml + pw + mr, mt + ph + mb
    o = [f'<svg class="viz heat" viewBox="0 0 {Wt} {Ht}" width="{Wt}" style="max-width:100%" role="img" '
         f'aria-label="{esc(label or "retention matrix")}" xmlns="http://www.w3.org/2000/svg">',
         f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="url(#hatch)"/>']
    for cls, b64 in (("only-light", light), ("only-dark", dark)):
        o.append(f'<image class="{cls}" x="{ml}" y="{mt}" width="{pw}" height="{ph}" preserveAspectRatio="none" '
                 f'image-rendering="pixelated" style="image-rendering:pixelated" href="data:image/png;base64,{b64}"/>')
    o.append(f'<rect class="frame" x="{ml}" y="{mt}" width="{pw}" height="{ph}"/>')
    t = data["t"]
    cw, chh = pw / K, ph / T
    for k in sorted(set([0, K - 1] + list(range(0, K, max(1, int(math.ceil(K / 6))))))):
        x = ml + (k + 0.5) * cw
        o.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 13}" text-anchor="middle">{esc(t[k])}</text>')
    o.append(f'<text class="lab" x="{ml + pw / 2:.1f}" y="{Ht - 4}" text-anchor="middle">{esc(data.get("t_label", "tasks trained"))}</text>')
    for i in sorted(set([0, T - 1] + list(range(0, T, max(1, int(math.ceil(T / 6))))))):
        y = mt + (i + 0.5) * chh
        o.append(f'<text class="tick" x="{ml - 4}" y="{y + 4:.1f}" text-anchor="end">{i + 1}</text>')
    o.append(f'<text class="lab" transform="translate(11,{mt + ph / 2:.1f}) rotate(-90)" text-anchor="middle">task</text>')
    tips = data.get("tips") if tips else None
    if tips:
        names = {"N": "not yet learned", ".": "not evaluated", "X": "regression", "V": "intentional revision"}
        for k in range(K):
            for i in range(T):
                ch = cells[k][i]
                v, f = tips[k][i]
                tip = (f"task {i + 1}, t={t[k]}: {names.get(ch, 'retained')} {fnum(v)}"
                       + (f", F {fnum(f)}" if f is not None else ""))
                o.append(f'<rect class="cellhit" x="{ml + k * cw:.1f}" y="{mt + i * chh:.1f}" width="{cw:.1f}" '
                         f'height="{chh:.1f}"><title>{esc(tip)}</title></rect>')
    o.append("</svg>")
    return "".join(o)


def heat_legend_svg(lo: float, hi: float, metric: str) -> str:
    """Shared legend: performance ramp + the four other cell states."""
    W, H = 640, 58
    o = [f'<svg class="viz" viewBox="0 0 {W} {H}" width="{W}" style="max-width:100%" role="img" aria-label="heatmap legend" '
         f'xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="lg-light">']
    o += [f'<stop offset="{i / (len(RAMP_LIGHT) - 1):.3f}" stop-color="{c}"/>' for i, c in enumerate(RAMP_LIGHT)]
    o.append('</linearGradient><linearGradient id="lg-dark">')
    o += [f'<stop offset="{i / (len(RAMP_DARK) - 1):.3f}" stop-color="{c}"/>' for i, c in enumerate(RAMP_DARK)]
    o.append("</linearGradient></defs>")
    o.append('<rect class="only-light" x="0" y="6" width="200" height="14" fill="url(#lg-light)"/>')
    o.append('<rect class="only-dark" x="0" y="6" width="200" height="14" fill="url(#lg-dark)"/>')
    o.append(f'<text class="tick" x="0" y="34">{esc(fnum(lo))}</text>')
    o.append(f'<text class="tick" x="200" y="34" text-anchor="end">{esc(fnum(hi))}</text>')
    o.append(f'<text class="tick" x="100" y="50" text-anchor="middle">retained: {esc(_trunc(metric, 34))}</text>')
    x = 222
    for cls, name in (("nyl", "not yet learned"), ("ne", "not evaluated"), ("reg", "regression"),
                      ("rev", "intentional revision")):
        fill = 'fill="url(#hatch)"' if cls == "ne" else ""
        o.append(f'<rect class="sw {cls}" x="{x}" y="6" width="14" height="14" {fill}/>'
                 f'<text class="tick" x="{x + 19}" y="17">{esc(name)}</text>')
        x += 104
    o.append("</svg>")
    return "".join(o)


HATCH_DEFS = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>'
              '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
              '<rect width="6" height="6" class="hatchbg"/><line x1="0" y1="0" x2="0" y2="6" class="hatchln"/>'
              '</pattern></defs></svg>')


def groups_scatter(groups: list, x_label: str, y_label: str, W=W_DEFAULT, H=320, xlog=False, ylog=False,
                   identity=False, hlines: Optional[list] = None, label=None) -> str:
    """groups: [{name, slot (1..3) or None, pts: [[x, y, tag], ...]}]; legend drawn top-left; identity adds y = x."""
    allp = [(p[0], p[1]) for g in groups for p in g["pts"] if p[0] is not None and p[1] is not None
            and (not xlog or p[0] > 0) and (not ylog or p[1] > 0)]
    xv = [p[0] for p in allp] + ([p[1] for p in allp] if identity else [])
    yv = [p[1] for p in allp] + ([p[0] for p in allp] if identity else []) + [h["y"] for h in hlines or []]
    xd, yd = _domain(xv, xlog), _domain(yv, ylog)
    xs = Scale(xd[0], xd[1], M["l"], W - M["r"], xlog)
    ys = Scale(yd[0], yd[1], H - M["b"], M["t"] + 14, ylog)
    o = [f'<svg class="viz" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(label or y_label)}" '
         f'xmlns="http://www.w3.org/2000/svg">']
    o += _axes(xs, ys, W, H, x_label, y_label)
    if identity:
        a, b = max(xd[0], yd[0]), min(xd[1], yd[1])
        if b > a:
            o.append(f'<line class="ref" x1="{xs(a):.1f}" y1="{ys(a):.1f}" x2="{xs(b):.1f}" y2="{ys(b):.1f}"/>')
            o.append(f'<text class="tick" x="{xs(b) + 4:.1f}" y="{ys(b):.1f}">y = x</text>')
    for h in hlines or []:
        y = ys(h["y"])
        o.append(f'<line class="ref" x1="{M["l"]}" x2="{W - M["r"]}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text class="tick" x="{W - M["r"] + 4}" y="{y + 4:.1f}">{esc(h["label"])}</text>')
    lx = M["l"]
    for g in groups:
        cls = f's{g["slot"]}' if g.get("slot") else "mute"
        o.append(f'<circle class="dot {cls} pt" cx="{lx + 5}" cy="{M["t"] + 2}" r="4"/>'
                 f'<text class="tick" x="{lx + 13}" y="{M["t"] + 6}">{esc(_trunc(g["name"], 26))}</text>')
        lx += 22 + 7 * min(len(str(g["name"])), 26)
        for p in g["pts"]:
            x, y = p[0], p[1]
            if x is None or y is None or (xlog and x <= 0) or (ylog and y <= 0):
                continue
            tag = f" ({p[2]})" if len(p) > 2 and p[2] is not None else ""
            o.append(f'<circle class="dot pt {cls}" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="4"><title>{esc(g["name"])}'
                     f'{esc(tag)}: {esc(fnum(x))}, {esc(fnum(y))}</title></circle>')
    o.append("</svg>")
    return "".join(o)
