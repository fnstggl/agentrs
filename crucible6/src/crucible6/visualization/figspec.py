"""Backend-neutral figure specifications, rendered twice: static PNG + SVG (matplotlib, publication figures) and an
interactive Plotly fragment (dashboard). A figure is DATA (FigureSpec); both renderers draw exactly the same series,
so the static and the interactive version cannot disagree.

Honesty is structural: a panel without measured data has status NOT MEASURED / IN PROGRESS / ZERO and a message, and
is drawn as an empty frame with that text, never with placeholder values. Every figure carries its 26.7 caption
(conditions, architectures, seed counts, budgets, evaluation distributions, CI method, censoring / missing data,
developmental vs confirmatory), and the static renderer prints it inside the image.
"""
from __future__ import annotations

import io
import textwrap
from dataclasses import dataclass, field

STATUS_MEASURED = "MEASURED"
STATUS_NOT_MEASURED = "NOT MEASURED"
STATUS_IN_PROGRESS = "IN PROGRESS"
STATUS_ZERO = "ZERO VERIFIED DISCOVERIES"
STATUS_HISTORICAL = "HISTORICAL"
STATUS_ENGINEERING = "ENGINEERING EVIDENCE"      # mechanics only; never learning evidence, never a headline count
STATUSES = (STATUS_MEASURED, STATUS_NOT_MEASURED, STATUS_IN_PROGRESS, STATUS_ZERO, STATUS_HISTORICAL,
            STATUS_ENGINEERING)

# Categorical slots (dataviz reference palette, fixed order; colour follows the entity, never its rank).
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
FAMILY_COLOR = {"cam": SLOTS[0], "ppo_rnn": SLOTS[1], "world_model": SLOTS[2], "hierarchical": SLOTS[3],
                "curiosity": SLOTS[4], "dreamer": SLOTS[5], "cam_ablation": SLOTS[6], "other": SLOTS[7]}
# Controls are reference marks: neutral inks with a dash pattern as the secondary encoding.
CONTROL_STYLE = {"random": ("#7a7a7a", "dash"), "frozen": ("#9c9c9c", "dot"), "wait_only": ("#4d4d4d", "dashdot"),
                 "scripted_reference": ("#b0b0b0", "longdash")}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS_COLOR = {STATUS_MEASURED: "#0aac23", STATUS_NOT_MEASURED: "#666666", STATUS_IN_PROGRESS: "#fbb315",
                STATUS_ZERO: "#666666", STATUS_HISTORICAL: "#6a4ce2", STATUS_ENGINEERING: "#b36b00"}


def family_style(family: str) -> tuple[str, str]:
    if family in CONTROL_STYLE:
        return CONTROL_STYLE[family]
    return FAMILY_COLOR.get(family, SLOTS[7]), "solid"


@dataclass
class Series:
    kind: str                         # line | step | scatter | bar | hline | heatmap
    name: str
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    lo: list | None = None            # interval lower bounds (same length as y), None = no interval
    hi: list | None = None
    color: str = SLOTS[0]
    dash: str = "solid"               # solid | dash | dot | dashdot | longdash
    width: float = 2.0
    opacity: float = 1.0
    hover: list | None = None         # per-point hover text
    z: list | None = None             # heatmap [rows][cols]; None cells = unavailable
    zlabels: list | None = None       # heatmap cell annotations (e.g. "not acquired")
    show_legend: bool = True


@dataclass
class Panel:
    title: str
    xlabel: str = ""
    ylabel: str = ""
    series: list = field(default_factory=list)
    status: str = STATUS_MEASURED
    message: str | None = None        # shown in an empty panel (NOT MEASURED / IN PROGRESS / ZERO)
    xlog: bool = False
    categorical_x: bool = False
    hline: float | None = None        # reference line (e.g. 1x in G04)
    hline_label: str | None = None
    ylim: tuple | None = None

    @property
    def empty(self) -> bool:
        return not self.series


@dataclass
class FigureSpec:
    gid: str
    filename: str
    title: str
    status: str
    panels: list
    caption: dict                     # 26.7 fields (see CAPTION_KEYS)
    notes: list = field(default_factory=list)
    rows: list = field(default_factory=list)   # machine-readable data behind the figure (CSV / metrics.json)
    svg_only: bool = False            # skill_hierarchy: SVG only (26.6 lists skill_hierarchy.svg)


CAPTION_KEYS = ("conditions", "architectures", "seeds", "budgets", "evaluation", "intervals", "censoring",
                "phase")


def caption_text(spec: FigureSpec) -> str:
    parts = []
    for k in CAPTION_KEYS:
        v = spec.caption.get(k)
        parts.append(f"{k}: {v if v not in (None, '') else 'NOT MEASURED'}")
    return " | ".join(parts)


# ------------------------------------------------------------------------------------------------ matplotlib
_DASH_MPL = {"solid": "-", "dash": "--", "dot": ":", "dashdot": "-.", "longdash": (0, (8, 3))}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"svg.hashsalt": "crucible6-observatory", "svg.fonttype": "none", "font.family": "DejaVu Sans",
                                "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                                "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                                "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                                "axes.spines.top": False, "axes.spines.right": False, "path.simplify": False})
    return plt


def render_static(spec: FigureSpec, want=("png", "svg")) -> dict:
    """{'png': bytes, 'svg': bytes} (deterministic: fixed hash salt, no dates or software metadata)."""
    plt = _mpl()
    n = max(1, len(spec.panels))
    ncol = 1 if n == 1 else 2
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 3.6 * nrow + 1.4), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        _draw_panel(ax, spec.panels[i] if spec.panels else Panel(spec.title, status=spec.status,
                                                                   message=spec.status))
    badge = spec.status
    head = "\n".join(textwrap.wrap(f"{spec.gid}  {spec.title}   [{badge}]", 70 if ncol == 1 else 140))
    fig.suptitle(head, fontsize=11, color=INK, x=0.01, ha="left")
    cap = "\n".join(textwrap.wrap(caption_text(spec), 160 if ncol == 2 else 95))
    fig.text(0.01, 0.005, cap, fontsize=6.5, color=INK2, va="bottom", ha="left")
    fig.tight_layout(rect=(0, 0.02 + 0.012 * cap.count("\n") + 0.02, 1, 0.94))
    out = {}
    for fmt in want:
        buf = io.BytesIO()
        meta = {"Software": None} if fmt == "png" else {"Date": None, "Creator": None}
        fig.savefig(buf, format=fmt, dpi=110, metadata=meta)
        out[fmt] = buf.getvalue()
    plt.close(fig)
    return out


def _draw_panel(ax, p: Panel) -> None:
    ax.set_title("\n".join(textwrap.wrap(p.title, 78)), fontsize=9, loc="left")
    ax.set_axisbelow(True)
    ax.set_xlabel(p.xlabel)
    ax.set_ylabel(p.ylabel)
    if p.empty:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        msg = p.message or p.status
        ax.text(0.5, 0.55, p.status, ha="center", va="center", fontsize=13, color=STATUS_COLOR.get(p.status, INK2),
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.35, "\n".join(textwrap.wrap(msg, 70)) if msg != p.status else "", ha="center", va="center",
                fontsize=7.5, color=INK2, transform=ax.transAxes)
        return
    cats = None
    if p.categorical_x:
        cats = []
        for s in p.series:
            for x in s.x:
                if x not in cats:
                    cats.append(x)
    bars = [i for i, s in enumerate(p.series) if s.kind == "bar"]
    holders = {}                                  # category -> bar series that have it (dodge only those)
    for i in bars:
        for x in p.series[i].x:
            holders.setdefault(x, []).append(i)
    for si, s in enumerate(p.series):
        ls = _DASH_MPL.get(s.dash, "-")
        if s.kind == "heatmap":
            _draw_heatmap(ax, s)
            continue
        if s.kind == "hline":
            ax.axhline(s.y[0], color=s.color, ls=ls, lw=1.2, label=s.name if s.show_legend else None)
            continue
        xs = [cats.index(x) for x in s.x] if cats is not None else s.x
        if s.kind == "bar":
            xs2, ws = [], []
            for x, xv in zip(xs, s.x):
                h = holders.get(xv, [si])
                w = 0.8 / len(h)
                xs2.append(x + (h.index(si) - (len(h) - 1) / 2) * w)
                ws.append(w * 0.92)
            ax.bar(xs2, [0 if v is None else v for v in s.y], width=ws, color=s.color, alpha=s.opacity,
                   label=s.name if s.show_legend else None)
            if s.lo is not None:
                _errbars(ax, xs2, s)
            continue
        ys = [float("nan") if v is None else v for v in s.y]
        if s.lo is not None and s.kind in ("line", "step") and any(v is not None for v in s.lo):
            lo = [float("nan") if v is None else v for v in s.lo]
            hi = [float("nan") if v is None else v for v in s.hi]
            ax.fill_between(xs, lo, hi, color=s.color, alpha=0.15, lw=0, step="post" if s.kind == "step" else None)
        if s.kind == "line":
            ax.plot(xs, ys, color=s.color, ls=ls, lw=s.width, alpha=s.opacity, label=s.name if s.show_legend else None,
                    marker="o", ms=3)
        elif s.kind == "step":
            ax.step(xs, ys, where="post", color=s.color, ls=ls, lw=s.width, alpha=s.opacity,
                    label=s.name if s.show_legend else None)
        elif s.kind == "scatter":
            ax.scatter(xs, ys, color=s.color, s=22, alpha=s.opacity, label=s.name if s.show_legend else None,
                       zorder=3)
            if s.lo is not None:
                _errbars(ax, xs, s)
    if p.hline is not None:
        ax.axhline(p.hline, color=INK2, ls="--", lw=1)
        if p.hline_label:
            ax.text(1.0, p.hline, " " + p.hline_label, color=INK2, fontsize=7, va="bottom", ha="right",
                    transform=ax.get_yaxis_transform())
    if cats is not None:
        ax.set_xticks(range(len(cats)))
        tilt = len(cats) > 4 or max((len(str(c)) for c in cats), default=0) * len(cats) > 60
        ax.set_xticklabels(["\n".join(textwrap.wrap(str(c), 28)) for c in cats], rotation=25 if tilt else 0,
                           ha="right" if tilt else "center", fontsize=7)
    if p.xlog:
        ax.set_xscale("log")
    if p.ylim:
        ax.set_ylim(*p.ylim)
    if sum(1 for s in p.series if s.show_legend and s.kind != "heatmap") >= 2:
        ax.legend(fontsize=7, frameon=False, loc="best")


def _errbars(ax, xs, s: Series) -> None:
    for x, y, lo, hi in zip(xs, s.y, s.lo, s.hi):
        if y is None or lo is None or hi is None:
            continue
        ax.plot([x, x], [lo, hi], color=INK, lw=1)
        ax.plot([x - 0.06, x + 0.06], [lo, lo], color=INK, lw=1)
        ax.plot([x - 0.06, x + 0.06], [hi, hi], color=INK, lw=1)


def _draw_heatmap(ax, s: Series) -> None:
    import numpy as np
    z = np.array([[np.nan if v is None else v for v in row] for row in s.z], dtype=float)
    ax.grid(False)
    ax.set_facecolor("#d9d9d9")                  # unavailable / not-acquired cells read as grey, never as low values
    im = ax.imshow(z, aspect="auto", cmap="Blues", vmin=np.nanmin(z) if np.isfinite(z).any() else 0,
                   vmax=np.nanmax(z) if np.isfinite(z).any() else 1)
    ax.set_xticks(range(len(s.x)))
    ax.set_xticklabels([str(v) for v in s.x], rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(s.y)))
    ax.set_yticklabels([str(v) for v in s.y], fontsize=7)
    if s.zlabels:
        lo, hi = (np.nanmin(z), np.nanmax(z)) if np.isfinite(z).any() else (0.0, 1.0)
        for i, row in enumerate(s.zlabels):
            for j, lab in enumerate(row):
                if lab:
                    dark = np.isfinite(z[i, j]) and hi > lo and (z[i, j] - lo) / (hi - lo) > 0.6
                    ax.text(j, i, lab, ha="center", va="center", fontsize=6, color="#ffffff" if dark else INK)
    ax.figure.colorbar(im, ax=ax, fraction=0.04)


# ------------------------------------------------------------------------------------------------ plotly
_DASH_PLOTLY = {"solid": "solid", "dash": "dash", "dot": "dot", "dashdot": "dashdot", "longdash": "longdash"}


def render_plotly(spec: FigureSpec, div_id: str) -> str:
    """An HTML fragment (div + script) for a page that loads plotly.js itself; deterministic div id."""
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
    n = max(1, len(spec.panels))
    ncol = 1 if n == 1 else 2
    nrow = (n + ncol - 1) // ncol
    titles = [f"{p.title}" + ("" if p.status == STATUS_MEASURED else f"  [{p.status}]") for p in spec.panels]
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles or [spec.title], horizontal_spacing=0.09,
                        vertical_spacing=0.16 if nrow > 1 else 0.1)
    for i, p in enumerate(spec.panels):
        r, c = i // ncol + 1, i % ncol + 1
        ax_id = "" if i == 0 else str(i + 1)
        if p.empty:
            fig.add_annotation(text=f"<b>{p.status}</b><br><span style='font-size:11px'>"
                               + "<br>".join(textwrap.wrap(p.message or "", 60)) + "</span>",
                               xref=f"x{ax_id} domain", yref=f"y{ax_id} domain", x=0.5, y=0.5, showarrow=False,
                               font={"color": STATUS_COLOR.get(p.status, INK2), "size": 14})
            fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
            fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
            continue
        bar_x = [set(map(str, s.x)) for s in p.series if s.kind == "bar"]
        disjoint = len(bar_x) > 1 and sum(len(b) for b in bar_x) == len(set().union(*bar_x))
        for s in p.series:
            tr = _trace(go, s)
            if disjoint and tr and s.kind == "bar":
                tr[0].update(offsetgroup="all")
            if tr is None:
                fig.add_hline(y=s.y[0], line_dash=_DASH_PLOTLY.get(s.dash, "solid"), line_color=s.color, row=r,
                              col=c, annotation_text=s.name)
                continue
            for t in tr:
                fig.add_trace(t, row=r, col=c)
        if p.hline is not None:
            fig.add_hline(y=p.hline, line_dash="dash", line_color=INK2, row=r, col=c,
                          annotation_text=p.hline_label or "")
        fig.update_xaxes(title_text=p.xlabel, type="log" if p.xlog else None, row=r, col=c, gridcolor=GRID,
                         linecolor=AXIS)
        fig.update_yaxes(title_text=p.ylabel, row=r, col=c, gridcolor=GRID, linecolor=AXIS,
                         range=list(p.ylim) if p.ylim else None)
    fig.update_layout(height=330 * nrow + 60, margin={"l": 60, "r": 20, "t": 60, "b": 50}, barmode="group",
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font={"family": "system-ui, sans-serif",
                                                                               "size": 11, "color": INK},
                      legend={"font": {"size": 10}}, hovermode="closest")
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id=div_id,
                       config={"displaylogo": False, "responsive": True})


def _trace(go, s: Series):
    if s.kind == "hline":
        return None
    hov = s.hover
    if s.kind == "heatmap":
        return [go.Heatmap(z=s.z, x=[str(v) for v in s.x], y=[str(v) for v in s.y], colorscale="Blues",
                           text=s.zlabels, texttemplate="%{text}" if s.zlabels else None, hoverongaps=False,
                           name=s.name)]
    err = None
    if s.lo is not None and s.kind in ("bar", "scatter"):
        err = {"type": "data", "symmetric": False,
               "array": [None if (h is None or y is None) else h - y for h, y in zip(s.hi, s.y)],
               "arrayminus": [None if (lo is None or y is None) else y - lo for lo, y in zip(s.lo, s.y)],
               "color": INK, "thickness": 1}
    if s.kind == "bar":
        return [go.Bar(x=s.x, y=s.y, name=s.name, marker_color=s.color, opacity=s.opacity, error_y=err,
                       hovertext=hov, showlegend=s.show_legend)]
    line = {"color": s.color, "dash": _DASH_PLOTLY.get(s.dash, "solid"), "width": s.width}
    out = []
    if s.lo is not None and s.kind in ("line", "step") and any(v is not None for v in s.lo):
        shape = "hv" if s.kind == "step" else "linear"
        out.append(go.Scatter(x=list(s.x) + list(s.x)[::-1], y=list(s.hi) + list(s.lo)[::-1], fill="toself",
                              fillcolor=_rgba(s.color, 0.15), line={"width": 0, "shape": shape}, hoverinfo="skip",
                              showlegend=False, name=s.name + " CI"))
    if s.kind == "scatter":
        out.append(go.Scatter(x=s.x, y=s.y, mode="markers", name=s.name, marker={"color": s.color, "size": 8},
                              error_y=err, hovertext=hov, showlegend=s.show_legend, opacity=s.opacity))
    else:
        out.append(go.Scatter(x=s.x, y=s.y, mode="lines+markers" if s.kind == "line" else "lines", name=s.name,
                              line={**line, "shape": "hv" if s.kind == "step" else "linear"}, hovertext=hov,
                              showlegend=s.show_legend, opacity=s.opacity))
    return out


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"
