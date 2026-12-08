"""Page shell, CSS tokens (light/dark), and the only helpers allowed to put numbers on a page.

Rules enforced by tests/test_observatory.py:
- a measured number appears only inside <span class="n" data-p=ID>, produced by ``Ctx.num`` from a registered
  derivation (provenance written to site/provenance.json);
- a label copied from a source file (learner, stream, scope) appears inside <span class="lbl" data-src=PATH> and
  must occur verbatim in that file or its path;
- declared method constants (thresholds, interval level) appear inside <span class="k">, from ``CONSTANTS``;
- file paths and commits are links of class "src" / "commit"; charts are SVG built from site/data/<id>.json.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

from . import metrics
from .prov import DERIV, jsonable

TITLE = "CLR Observatory"

# declared constants that may appear in page text (outside measured-number spans)
CONSTANTS = {
    "95%": "two-sided Student-t interval level over seeds",
    f"{metrics.P95_MIN_TASKS}": "minimum learned tasks in a row for a p95 forgetting value",
    f"{int(metrics.COHORT_FRAC * 100)}%": "oldest-cohort fraction of tasks",
    f"{metrics.GROWTH_MIN_POINTS}": "minimum later points for a growth fit",
    f"{metrics.GROWTH_MIN_SEEDS}": "minimum seeds for a growth exponent interval",
    f"{metrics.GROWTH_MIN_R2}": "minimum per-seed log-log fit R² for a growth fit",
    f"[{metrics.GROWTH_LINEAR_BAND[0]}, {metrics.GROWTH_LINEAR_BAND[1]}]": "exponent band called linear",
    "0.02": "default regression tolerance (DIRECTIVE Part 5 §29 Level-3 worst-task threshold)",
    "20%": "late-task fraction for late plasticity",
}

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;
--axis:#c2c2c2;--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--mute:#a8a8a8;
--crit:#dc3c3d;--good:#0aac23;--warn:#fbb315;--rev:#6a4ce2;--nyl:#e2e2e2;--hatchbg:#ffffff;--hatchln:#b0b0b0;
--link:#1b64be;--planned:#6a4ce2}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--page:#0b0b0b;
--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--mute:#5c5c5c;--rev:#9887ef;--nyl:#3a3a3a;--hatchbg:#191919;
--hatchln:#5a5a5a;--link:#6aabf1;--planned:#9887ef}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;
--mute:#5c5c5c;--rev:#9887ef;--nyl:#3a3a3a;--hatchbg:#191919;--hatchln:#5a5a5a;--link:#6aabf1;--planned:#9887ef}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--link)}
header{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--border)}
header .bar{max-width:1240px;margin:0 auto;padding:8px 16px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
header .brand{font-weight:600;margin-right:8px}
header nav a{text-decoration:none;color:var(--ink2);padding:2px 0}
header nav a.on{color:var(--ink);border-bottom:2px solid var(--s1)}
header nav{display:flex;flex-wrap:wrap;gap:4px 12px;flex:1}
#theme{border:1px solid var(--border);background:var(--surface);color:var(--ink);border-radius:6px;padding:2px 8px;cursor:pointer}
main{max-width:1240px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:8px 0 4px}h2{font-size:18px;margin:28px 0 8px}h3{font-size:15px;margin:16px 0 6px}
p.lead{color:var(--ink2);max-width:900px}
.card,.panel,figure.chart{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin:12px 0}
figure.chart{margin:12px 0;overflow-x:auto}
figcaption{font-size:13px;color:var(--ink2);margin-bottom:6px}figcaption b{color:var(--ink)}
.drill{font-size:12px;color:var(--ink2);margin-top:6px;word-break:break-word}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.tile .v{font-size:24px;font-weight:600}.tile .k2{font-size:12px;color:var(--ink2)}
table{border-collapse:collapse;font-size:13px;width:100%}
.tablewrap{overflow-x:auto;background:var(--surface);border:1px solid var(--border);border-radius:8px;margin:12px 0}
th,td{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;position:sticky;top:0;background:var(--surface)}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
.n{font-variant-numeric:tabular-nums}
.nodata,.planned{border-style:dashed}
.nodata .tag{color:var(--ink2);font-weight:600}
.planned .tag{color:var(--planned);font-weight:700;letter-spacing:.02em}
.ok{color:var(--good)}.bad{color:var(--crit)}.unk{color:var(--ink2)}
.badge{display:inline-block;font-size:11px;padding:0 6px;border-radius:9px;border:1px solid var(--border);color:var(--ink2)}
.priv{color:var(--s2)}
.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,540px),1fr));gap:10px}
.grid3{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:10px}
.heatcell{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:8px}
.heatcell h4{margin:0 0 4px;font-size:12px;font-weight:600;word-break:break-word}
details summary{cursor:pointer;color:var(--ink2)}
footer{max-width:1240px;margin:24px auto;padding:0 16px 24px;color:var(--ink2);font-size:12px}
svg.viz{display:block;font:12px system-ui,-apple-system,"Segoe UI",sans-serif;height:auto;max-width:780px}
svg.viz .grid{stroke:var(--grid);stroke-width:1}svg.viz .axis{stroke:var(--axis);stroke-width:1}
svg.viz .ref{stroke:var(--ink2);stroke-width:1;stroke-dasharray:4 3}
svg.viz .tick{fill:var(--ink2);font-size:11px}svg.viz .lab{fill:var(--ink2);font-size:12px}
svg.viz .rowlab{fill:var(--ink);font-size:11px}svg.viz .dl{fill:var(--ink);font-size:11px}
svg.viz .ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
svg.viz .ln.mute{stroke:var(--mute);stroke-width:1.2;opacity:.8}
svg.viz .ln.s1{stroke:var(--s1)}svg.viz .ln.s2{stroke:var(--s2)}svg.viz .ln.s3{stroke:var(--s3)}svg.viz .ln.s4{stroke:var(--s4)}
svg.viz .band{stroke:none;opacity:.16}svg.viz .b1{fill:var(--s1)}svg.viz .b2{fill:var(--s2)}svg.viz .b3{fill:var(--s3)}svg.viz .b4{fill:var(--s4)}
svg.viz .pt.s1,svg.viz .dot.s1,svg.viz .seed.s1{fill:var(--s1)}svg.viz .pt.s2,svg.viz .seed.s2{fill:var(--s2)}
svg.viz .pt.s3,svg.viz .seed.s3{fill:var(--s3)}svg.viz .pt.s4,svg.viz .seed.s4{fill:var(--s4)}
svg.viz .dot,svg.viz .seed,svg.viz .pt{stroke:var(--surface);stroke-width:2}
svg.viz .dot.mute{fill:var(--mute)}svg.viz .seed.ink{fill:var(--ink2)}
svg.viz .ci{stroke-width:2;stroke-linecap:round}svg.viz .ci.ink{stroke:var(--ink2)}svg.viz .ci.s1{stroke:var(--s1)}
svg.viz .ci.s2{stroke:var(--s2)}svg.viz .ci.s3{stroke:var(--s3)}svg.viz .ci.s4{stroke:var(--s4)}
svg.viz .meanmark{stroke-width:2.5}svg.viz .meanmark.ink{stroke:var(--ink)}svg.viz .meanmark.s1{stroke:var(--s1)}
svg.viz .meanmark.s2{stroke:var(--s2)}svg.viz .meanmark.s3{stroke:var(--s3)}svg.viz .meanmark.s4{stroke:var(--s4)}
svg.viz .hit,svg.viz .cellhit{fill:transparent;stroke:none}svg.viz .cellhit:hover{stroke:var(--ink);stroke-width:1}
svg.viz .front{stroke-width:1.5;opacity:.6}
svg.viz .frame{fill:none;stroke:var(--axis)}
svg.viz .sw.nyl{fill:var(--nyl)}svg.viz .sw.reg{fill:var(--crit)}svg.viz .sw.rev{fill:var(--rev)}svg.viz .sw{stroke:var(--axis)}
.hatchbg{fill:var(--hatchbg)}.hatchln{stroke:var(--hatchln);stroke-width:1.5}
.only-dark{display:none}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .only-dark{display:inline}
:root:not([data-theme="light"]) .only-light{display:none}}
:root[data-theme="dark"] .only-dark{display:inline}:root[data-theme="dark"] .only-light{display:none}
@media (max-width:640px){main{padding:10px 16px}.tile .v{font-size:20px}}
"""

THEME_JS = """<script>(function(){var k='clr-obs-theme',r=document.documentElement;
try{var s=localStorage.getItem(k);if(s)r.setAttribute('data-theme',s);}catch(e){}
document.addEventListener('DOMContentLoaded',function(){var b=document.getElementById('theme');if(!b)return;
b.addEventListener('click',function(){var d=r.getAttribute('data-theme');var dark=d?d==='dark':
window.matchMedia('(prefers-color-scheme: dark)').matches;var n=dark?'light':'dark';r.setAttribute('data-theme',n);
try{localStorage.setItem(k,n);}catch(e){}});});})();</script>"""

NAV = [("index.html", "Overview"), ("retention.html", "Retention heatmaps"), ("forgetting.html", "Forgetting"),
       ("plasticity.html", "Plasticity"), ("cumulative.html", "Cumulative intelligence"),
       ("growth.html", "Parameters & memory"), ("mechanisms.html", "Mechanisms"), ("integrity.html", "Numerical integrity"),
       ("comparison.html", "Architecture comparison"), ("pareto.html", "Pareto frontiers"),
       ("experiments.html", "Experiments")]


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fmt_value(v: Any, kind: str = "auto") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if kind == "bytes":
        v = float(v)
        for unit, f in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
            if abs(v) >= f:
                return f"{v / f:.3g} {unit}"
        return f"{v:.0f} B"
    if kind == "pct":
        return f"{100 * float(v):.1f}%"
    if kind == "sci":
        return f"{float(v):.2e}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, float):
        if v == 0:
            return "0"
        if v.is_integer() and abs(v) < 1e15 and kind == "int":
            return f"{int(v):,}"
        a = abs(v)
        if a >= 1e5 or a < 1e-3:
            return f"{v:.2e}"
        return f"{v:.3g}"
    return str(v)


class Ctx:
    """Collects provenance while rendering. One Ctx per build."""

    def __init__(self, coll, out_dir: Path):
        self.coll = coll
        self.out = Path(out_dir)
        self.prov: dict = {}
        self.charts: dict = {}
        self.page_depth = 0          # 0 for site/*.html, 1 for site/exp/*.html

    # ---- paths
    def rel_root(self) -> str:
        """Relative URL from the current page to the research root."""
        site_to_root = os.path.relpath(self.coll.root, self.out)
        return ("../" * self.page_depth) + site_to_root.replace(os.sep, "/")

    def site_url(self, p: str) -> str:
        return ("../" * self.page_depth) + p

    # ---- provenance-tracked content
    def sources_for(self, args: dict) -> list:
        paths = []
        if "run" in args:
            paths.append(self.coll.run(args["run"]).src.path)
        if "exp" in args and args["exp"] in self.coll.experiments:
            paths += [s.path for s in self.coll.experiments[args["exp"]].sources()]
        for e in args.get("exps", []) or []:
            if e in self.coll.experiments:
                paths += [s.path for s in self.coll.experiments[e].sources()]
        if "path" in args:
            paths.append(args["path"])
        if args.get("all"):
            paths += list(self.coll.reg.srcs)
        seen, out = set(), []
        for p in paths:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def num(self, fn: str, fmt: str = "auto", **args) -> str:
        v = jsonable(DERIV[fn](self.coll, **args))
        text = fmt_value(v, fmt)
        key = json.dumps([fn, args, fmt], sort_keys=True, default=str)
        pid = "p" + hashlib.sha1(key.encode()).hexdigest()[:12]
        if pid not in self.prov:
            srcs = self.sources_for(args)
            self.prov[pid] = {"fn": fn, "args": args, "fmt": fmt, "value": v, "text": text,
                              "sources": srcs[:8], "n_sources": len(srcs)}
        return f'<span class="n" data-p="{pid}">{esc(text)}</span>'

    def val(self, fn: str, **args):
        """Value of a derivation for control flow (never rendered directly)."""
        return jsonable(DERIV[fn](self.coll, **args))

    def lbl(self, text: str, src_path: str) -> str:
        return f'<span class="lbl" data-src="{esc(src_path)}">{esc(text)}</span>'

    def const(self, text: str) -> str:
        if text not in CONSTANTS:
            raise KeyError(f"undeclared constant {text!r}")
        return f'<span class="k" title="{esc(CONSTANTS[text])}">{esc(text)}</span>'

    def src_link(self, path: str, text: Optional[str] = None) -> str:
        return f'<a class="src" href="{esc(self.rel_root())}/{esc(path)}">{esc(text or path)}</a>'

    def commit_link(self, src) -> str:
        if src.state == "ignored":
            return '<span class="commit bad">excluded by .gitignore (not in the repository)</span>'
        if src.state != "committed":
            return f'<span class="commit">{esc(src.state)} (no commit)</span>'
        return f'<a class="commit" href="{esc(src.commit_url)}">{esc(src.commit[:10])}</a>'

    # ---- charts
    def chart(self, chart_id: str, fn: str, render: Callable[[Any], str], title: str, desc: str = "",
              ex=None, **args) -> str:
        data = jsonable(DERIV[fn](self.coll, **args))
        srcs = self.sources_for(args)
        reg = self.coll.reg
        table = data.get("table") if isinstance(data, dict) else None
        stored = {k: v for k, v in data.items() if k != "table"} if isinstance(data, dict) else data
        rec = {"chart": chart_id, "fn": fn, "args": args, "data": stored,
               "sources": [[p, reg.srcs[p].sha256[:16], (reg.srcs[p].commit or "")[:12], reg.srcs[p].state]
                           for p in srcs if p in reg.srcs],
               "sources_columns": ["path", "sha256_prefix", "commit", "state"],
               "full_hashes": "../provenance.json (sources)"}
        if chart_id in self.charts and self.charts[chart_id]["fn"] != fn:
            raise ValueError(f"chart id collision {chart_id}")
        self.charts[chart_id] = rec
        (self.out / "data").mkdir(parents=True, exist_ok=True)
        with open(self.out / "data" / f"{chart_id}.json", "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        csv_link = ""
        if table:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(table["columns"])
            w.writerows(table["rows"])
            (self.out / "data" / f"{chart_id}.csv").write_text(buf.getvalue())
            csv_link = f' · <a class="src" href="{esc(self.site_url("data/" + chart_id + ".csv"))}">table (CSV)</a>'
        svg = render(data)
        return (f'<figure class="chart" id="{esc(chart_id)}"><figcaption><b>{esc(title)}</b>'
                f'{(" — " + desc) if desc else ""}</figcaption>{svg}'
                f'<div class="drill">{self.drill(srcs, ex, [self.coll.experiments[x] for x in args.get("exps", []) or []])} · data: '
                f'<a class="src" href="{esc(self.site_url("data/" + chart_id + ".json"))}">JSON with provenance</a>'
                f'{csv_link}</div></figure>')

    def drill(self, srcs: list, exp=None, exps=None) -> str:  # exp: Experiment object; exps: list of them
        reg = self.coll.reg
        if not srcs:
            return "source: none"
        first = srcs[0]
        more = len(srcs) - 1
        parts = [f"source: {self.src_link(first)}"]
        if more:
            if exp is not None:
                parts[-1] += (f' (+ <a href="{esc(self.site_url("exp/" + exp.slug + ".html"))}#sources">'
                              f'all {self.num("n_sources_exp", exp=exp.id)} source files</a>)')
            else:
                parts[-1] += " (+ further files listed in the data JSON)"
        if exp is not None:
            if exp.manifest:
                parts.append(f"manifest: {self.src_link(exp.manifest)}")
            else:
                parts.append("manifest: none registered (legacy)" +
                             (f"; team report {self.src_link(exp.report)}" if exp.report else ""))
            if exp.code_rev:
                parts.append(f'recorded code revision: <span class="commit">{esc(exp.code_rev)}</span>')
        elif exps:
            links = []
            for e in exps:
                if e.manifest:
                    links.append(f"{self.src_link(e.manifest)}")
                elif e.report:
                    links.append(f"{self.src_link(e.report)} (team report)")
            seen = []
            for l in links:
                if l not in seen:
                    seen.append(l)
            parts.append("manifest: " + (", ".join(seen) if seen else "none registered (legacy)") +
                         " — per artefact group on the experiment pages")
        commits = []
        for p in srcs:
            s = reg.srcs.get(p)
            if s and s.commit and s.state == "committed" and s.commit not in [c.commit for c in commits]:
                commits.append(s)
        unc = sum(1 for p in srcs if p in reg.srcs and reg.srcs[p].state != "committed")
        cl = ", ".join(self.commit_link(s) for s in commits[:4])
        if len(commits) > 4:
            cl += " …"
        ign = sum(1 for p in srcs if p in reg.srcs and reg.srcs[p].state == "ignored")
        note = ""
        if ign:
            note = ' <span class="bad">(source files excluded by .gitignore: not in the repository)</span>'
        elif unc:
            note = " (+ uncommitted working-tree files)"
        parts.append(f"commit: {cl or 'none'}" + note)
        return " · ".join(parts)

    # ---- panels
    def nodata(self, title: str, filler: str, why: str = "") -> str:
        return (f'<section class="panel nodata"><h3>{esc(title)}</h3><p><span class="tag">no data yet</span> — '
                f'will be filled by: {filler}.{(" " + why) if why else ""}</p></section>')

    def planned(self, title: str, filler: str) -> str:
        return (f'<section class="panel planned"><h3>{esc(title)}</h3><p><span class="tag">PLANNED — no data</span>'
                f' — {filler}</p></section>')


def page(ctx: Ctx, fname: str, title: str, body: str, build_meta: str, h1_html: Optional[str] = None) -> str:
    pre = "../" * ctx.page_depth
    nav = "".join(f'<a href="{pre}{f}"{" class=on" if f == fname else ""}>{esc(t)}</a>' for f, t in NAV)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)} · {TITLE}</title>'
            f'<style>{CSS}</style>{THEME_JS}</head><body>'
            f'<header><div class="bar"><span class="brand">{TITLE}</span><nav>{nav}</nav>'
            f'<button id="theme" type="button" aria-label="toggle light or dark theme">theme</button></div></header>'
            f'<main><h1>{h1_html or esc(title)}</h1>{body}</main><footer class="meta">{build_meta}</footer></body></html>')
