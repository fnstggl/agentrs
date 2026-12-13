"""Build the browsable report: report/site/ (static HTML, no JavaScript needed).

  /home/user/swm_ext/venvs/swm/bin/python swm/scripts/build_site.py

Pages: the report, the architecture spec, the CAM interface, the experiment manifest, the research ledger, figures
(with their CSV data as tables), and "memories": the exact text every ServeLearnBench run injected into its acting
agent, block by block, plus each SWM's rule changelog. Everything is read from files in the repository; nothing is
summarised or edited on the way.
"""
from __future__ import annotations

import csv
import gzip
import html
import json
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "report" / "site"

PAGES = [  # (output, title, source)
    ("index.html", "Report", ROOT / "report" / "REPORT.md"),
    ("spec.html", "Architecture spec", ROOT / "report" / "ARCHITECTURE_SPEC.md"),
    ("experiments.html", "Experiments", ROOT / "EXPERIMENTS.md"),
    ("ledger.html", "Ledger", ROOT / "LEDGER.md"),
    ("status.html", "Status", ROOT / "STATUS.md"),
    ("cam.html", "CAM interface", ROOT / "report" / "CAM_INTERFACE.md"),
]
LINKS = {"report/REPORT.md": "index.html", "REPORT.md": "index.html", "report/ARCHITECTURE_SPEC.md": "spec.html",
         "ARCHITECTURE_SPEC.md": "spec.html", "EXPERIMENTS.md": "experiments.html", "LEDGER.md": "ledger.html",
         "STATUS.md": "status.html", "report/CAM_INTERFACE.md": "cam.html", "CAM_INTERFACE.md": "cam.html"}

CSS = """
:root { --ink:#1d1d1f; --muted:#5f6368; --line:#e3e3e3; --bg:#ffffff; --panel:#f7f7f8; --accent:#1f5fbf; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#e8e8ea; --muted:#a0a3a8; --line:#34363a; --bg:#151618; --panel:#1d1f22; --accent:#7fb0ff; }
  img { background:#ffffff; border-radius:4px; }
}
* { box-sizing:border-box; }
body { margin:0; font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }
nav { position:sticky; top:0; background:var(--panel); border-bottom:1px solid var(--line); padding:10px 24px;
      display:flex; gap:18px; flex-wrap:wrap; z-index:2; }
nav a { color:var(--muted); text-decoration:none; font-size:14px; }
nav a.on { color:var(--ink); font-weight:600; }
main { max-width:1080px; margin:0 auto; padding:24px 24px 80px; }
h1 { font-size:28px; line-height:1.25; } h2 { font-size:21px; margin-top:2em; } h3 { font-size:17px; }
a { color:var(--accent); }
table { border-collapse:collapse; font-size:13.5px; margin:12px 0; display:block; overflow-x:auto; max-width:100%; }
th, td { border-bottom:1px solid var(--line); padding:5px 9px; text-align:left; vertical-align:top; }
th { background:var(--panel); font-weight:600; position:sticky; top:0; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
code { font-size:0.9em; background:var(--panel); padding:1px 4px; border-radius:3px; }
pre { background:var(--panel); padding:12px; border-radius:6px; overflow-x:auto; font-size:12.5px; line-height:1.45;
      white-space:pre-wrap; word-break:break-word; }
pre code { background:none; padding:0; }
figure { margin:24px 0; } figure img { max-width:100%; border:1px solid var(--line); }
figcaption { color:var(--muted); font-size:13px; margin-top:6px; }
details { border:1px solid var(--line); border-radius:6px; padding:6px 10px; margin:8px 0; }
summary { cursor:pointer; font-weight:600; }
.muted { color:var(--muted); font-size:13px; }
"""


def page(title: str, body: str, active: str, prefix: str = "") -> str:
    nav = " ".join(f'<a href="{prefix}{o}" class="{"on" if o == active else ""}">{html.escape(t)}</a>'
                   for o, t, src in PAGES if src.exists())
    nav += f' <a href="{prefix}figures.html" class="{"on" if active == "figures.html" else ""}">Figures</a>'
    nav += f' <a href="{prefix}memories.html" class="{"on" if active == "memories.html" else ""}">Memories</a>'
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)} · SWM study</title>"
            f"<style>{CSS}</style></head><body><nav>{nav}</nav><main>{body}</main></body></html>")


def md_to_html(text: str) -> str:
    for src, dst in LINKS.items():
        text = text.replace(f"]({src})", f"]({dst})").replace(f"`{src}`", f"[`{src}`]({dst})")
    text = re.sub(r"\]\((\.\./)?figures/", "](figures/", text)
    text = text.replace("\\$", "$")  # "\$" keeps GitHub from reading dollar amounts as math; Python-Markdown keeps it
    # Python-Markdown needs a blank line before a list that follows a paragraph line (GitHub does not)
    lines, out = text.splitlines(), []
    item = re.compile(r"^\s*([-*+]|\d+\.)\s")
    for i, line in enumerate(lines):
        if item.match(line) and i and lines[i - 1].strip() and not item.match(lines[i - 1]) \
                and not lines[i - 1].startswith((" ", "\t", "|")):
            out.append("")
        m = re.match(r"^( +)(?=([-*+]|\d+\.)\s)", line)
        out.append(" " * (2 * len(m.group(1))) + line[len(m.group(1)):] if m else line)  # 2-space nesting -> 4
    text = "\n".join(out)
    return markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"])


def csv_table(path: Path, limit: int = 200) -> str:
    rows = list(csv.reader(path.open()))
    if not rows:
        return ""
    head, body = rows[0], rows[1:limit + 1]

    def cell(v: str, tag: str) -> str:
        try:
            f = float(v)
            v = f"{f:.4g}" if abs(f) < 1e6 else v
            return f'<{tag} class="num">{html.escape(v)}</{tag}>'
        except ValueError:
            return f"<{tag}>{html.escape(v)}</{tag}>"
    out = "<table><tr>" + "".join(cell(h, "th") for h in head) + "</tr>"
    for r in body:
        out += "<tr>" + "".join(cell(v, "td") for v in r) + "</tr>"
    return out + "</table>"


def build_figures() -> str:
    src = ROOT / "figures"
    dst = SITE / "figures"
    if dst.exists():
        shutil.rmtree(dst)
    body = ["<h1>Figures</h1><p class='muted'>Generated by <code>scripts/slb_figures.py</code> from the official rows "
            "files. Each figure's data is the CSV shown under it. Only real runs are plotted.</p>"]
    if not src.exists():
        return "".join(body)
    shutil.copytree(src, dst)
    for d in sorted(p for p in dst.iterdir() if p.is_dir()):
        body.append(f"<h2 id='{d.name}'>{html.escape(d.name)}</h2>")
        for png in sorted(d.glob("*.png")):
            body.append(f"<figure><img src='figures/{d.name}/{png.name}' alt='{html.escape(png.stem)}'>"
                        f"<figcaption>{html.escape(png.stem.replace('_', ' '))}</figcaption></figure>")
            c = png.with_suffix(".csv")
            if c.exists():
                body.append(f"<details><summary>data: {c.name}</summary>{csv_table(c)}</details>")
        for c in sorted(d.glob("*.csv")):
            if not c.with_suffix(".png").exists():
                body.append(f"<details open><summary>table: {c.name}</summary>{csv_table(c)}</details>")
    return "".join(body)


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    out = []
    for line in raw.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def build_memories() -> str:
    """Index of runs with a learning log + one page per run with every block's injected memory."""
    body = ["<h1>Memories</h1><p class='muted'>For each learning run: the exact text injected into the acting agent's "
            "prompt after each block of 12 served episodes (<code>context_text</code> in "
            "<code>memory/learning_log.jsonl</code>), and for SWM runs the rule changelog. Read-only views of the "
            "files; nothing is edited.</p><table><tr><th>run</th><th>method</th><th>builder → executor</th>"
            "<th class='num'>blocks</th><th class='num'>final memory tokens</th><th>status</th></tr>"]
    (SITE / "runs").mkdir(parents=True, exist_ok=True)
    dirs = sorted((ROOT / "results" / "slb").glob("*/memory")) + sorted((ROOT / "results" / "slb_chain").glob("*/memory"))
    for mem in dirs:
        d = mem.parent
        log = [x for x in _jsonl(mem / "learning_log.jsonl") if isinstance(x.get("block"), int)]
        if not log:
            continue
        man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        status = str(summ.get("status", "running"))[:60]
        name = d.name
        body.append(f"<tr><td><a href='runs/{name}.html'>{html.escape(name)}</a></td>"
                    f"<td>{html.escape(str(man.get('method')))}</td>"
                    f"<td>{html.escape(str(man.get('learn_model')))} → {html.escape(str(man.get('exec_model')))}</td>"
                    f"<td class='num'>{len(log)}</td><td class='num'>{log[-1].get('context_tokens', '')}</td>"
                    f"<td>{html.escape(status)}</td></tr>")
        parts = [f"<h1>{html.escape(name)}</h1><p class='muted'><a href='../memories.html'>← all memories</a> · "
                 f"manifest: <code>{html.escape(json.dumps({k: man.get(k) for k in ('scenario', 'chain', 'method', 'learn_model', 'exec_model', 'git_commit')}))}</code></p>",
                 "<h2>Final memory</h2>", f"<pre>{html.escape(log[-1].get('context_text', ''))}</pre>",
                 "<h2>Every block</h2>"]
        for x in log:
            edits = x.get("edits") or []
            ed = "".join(f"<li><code>{html.escape(str(e.get('op')))}</code> {html.escape(str(e.get('id', '')))} "
                         f"{html.escape(str(e.get('text') or e.get('why') or '')[:500])}</li>" for e in edits)
            parts.append(f"<details><summary>block {x.get('block')} · {x.get('context_tokens', '?')} tokens · "
                         f"learn ${x.get('learn_cost_usd', 0) or 0:.4f}</summary>"
                         + (f"<p><b>analysis:</b> {html.escape(str(x.get('analysis', ''))[:1500])}</p>" if x.get("analysis") else "")
                         + (f"<ul>{ed}</ul>" if ed else "")
                         + f"<pre>{html.escape(x.get('context_text', ''))}</pre></details>")
        ch = _jsonl(mem / "swm" / "changelog.jsonl")
        if ch:
            parts.append(f"<h2>Rule changelog ({len(ch)} entries)</h2><table><tr><th>v</th><th>episode</th><th>op</th>"
                         "<th>id</th><th>reason</th><th>statement after</th></tr>")
            for c in ch:
                after = (c.get("after") or {}).get("statement", "") if isinstance(c.get("after"), dict) else ""
                parts.append(f"<tr><td class='num'>{c.get('v')}</td><td>{html.escape(str(c.get('episode')))}</td>"
                             f"<td>{html.escape(str(c.get('op')))}</td><td>{html.escape(str(c.get('id')))}</td>"
                             f"<td>{html.escape(str(c.get('reason'))[:120])}</td><td>{html.escape(after[:400])}</td></tr>")
            parts.append("</table>")
        (SITE / "runs" / f"{name}.html").write_text(page(name, "".join(parts), "memories.html", prefix="../"))
    body.append("</table>")
    return "".join(body)


def main() -> None:
    SITE.mkdir(parents=True, exist_ok=True)
    for out, title, src in PAGES:
        if src.exists():
            (SITE / out).write_text(page(title, md_to_html(src.read_text()), out))
    (SITE / "figures.html").write_text(page("Figures", build_figures(), "figures.html"))
    (SITE / "memories.html").write_text(page("Memories", build_memories(), "memories.html"))
    n = len(list(SITE.rglob("*.html")))
    print(f"wrote {n} pages to {SITE}")


if __name__ == "__main__":
    main()
