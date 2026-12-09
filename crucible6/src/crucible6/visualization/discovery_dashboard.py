"""The Observatory dashboard page (directive 26.3, Part III section 23): one self-contained HTML document.

Views: Overview, Architecture comparison (x-axis: experience / wall-clock / CPU-hours; filters: experiment, world
family, learner seed, architecture version, discovery level, metric), Discovery timeline (verified vs candidates),
Continual learning, Architecture introspection (recorded learner outputs only), Benchmark figures G01-G15, Historical
evidence, Replays and inspector, Data integrity.

Rendering: every interactive chart uses Plotly when plotly.js is available (the page's plotly_src, or inlined in a
standalone export); without it each figure falls back to its static SVG and the interactive views say so. All data
the page shows is embedded as JSON derived from the records; the page computes nothing that is not in them.
"""
from __future__ import annotations

import html
import json

from ..telemetry.schema import REFERENCE_FAMILIES
from .figspec import CAPTION_KEYS, STATUS_COLOR, FigureSpec
from .figures import coverage, dedup_events, depth_of, display_metric, in_discovery_protocol, verified_for

E = html.escape
NM = "NOT MEASURED"


def _fmt(v, nd=1):
    if v is None:
        return f'<span class="nm">{NM}</span>'
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return E(str(v))


def _hours(sec):
    return None if sec is None else sec / 3600.0


def overview_rows(D) -> list:
    rows = []
    for r in D.runs:
        if r.header is None:
            continue
        c = r.latest_counters()
        dx = in_discovery_protocol(D, r)                    # discovery counts are measured only for such runs
        ver = verified_for(D, r)
        ev = dedup_events(ver)
        depth = max(depth_of(ver).values(), default=0) if ver else 0
        cands = [x for x in D.open_candidates if x.get("learner_id") == r.run_id]
        T = c.get("agent_environment_transitions")
        fails = r.by_type("failure")
        pred = [e for e in r.by_type("evaluation") if e["kind"] == "prediction"]
        transfer = [e for e in r.by_type("evaluation") if e["kind"] == "transfer"]
        retention = [e for e in r.by_type("evaluation") if e["kind"] == "retention"]
        a = r.header["architecture"]
        rows.append({
            "run_id": r.run_id, "experiment": r.experiment_id, "architecture": f"{a['name']} ({a['family']}) v{a['version']}",
            "reference": a["family"] in REFERENCE_FAMILIES, "commit": (a.get("commit") or r.header["source"]["commit"]),
            "source_commit": r.header["source"]["commit"], "dirty": r.header["source"].get("worktree_dirty"),
            "status": r.status, "last_record": r.records[-1]["emitted_at"] if r.records else None,
            "phase": r.header["phase"], "condition": r.header["condition"],
            "seed": r.header.get("learner_seed"), "world_family": r.header["world_distribution"]["family"],
            "elapsed_h": _hours(c.get("wall_clock_seconds")), "transitions": T,
            "verified": len(ev) if dx else None, "candidates": len(cands) if dx else None,
            "depth": depth if dx else None, "rate_per_1M": (len(ev) / (T / 1e6)) if (T and dx) else None,
            "cpu_h": _hours(c.get("cpu_seconds")), "gpu_h": _hours(c.get("gpu_seconds")),
            "retained": (len({e.get('capability_id') for e in retention}) if retention else None),
            "pred_acc": (next((v for k, v in pred[-1]["metrics"].items() if isinstance(v, (int, float))), None)
                         if pred else None),
            "transfer": (transfer[-1]["metrics"].get("acquisition_transitions") if transfer else None),
            "recent_failures": [f"{f['kind']}: {f['message'][:80]}" for f in fails[-3:]],
            "chain_ok": r.ok, "issues": len(r.chain_errors) + len(r.invalid_lines) + len(r.torn_lines)})
    return rows


def run_attrs(D) -> dict:
    """{run_id: filter attributes}: experiment, architecture family, version, world family, seed, planned budget,
    verified discovery levels, learning condition, phase (directive section 17 filters)."""
    out = {}
    for r in D.runs:
        if r.header is None:
            continue
        a = r.header["architecture"]
        b = (r.header.get("budget") or {}).get("agent_environment_transitions")
        out[r.run_id] = {"experiment": r.experiment_id, "family": a["family"], "version": f"{a['name']}@{a['version']}",
                         "world_family": r.header["world_distribution"]["family"],
                         "seed": str(r.header.get("learner_seed")), "budget": f"{b:,}" if isinstance(b, int) else
                         "NOT RECORDED", "levels": sorted({x.get("discovery_level") for x in verified_for(D, r)}
                                                         - {None}),
                         "condition": r.header["condition"], "phase": r.header["phase"], "status": r.status}
    return out


def comparison_series(D) -> list:
    out = []
    for r in D.runs:
        if r.header is None:
            continue
        ck = {c["checkpoint_id"]: c["counters"] for c in r.by_type("checkpoint")}
        levels = sorted({x.get("discovery_level") for x in verified_for(D, r)} - {None})
        by_metric = {}
        for e in r.by_type("evaluation"):
            cnt = ck.get(e.get("checkpoint_id")) or {}
            for m, v in e["metrics"].items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not display_metric(m):
                    continue
                by_metric.setdefault((e["kind"], m), []).append(
                    {"x_exp": e.get("at_agent_environment_transitions"), "x_wall": cnt.get("wall_clock_seconds"),
                     "x_cpu": _hours(cnt.get("cpu_seconds")), "y": v})
        a = r.header["architecture"]
        for (kind, m), pts in by_metric.items():
            out.append({"source": "telemetry", "experiment": r.experiment_id, "run_id": r.run_id,
                        "arch": a["name"], "arch_version": f"{a['name']}@{a['version']}", "family": a["family"],
                        "condition": r.header["condition"], "seed": r.header.get("learner_seed"),
                        "world_family": r.header["world_distribution"]["family"], "phase": r.header["phase"],
                        "levels": levels, "metric": f"{kind}:{m}", "points": pts, "status": r.status})
    for h in D.historical:
        if h.get("id") != "L1-V-phaseA" or "error" in h:
            continue
        for run in h["runs"]:
            for m in ("ep_len", "ep_chem_net"):
                out.append({"source": "HISTORICAL", "experiment": h["experiment_id"], "run_id": run["run"],
                            "arch": "ppo_rnn", "arch_version": "ppo_rnn@L1-V-phaseA", "family": "ppo_rnn",
                            "condition": f"priced_intake ent {run['ent_coef']}", "seed": run["seed"],
                            "world_family": "level-0 pilot validation pool", "phase": "historical (development)",
                            "levels": [], "metric": f"competence:{m}",
                            "points": [{"x_exp": p["agent_steps"], "x_wall": None, "x_cpu": None, "y": p[m]}
                                       for p in run["points"]]})
    return out


def introspection_series(D) -> list:
    out = []
    for r in D.runs:
        pts = {}
        for a in r.by_type("accounting"):
            x = a["counters"].get("agent_environment_transitions")
            for m, v in (a.get("metrics") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    pts.setdefault(m, []).append([x, v])
        for m, p in sorted(pts.items()):
            out.append({"run_id": r.run_id, "metric": m, "points": p})
    return out


def timeline(D) -> dict:
    ver = sorted(D.verified_discoveries, key=lambda x: (x.get("total_training_transitions") or 0,
                                                         x.get("discovery_id")))
    cand = sorted(D.open_candidates, key=lambda x: (x.get("first_observed_transition") or 0,
                                                    x.get("discovery_id")))
    return {"verified": ver, "candidates": cand, "verified_present": D.verified.present,
            "candidate_present": D.candidates.present, "excluded": len(D.excluded_records),
            "invalid": D.verified.invalid + D.candidates.invalid}


CSS = """
:root{color-scheme:light;--bg:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;--line:#e7e7e7;--axis:#c2c2c2;
--accent:#257de0;--hist:#6a4ce2;--warn:#fbb315;--crit:#dc3c3d;--good:#0aac23;--priv:#dc3c3d;--learn:#0aac23}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0b0b0b;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:#303030;--axis:#474747;--accent:#338ced;--hist:#9887ef}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030;
--axis:#474747;--accent:#338ced;--hist:#9887ef}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,
"Segoe UI",sans-serif}header{padding:16px 16px 8px;max-width:1280px;margin:auto}h1{font-size:20px;margin:0 0 4px}
h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:14px;margin:14px 0 6px}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:5}
nav div{max-width:1280px;margin:auto;padding:6px 16px;display:flex;flex-wrap:wrap;gap:4px 14px}
nav a{color:var(--accent);text-decoration:none;font-size:13px}main{max-width:1280px;margin:auto;padding:0 16px 48px}
.meta{color:var(--ink2);font-size:12px}.tiles{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:150px}
.tile b{display:block;font-size:22px}.tile span{color:var(--ink2);font-size:12px}
.banner{border-left:4px solid var(--crit);background:var(--surface);padding:8px 12px;margin:8px 0;border-radius:4px}
table{border-collapse:collapse;width:100%;background:var(--surface);font-size:12.5px}
th,td{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}th{color:var(--ink2);font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}
.nm{color:var(--ink2);font-weight:600;font-size:11px;letter-spacing:.02em}
.badge{display:inline-block;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:600;color:#fff}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px;margin:10px 0}
.card.hist{border-left:4px solid var(--hist)}.fig{background:var(--surface);border:1px solid var(--line);
border-radius:8px;padding:10px;margin:14px 0}.fig img{max-width:100%;height:auto}.cap{font-size:12px;color:var(--ink2)}
.cap dt{font-weight:600;display:inline}.cap dd{display:inline;margin:0 8px 0 4px}
.controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:8px 0}
.controls label{font-size:12px;color:var(--ink2)}select{font:inherit;font-size:12px}
.empty{padding:14px;border:1px dashed var(--axis);border-radius:8px;color:var(--ink2);background:var(--surface)}
.cand{border-left:4px solid var(--warn)}.verified{border-left:4px solid var(--good)}
details>summary{cursor:pointer;color:var(--accent)}code{font-size:12px}
@media (max-width:640px){.tile{min-width:44%}}
"""

JS = r"""
(function(){
const DATA=JSON.parse(document.getElementById('obs-data').textContent);
const COLORS=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'];
const hasPlotly=()=>typeof window.Plotly!=='undefined';
document.querySelectorAll('.fig').forEach(f=>{const i=f.querySelector('.interactive'),s=f.querySelector('.static');
 if(hasPlotly()&&i){i.style.display='block';if(s)s.style.display='none';}else if(i){i.style.display='none';}});
function uniq(a){return [...new Set(a)].filter(x=>x!==null&&x!==undefined).sort();}
function opt(sel,vals,all){if(!sel)return;sel.innerHTML=(all?'<option value="*">all</option>':'')+vals.map(v=>`<option>${String(v).replace(/[<>&"]/g,'')}</option>`).join('');}
// ---------------------------------------------------------------- global filters (section 17)
const RUNS=DATA.runs, S=DATA.comparison, I=DATA.introspection;
const DIMS=['experiment','family','version','world_family','seed','budget','level','condition'];
const G={};DIMS.forEach(d=>G[d]=document.getElementById('gf-'+d));
const hist=s=>({experiment:s.experiment,family:s.family,version:s.arch_version,world_family:s.world_family,
 seed:String(s.seed),budget:'HISTORICAL',levels:[],condition:s.condition});
const attrsOf=s=>s.source==='HISTORICAL'?hist(s):(RUNS[s.run_id]||null);
const allAttrs=Object.values(RUNS).concat(S.filter(s=>s.source==='HISTORICAL').map(hist));
DIMS.forEach(d=>{if(d==='level')opt(G[d],['D1','D2','D3','D4','D5'],true);else opt(G[d],uniq(allAttrs.map(a=>a[d])),true);});
function pass(a){if(!a)return false;for(const d of DIMS){const v=G[d]?G[d].value:'*';if(v==='*')continue;
 if(d==='level'){if(!(a.levels||[]).includes(v))return false;}else if(String(a[d])!==v)return false;}return true;}
function active(){return DIMS.filter(d=>G[d]&&G[d].value!=='*').map(d=>d+'='+G[d].value);}
function applyTables(){
 let shown=0,total=0;
 document.querySelectorAll('tr[data-run]').forEach(tr=>{total++;const ok=pass(RUNS[tr.dataset.run]);tr.style.display=ok?'':'none';if(ok)shown++;});
 document.querySelectorAll('tr[data-cov]').forEach(tr=>{const e=G.experiment.value,f=G.family.value;
  const ok=(e==='*'||tr.dataset.exp===e||tr.dataset.exp==='')&&(f==='*'||tr.dataset.family===f);tr.style.display=ok?'':'none';});
 document.querySelectorAll('[data-disc-run]').forEach(el=>{const a=RUNS[el.dataset.discRun];const lv=G.level.value;
  const base=a?pass(Object.assign({},a,{levels:[el.dataset.level]})):active().length===0;
  el.style.display=(base&&(lv==='*'||el.dataset.level===lv))?'':'none';});
 const n=document.getElementById('gf-note');if(n)n.textContent=active().length?`Filters: ${active().join(', ')}. Runs shown: ${shown} of ${total}.`:`No filter: all ${total} run(s) shown.`;
}
// ---------------------------------------------------------------- comparison
const box=document.getElementById('cmp-plot'), note=document.getElementById('cmp-note');
const f={met:document.getElementById('f-met'),x:document.getElementById('f-x'),hist:document.getElementById('f-hist')};
function drawCmp(){
 if(S.length===0){box.innerHTML='<div class="empty">No evaluation series exist (NOT MEASURED).</div>';return;}
 const xk=f.x.value;let miss=0;const tr=[];const exps=new Set();
 S.filter(s=>pass(attrsOf(s))&&s.metric===f.met.value&&(f.hist.checked||s.source!=='HISTORICAL')).forEach(s=>{
  const p=s.points.filter(q=>q[xk]!==null&&q[xk]!==undefined);if(!p.length){miss++;return;}exps.add(s.experiment);
  tr.push({x:p.map(q=>q[xk]),y:p.map(q=>q.y),mode:'lines+markers',name:(s.source==='HISTORICAL'?'HISTORICAL ':'')+s.arch+' '+s.condition+' s'+s.seed,
   line:{dash:s.source==='HISTORICAL'?'dot':'solid'},hovertext:p.map(()=>s.run_id+' | '+s.experiment+(s.status?' | '+s.status:''))});});
 let msg=`${tr.length} series shown.`;if(miss)msg+=` ${miss} series have no ${f.x.selectedOptions[0].text} values (NOT MEASURED) and are not drawn.`;
 if(exps.size>1)msg+=` WARNING: ${exps.size} different experiments are overlaid; they may differ in worlds, budgets and protocol. Filter by experiment for a scientific comparison.`;
 note.textContent=msg;
 if(!hasPlotly()){box.innerHTML='<div class="empty">plotly.js is not loaded: the interactive comparison needs it (open through the Observatory server or the interactive standalone export). The data is in benchmark_curves.csv.</div>';return;}
 Plotly.react(box,tr,{height:420,margin:{l:60,r:20,t:20,b:50},xaxis:{title:f.x.selectedOptions[0].text,type:(xk==='x_exp'&&tr.every(t=>t.x.every(v=>v>0)))?'log':'linear'},colorway:COLORS,
  yaxis:{title:f.met.value},legend:{font:{size:10}},paper_bgcolor:'rgba(0,0,0,0)'},{displaylogo:false,responsive:true});}
if(S.length){opt(f.met,uniq(S.map(s=>s.metric)),false);[f.met,f.x,f.hist].forEach(el=>el.addEventListener('change',drawCmp));}
// ---------------------------------------------------------------- introspection
const ib=document.getElementById('intro-plot'), isel=document.getElementById('i-met');
function drawIntro(){if(I.length===0){ib.innerHTML='<div class="empty">NOT MEASURED: no learner has recorded training or introspection metrics in telemetry yet.</div>';isel.style.display='none';return;}
 if(!hasPlotly()){ib.innerHTML='<div class="empty">plotly.js not loaded.</div>';return;}
 Plotly.react(ib,I.filter(s=>s.metric===isel.value&&pass(RUNS[s.run_id])).map(s=>({x:s.points.map(p=>p[0]),y:s.points.map(p=>p[1]),mode:'lines',name:s.run_id})),
 {height:360,colorway:COLORS,margin:{l:60,r:20,t:20,b:50},xaxis:{title:'agent-environment transitions'},yaxis:{title:isel.value},paper_bgcolor:'rgba(0,0,0,0)'},{displaylogo:false});}
if(I.length){opt(isel,uniq(I.map(s=>s.metric)),false);isel.addEventListener('change',drawIntro);}
function all(){applyTables();drawCmp();drawIntro();}
DIMS.forEach(d=>G[d]&&G[d].addEventListener('change',all));
const rs=document.getElementById('gf-reset');if(rs)rs.addEventListener('click',()=>{DIMS.forEach(d=>{if(G[d])G[d].value='*';});all();});
all();
})();
"""


def _badge(status: str) -> str:
    col = STATUS_COLOR.get(status, "#666666")
    ink = "#0b0b0b" if status == "IN PROGRESS" else "#ffffff"
    return f'<span class="badge" style="background:{col};color:{ink}">{E(status)}</span>'


def _caption_html(spec: FigureSpec) -> str:
    items = "".join(f"<dt>{E(k)}:</dt><dd>{E(str(spec.caption.get(k))) if spec.caption.get(k) not in (None, '') else NM}"
                    f"</dd>" for k in CAPTION_KEYS)
    notes = "".join(f"<p>{E(n)}</p>" for n in spec.notes)
    return f'<dl class="cap">{items}</dl>{notes}'


def figure_block(spec: FigureSpec, fragment: str | None, files: dict, id_prefix: str = "") -> str:
    links = " | ".join(f'<a href="{E(p)}">{E(k.upper())}</a>' for k, p in sorted(files.items()))
    static = files.get("svg") or files.get("png")
    img = f'<img class="static" src="{E(static)}" alt="{E(spec.gid)} {E(spec.title)} ({E(spec.status)})" ' \
          f'loading="lazy">' if static else ""
    inter = f'<div class="interactive" style="display:none">{fragment}</div>' if fragment else ""
    return (f'<div class="fig" id="{E(id_prefix + spec.gid)}"><h3>{E(spec.gid)} {E(spec.title)} {_badge(spec.status)}</h3>'
            f'{inter}{img}{_caption_html(spec)}<div class="meta">Files: {links}</div></div>')


def _empty(msg: str) -> str:
    return f'<div class="empty">{msg}</div>'


def historical_cards(D) -> str:
    out = []
    for h in D.historical:
        if "error" in h:
            out.append(f'<div class="card hist"><b>HISTORICAL import error</b>: {E(h.get("id", "?"))} '
                       f'{E(h["error"])}</div>')
            continue
        ev = h.get("evidence", {})
        nver = sum(1 for v in ev.values() if v.get("verified"))
        nlist = sum(1 for v in ev.values() if v.get("verified") is not None)
        bad = [k for k, v in ev.items() if v.get("verified") is False]
        arms = ""
        if h.get("arms"):
            arms = "<div class='scroll'><table><tr><th>arm</th><th>description</th><th>ep_net_chem mean [95% CI]</th>" \
                   "<th>seeds x worlds</th><th>ep_len</th></tr>" + "".join(
                       f"<tr><td>{E(a)}</td><td>{E(v['description'])}</td><td class='num'>{v['mean']:.2f} "
                       f"[{v['lo']:.2f}, {v['hi']:.2f}]</td><td class='num'>{v['n_seeds']} x {v['n_worlds']}</td>"
                       f"<td class='num'>{v['ep_len_mean']:.1f}</td></tr>" for a, v in h["arms"].items()) + "</table></div>"
        tests = ""
        if h.get("tests"):
            tests = "<p>Registered tests: " + "; ".join(
                f"{E(t['name'])}: delta {t['delta']:.2f}, CI95 [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}], margin "
                f"{t['margin']}, {'pass' if t['pass'] else 'FAIL'}" for t in h["tests"]) + "</p>"
        cls = f"<p><b>Recorded classification:</b> {E(h['classification'])}</p>" if h.get("classification") else ""
        acc = h.get("acceptance")
        if acc:
            cls += (f"<p><b>ACCEPTANCE_MANIFEST {E(acc['requirement'])}:</b> {E(str(acc.get('status')))}"
                    + (f" <span class='meta'>{E(str(acc['scope_note'])[:400])}</span>" if acc.get("scope_note") else "")
                    + "</p>")
        match = ""
        if "recomputed_matches_decision" in h:
            match = ("<p>Arm means recomputed from the committed per-(seed, world) arrays "
                     + ("match the scorer's decision.json." if h["recomputed_matches_decision"]
                        else "<b>DO NOT match</b> the scorer's decision.json.") + "</p>")
        out.append(
            f'<div class="card hist" id="hist-{E(h["id"])}"><span class="badge" style="background:#6a4ce2">HISTORICAL'
            f'</span> <b>{E(h["title"])}</b><div class="meta">{E(h["experiment_id"])} | {E(h["original_phase"])} | '
            f'verdict <b>{E(h["verdict"])}</b> | {E(h.get("registry_status", ""))} | DECISION_LOG '
            f'{E(", ".join(h.get("decision_log", [])))}</div><p>{E(h.get("reading", ""))}</p>'
            f'<p><b>What this is not:</b> {E(h.get("not_a_discovery", ""))}</p>{cls}{tests}{arms}{match}'
            f'<details><summary>Evidence files ({len(ev)} read; {nver}/{nlist} listed files verified against their '
            f'SHA256SUMS{"; MISMATCH: " + E(", ".join(bad)) if bad else ""})</summary><ul>'
            + "".join(f"<li><code>{E(k)}</code> sha256 {E((v.get('sha256') or 'n/a')[:16])}..."
                      f"{' (verified)' if v.get('verified') else ''}</li>" for k, v in sorted(ev.items()))
            + "</ul></details></div>")
    return "".join(out) or _empty("No historical evidence imported.")


def _overview_html(D, rows) -> str:
    if not rows:
        return _empty("No run has emitted a run record yet. Every field of this view "
                      "(architecture, commit, status, runtime, transitions, verified discoveries, deepest chain, "
                      "retained capabilities, compute) is therefore NOT MEASURED. Historical results are listed "
                      "under <a href='#historical'>Historical evidence</a>.")
    head = ("<tr><th>run</th><th>experiment</th><th>architecture</th><th>commit</th><th>status</th><th>phase</th>"
            "<th>env family</th><th>elapsed h</th><th>transitions</th><th>verified</th><th>candidates</th>"
            "<th>rate /1M</th><th>deepest chain</th><th>retained</th><th>pred. acc.</th><th>transfer</th>"
            "<th>CPU-h</th><th>GPU-h</th><th>recent failures</th><th>telemetry</th></tr>")
    body = []
    for r in rows:
        st = r["status"]
        body.append(
            f"<tr data-run='{E(r['run_id'])}'><td>{E(r['run_id'])}{' (reference controller)' if r['reference'] else ''}</td>"
            f"<td>{E(r['experiment'] or '')}</td><td>{E(r['architecture'])}</td>"
            f"<td><code>{E((r['commit'] or '')[:10])}</code>{' dirty' if r['dirty'] else ''}</td><td>{_badge(st)}"
            f"{'<div class=meta>last record ' + E(str(r['last_record'])) + '</div>' if st == 'IN PROGRESS' else ''}</td>"
            f"<td>{E(r['phase'])}</td><td>{E(r['world_family'])}</td><td class='num'>{_fmt(r['elapsed_h'], 2)}</td>"
            f"<td class='num'>{_fmt(r['transitions'])}</td><td class='num'>{_fmt(r['verified'])}</td>"
            f"<td class='num'>{_fmt(r['candidates'])}</td><td class='num'>{_fmt(r['rate_per_1M'], 3)}</td>"
            f"<td class='num'>{_fmt(r['depth'])}</td><td class='num'>{_fmt(r['retained'])}</td>"
            f"<td class='num'>{_fmt(r['pred_acc'], 3)}</td><td class='num'>{_fmt(r['transfer'])}</td>"
            f"<td class='num'>{_fmt(r['cpu_h'], 2)}</td><td class='num'>{_fmt(r['gpu_h'], 2)}</td>"
            f"<td>{E('; '.join(r['recent_failures'])) or 'none recorded'}</td>"
            f"<td>{'chain ok' if r['chain_ok'] else '<b>' + str(r['issues']) + ' issue(s)</b>'}</td></tr>")
    return f"<div class='scroll'><table>{head}{''.join(body)}</table></div>"


def _coverage_html(D) -> str:
    rows = coverage(D)
    head = ("<tr><th>experiment</th><th>architecture</th><th>conditions</th><th>runs</th><th>seeds</th>"
            "<th>planned budget</th><th>completed transitions</th><th>status</th><th>evaluations</th>"
            "<th>verified discoveries</th></tr>")
    body = []
    for c in rows:
        done = (_fmt(c["completed_min"]) + ("" if c["completed_max"] == c["completed_min"] else
                                            " - " + _fmt(c["completed_max"]))) if c["measured"] else _fmt(None)
        body.append(f"<tr data-cov='1' data-exp='{E(c['experiment'] or '')}' data-family='{E(c['family'])}'>"
                    f"<td>{E(c['experiment'] or '-')}</td><td>{E(c['architecture'])}</td>"
                    f"<td>{E(c['conditions'] or '-')}</td><td class='num'>{c['runs']}</td>"
                    f"<td class='num'>{c['seeds']}</td><td class='num'>{_fmt(c['planned_budget'])}</td>"
                    f"<td class='num'>{done}</td><td>{_badge('IN PROGRESS') + ' ' if c['in_progress'] else ''}"
                    f"{E(c['status'])}</td><td class='num'>{c['evaluations']}</td>"
                    f"<td class='num'>{_fmt(c['verified_discoveries'])}</td></tr>")
    return ("<h3>Architecture coverage</h3><p class='meta'>Every architecture the directive compares; one without a "
            "run record is NOT MEASURED. Completed transitions and status show how far each comparison has got. "
            "Verified discoveries are NOT MEASURED for runs outside the D0-D5 discovery protocol.</p>"
            f"<div class='scroll'><table>{head}{''.join(body)}</table></div>")


def _timeline_html(t: dict, rx: dict | None = None) -> str:
    rx = rx or {}

    def links(x):
        r = (rx.get("discoveries") or {}).get(x["discovery_id"])
        if not r:
            return ""
        h = E(r["href"])
        lab = lambda k, txt: (f"<a href='{h}#{k}'>{txt}</a>" if r.get(k) else  # noqa: E731
                              f"<a href='{h}#{k}'>{txt}</a> <span class='nm'>(record NOT FOUND)</span>")
        return (f"<p>Replay and evidence: {lab('observed', 'observed event')} | {lab('reproduction', 'reproduction')}"
                f" | {lab('verification', 'verification evidence')}</p>")

    def entry(x, cls):
        fields = ["discovery_level", "learner_id", "mechanism_fingerprint", "first_observed_transition",
                  "first_verified_checkpoint", "verification_interval", "total_training_transitions",
                  "prediction_accuracy", "intervention_score", "generalization_score", "functional_utility",
                  "retention_score", "parent_discovery_ids", "evidence_paths", "verification_status"]
        cells = "".join(f"<tr><th>{E(k)}</th><td>{_fmt(x.get(k)) if not isinstance(x.get(k), (list, dict)) else E(json.dumps(x.get(k)))}"
                        f"</td></tr>" for k in fields)
        ext = x.get("extension") if isinstance(x.get("extension"), dict) else {}
        desc = x.get("description") or x.get("mechanism_description") or ext.get("notes") or ""
        if ext.get("development"):
            desc = "[development] " + desc
        return (f"<div class='card {cls}' data-disc-run='{E(str(x.get('learner_id')))}' "
                f"data-level='{E(str(x.get('discovery_level')))}'><b>{E(x['discovery_id'])}</b> {E(desc)}"
                f"{links(x) if cls == 'verified' else ''}<div class='scroll'><table>{cells}</table></div></div>")
    ver = "".join(entry(x, "verified") for x in t["verified"]) or _empty(
        "<b>0 verified discoveries.</b> " + ("The WS-DX verified registry holds no verified D1-D5 record."
                                             if t["verified_present"] else "No WS-DX verified registry exists yet."))
    cand = "".join(entry(x, "cand") for x in t["candidates"]) or _empty(
        "0 candidates. " + ("The candidate registry is empty." if t["candidate_present"]
                            else "No WS-DX candidate registry exists yet."))
    inv = f"<p class='banner'>{len(t['invalid'])} unreadable registry line(s) skipped.</p>" if t["invalid"] else ""
    if t.get("excluded"):
        inv += (f"<p class='meta'>{t['excluded']} registry record(s) from calibration / smoke registries or calibration "
                "references are excluded from every count.</p>")
    return (f"{inv}<h3>Verified discoveries (independently verified, D1-D5)</h3>{ver}"
            f"<h3>Candidates (NOT discoveries until verified)</h3>{cand}")


def _replays_html(D, replay_links: list, rx: dict | None = None) -> str:
    rx = rx or {}
    disc = rx.get("discoveries") or {}
    nver = len(D.verified_discoveries)
    if disc:
        dl = "".join(f"<li><a href='{E(v['href'])}'>{E(k)}</a> <span class='meta'>observed event "
                     f"{'replayed' if v.get('observed') else 'record NOT FOUND'}; reproduction "
                     f"{'replayed' if v.get('reproduction') else 'record NOT FOUND'}; verification evidence "
                     f"{'recorded' if v.get('verification') else 'NOT RECORDED'}</span></li>"
                     for k, v in sorted(disc.items()))
        dhtml = f"<h3>Verified discoveries ({nver})</h3><ul>{dl}</ul>"
    else:
        dhtml = (f"<h3>Verified discoveries ({nver})</h3><p>Replays of significant discoveries: <b>none</b> "
                 f"({nver} verified discoveries).</p>")
    fl = rx.get("failures") or []

    def fitem(f):
        if f["href"]:
            return f"<li><a href='{E(f['href'])}'>{E(f['title'])}</a></li>"
        return f"<li>{E(f['title'])} <span class='nm'>(no trajectory record to replay)</span></li>"
    fhtml = "<h3>Representative failures</h3>" + (
        "<ul>" + "".join(fitem(f) for f in fl) + "</ul>" if fl else
        _empty("No discovery-protocol run has ended without a verified discovery yet, so no representative failure "
               "exists. (Runs outside the discovery protocol are not failures of discovery.)"))
    cl = rx.get("comparisons") or []
    chtml = "<h3>CAM vs baselines on equivalent worlds (side by side)</h3>" + (
        "<ul>" + "".join(f"<li><a href='{E(c['href'])}'>{E(c['title'])}</a></li>" for c in cl) + "</ul>" if cl else
        _empty("NOT AVAILABLE: no CAM trajectory record and baseline trajectory record on the same world set "
               f"(content hash) exist yet ({rx.get('trajectories', 0)} trajectory record(s) found)."))
    items = "".join(f"<li><a href='{E(x['href'])}'>{E(x['title'])}</a> <span class='meta'>{E(x.get('label', ''))}"
                    f"</span></li>" for x in replay_links)
    other = ("<h3>World inspector and other replays</h3>" + (f"<ul>{items}</ul>" if items else _empty(
        "No replay or inspector files were found in this report's replays/ directory.")))
    return dhtml + fhtml + chtml + other


def _engineering_html(E, efigs: list, fragments: dict, fig_files: dict) -> str:
    head = ("<div class='banner' style='border-left-color:#b36b00'><b>ENGINEERING EVIDENCE (mechanics only; not "
            "learning evidence).</b> Runs whose records classify them as engineering (a declared class or label, phase "
            "test, or an experiment id that marks a demo), with their registry stores and Universe epoch statistics. "
            "They are never part of the Phase 2 discovery comparisons, the benchmark figures above or the headline "
            "counts.</div>")
    if E is None:
        return head + _empty("No engineering evidence among the records.")
    rows = "".join(
        f"<tr><td>{E_(r.run_id)}</td><td>{E_(r.experiment_id or '')}</td><td>{E_(getattr(r, 'root_kind', None) or '-')}"
        f"</td><td>{E_(getattr(r, 'evidence_reason', ''))}</td><td>{E_(r.header['condition'] if r.header else '')}</td>"
        f"<td>{_badge(r.status)}</td><td class='num'>{_fmt(r.latest_counters().get('agent_environment_transitions'))}"
        f"</td><td class='num'>{len(r.by_type('evaluation'))}</td><td>{'chain ok' if r.ok else 'issues'}</td></tr>"
        for r in sorted(E.runs, key=lambda q: (q.experiment_id or '', q.run_id or '')))
    table = ("<div class='scroll'><table><tr><th>run</th><th>experiment</th><th>root</th><th>class from</th>"
             "<th>condition</th><th>status</th><th>transitions</th><th>evaluations</th><th>telemetry</th></tr>"
             f"{rows}</table></div>") if E.runs else ""
    uni = "".join(f"<li><code>{E_(u['path'])}</code>: {u['epochs']} epochs, universe {E_(str(u.get('universe')))}, "
                  f"condition {E_(str(u.get('condition')))}; run {E_(str(u.get('run_id')))}</li>" for u in E.universes)
    uni = f"<h3>Universe epoch records</h3><ul>{uni}</ul>" if uni else ""
    reg = (f"<p class='meta'>Engineering registry stores: {len(E.candidates.paths) + len(E.verified.paths)}; verified "
           f"discoveries in them: {len(E.verified_discoveries)}; open candidates: {len(E.open_candidates)} (never "
           f"counted in the headline).</p>")
    figs = "".join(figure_block(f, fragments.get(f.gid), fig_files.get(f.gid, {})) for f in efigs)
    return head + table + uni + reg + figs


E_ = html.escape


def _phase2_html(D, pfigs: list, fragments: dict, fig_files: dict, rx: dict | None) -> str:
    """Phase 2 experiments (nested set metrics): the binding labels, one table per experiment with every arm at its
    final checkpoint (the pilot's numbers), the P2 figures and the Phase 2 replays."""
    from . import phase2 as P2
    exps = P2.experiments(D)
    if not exps:
        return _empty("No experiment with nested set evaluations (WS-EXP Phase 2 format) among the records.")
    out = []
    for exp in exps:
        st = P2.stats_for(D, exp)
        labs = "".join(f"<li>{E(x)}</li>" for x in P2.labels(D, exp, st))
        out.append(f"<div class='banner' style='border-left-color:#f2a600'><b>{E(exp)}: DEVELOPMENT DATA.</b>"
                   f"<ul>{labs}</ul></div>")

        def cell(row, key="mean", d=3):
            if row is None:
                return "<td class='nm'>NOT MEASURED</td>"
            src = row if key == "mean" else (row.get(key) or {})
            v = src.get("mean" if key == "mean" else "delta")
            ci = src.get("ci95")
            if v is None:
                return "<td class='nm'>n/a</td>"
            return (f"<td class='num'>{v:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else " (1 seed)")
                    + "</td>")
        rows = []
        for a, t, note in st.final_points():
            A = st.arms[a]
            la = st.learns_at_all(a) if note != "matched budget" else None
            scr = [mt for mt in P2.MTYPES if (st.row(a, t, "heldout", "caused", mt) or {}).get("screen_pass")]
            rows.append(f"<tr><td>{E(A.label)}</td><td>{E(P2.target_label(t))} ({E(note)})</td>"
                        f"<td class='num'>{len(P2.evs_at(A, t))}</td>"
                        + cell(st.row(a, t, "heldout", "return")) + cell(st.row(a, t, "heldout", "return"),
                                                                           "vs_init_paired")
                        + cell(st.row(a, t, "familiar", "return")) + cell(st.row(a, t, "novel", "return"))
                        + cell(st.row(a, t, "heldout", "caused"))
                        + f"<td>{'' if la is None else ('PASS' if la['pass'] else 'no')}</td>"
                        f"<td>{E(', '.join(scr)) if scr else 'none'}</td></tr>")
        out.append("<div class='scroll'><table><tr><th>arm (from the records)</th><th>checkpoint</th><th>seeds</th>"
                   "<th>held-out return [CI95]</th><th>held-out vs initial weights</th><th>familiar return</th>"
                   "<th>novel return</th><th>held-out caused</th><th>learns at all (protocol 8)</th>"
                   "<th>screen passes</th></tr>" + "".join(rows) + "</table></div>"
                   "<p class='meta'>Numbers: the pilot's own statistics (seed x world hierarchical bootstrap with its "
                   "stream labels), equal to its results/summary.json; every value with its interval, per seed and "
                   "per type in phase2_comparisons.csv and metrics.json <code>phase2</code>.</p>")
    out += [figure_block(f, fragments.get(f.gid), fig_files.get(f.gid, {})) for f in pfigs]
    pr = (rx or {}).get("phase2") or []
    if pr:
        out.append("<h3>Phase 2 replays (evaluator-side trajectory records of frozen checkpoints)</h3><ul>" + "".join(
            f"<li><a href='{E(x['href'])}'>{E(x['title'])}</a></li>" for x in pr) + "</ul>")
    else:
        out.append(_empty("Phase 2 replays: none generated yet (scripts/observatory_phase2_replays.py writes them "
                          "under the Observatory's replays directory)."))
    return "".join(out)


def _skills_html(S, D, figs: list, fig_files: dict) -> str:
    from . import skills as SK
    head = ("<p>Skill results: WS-SK's evaluator-side skill instrument measures validated reusable skills in other "
            "runs' checkpoints. Skill-instrument runs are classified from their records (development), shown here "
            "and in G10 / G11, and never in the Phase 2 discovery comparisons, the headline counts or "
            "benchmark_curves.csv.</p>")
    if S is None:
        return head + _empty("No skill-instrument run records found under the telemetry roots.")
    rows = "".join(
        f"<tr><td>{E_(r.run_id)}</td><td>{E_(r.experiment_id or '')}</td><td>{E_(str(SK.evaluated_run(r)))}</td>"
        f"<td>{E_(getattr(r, 'root_kind', None) or '-')}</td><td>{E_(str(getattr(r, 'evidence_class', '')))}</td>"
        f"<td>{_badge(r.status)}</td><td class='num'>{len(r.by_type('skill_stats'))}</td>"
        f"<td class='num'>{_fmt(SK.verified_skills(r))}</td></tr>"
        for r in sorted(S.runs, key=lambda q: (q.experiment_id or '', q.run_id or '')))
    nver = sum(SK.verified_skills(r) or 0 for r in S.runs)
    tile = f"<div class='tiles'><div class='tile'><b>{nver}</b><span>verified skills (skill-instrument runs)</span></div>" \
           f"<div class='tile'><b>{len(S.runs)}</b><span>skill-instrument runs</span></div></div>"
    figs_html = "".join(f"<p><a href='#{E(f.gid)}'>{E(f.gid)} {E(f.title)}</a> ({E(f.status)})</p>"
                        for f in figs if f.gid in ("G10", "G11"))
    return (head + tile + "<div class='scroll'><table><tr><th>run</th><th>experiment</th><th>evaluated run</th>"
            "<th>root</th><th>evidence class</th><th>status</th><th>skill_stats</th><th>validated skills (latest)"
            f"</th></tr>{rows}</table></div>" + figs_html)


def _integrity_html(D) -> str:
    exc = getattr(D, "excluded_telemetry", []) or []
    note = (f"<p class='meta'>{len(exc)} run-record file(s) under smoke-test or fixture directories are excluded from "
            f"this report: {E(', '.join(exc[:12]))}{' ...' if len(exc) > 12 else ''}</p>") if exc else ""
    if not D.runs:
        return note + _empty("No telemetry files found under: " + E(", ".join(D.telemetry_roots)
                                                                   or "(no roots configured)"))
    rows = "".join(f"<tr><td>{E(str(r.path))}</td><td>{E(r.run_id or '?')}</td><td>{len(r.records)}</td>"
                   f"<td>{len(r.chain_errors)}</td><td>{len(r.invalid_lines)}</td><td>{len(r.torn_lines)}</td></tr>"
                   for r in D.runs)
    return (note + "<div class='scroll'><table><tr><th>file</th><th>run</th><th>valid records</th><th>chain errors</th>"
            f"<th>invalid lines</th><th>torn lines</th></tr>{rows}</table></div>")


FILTER_BAR = ("<div class='controls' id='global-filters'><b>Filters</b>"
              "<label>experiment <select id='gf-experiment'></select></label>"
              "<label>architecture <select id='gf-family'></select></label>"
              "<label>version <select id='gf-version'></select></label>"
              "<label>world family <select id='gf-world_family'></select></label>"
              "<label>learner seed <select id='gf-seed'></select></label>"
              "<label>budget <select id='gf-budget'></select></label>"
              "<label>discovery level <select id='gf-level'></select></label>"
              "<label>learning condition <select id='gf-condition'></select></label>"
              "<button id='gf-reset'>reset</button></div><p class='meta' id='gf-note'></p>"
              "<p class='meta'>Filters apply to the run and coverage tables, the discovery timeline, the architecture "
              "comparison and the introspection chart. The benchmark figures are precomputed from all records "
              "(faceted by experiment); their data is in metrics.json and the CSV files.</p>")


def render_index(D, figs: list, fragments: dict, fig_files: dict, plotly_tag: str, replay_links: list,
                 title: str = "Crucible Superlearning Observatory", replay_index: dict | None = None) -> str:
    rows = overview_rows(D)
    tl = timeline(D)
    nver = len(D.verified_discoveries)
    ncand = len(D.open_candidates)
    running = sum(1 for r in D.runs if r.end is None)
    done = sum(1 for r in D.runs if r.end is not None)
    data = {"comparison": comparison_series(D), "introspection": introspection_series(D), "runs": run_attrs(D)}
    gfigs = [f for f in figs if f.gid.startswith("G")]
    pfigs = [f for f in figs if f.gid.startswith("P2-")]
    sfigs = [f for f in figs if f.gid.startswith("S")]
    efigs = [f for f in figs if f.gid.startswith("ENG-")]
    fig_html = "".join(figure_block(f, fragments.get(f.gid), fig_files.get(f.gid, {})) for f in gfigs)
    sup_html = "".join(figure_block(f, fragments.get(f.gid), fig_files.get(f.gid, {})) for f in sfigs)
    cont = [f for f in figs if f.gid in ("G03", "G04", "G06", "G07")]
    cont_html = "".join(figure_block(f, None, fig_files.get(f.gid, {}), "cl-") for f in cont)
    hist_n = sum(1 for h in D.historical if "error" not in h)
    banner = ("<div class='banner'><b>Verified discoveries under the D0-D5 protocol: "
              f"{nver}.</b> Candidates: {ncand}. Historical results below are intake-competence and transfer tests "
              "and failed discovery attempts; none is a verified discovery.</div>")
    tiles = "".join(f"<div class='tile'><b>{v}</b><span>{E(k)}</span></div>" for k, v in (
        ("verified discoveries (D1-D5)", nver), ("unverified candidates", ncand),
        ("runs IN PROGRESS (all run records)", running), ("runs ended (all run records)", done),
        ("runs under the discovery protocol", sum(1 for r in D.runs if in_discovery_protocol(D, r))),
        ("historical entries", hist_n)))
    sections = [
        ("overview", "Overview", banner + f"<div class='tiles'>{tiles}</div>" + FILTER_BAR + _overview_html(D, rows)
         + _coverage_html(D)),
        ("comparison", "Architecture comparison",
         "<div class='controls'><label>x-axis <select id='f-x'><option value='x_exp'>environmental experience "
         "(agent-environment transitions)</option><option value='x_wall'>wall-clock seconds</option>"
         "<option value='x_cpu'>computational expenditure (CPU-hours)</option></select></label>"
         "<label>metric <select id='f-met'></select></label><label><input type='checkbox' id='f-hist' checked> "
         "include HISTORICAL (dotted)</label></div><p class='meta'>Experiment, architecture, version, world family, "
         "seed, budget, discovery level and condition: the filters in the Overview.</p><div id='cmp-plot'></div>"
         "<p class='meta' id='cmp-note'></p>"
         "<p class='meta'>GPU-hours are not interchangeable with CPU-hours and are not offered as a common axis.</p>"),
        ("phase2", "Phase 2 pilot", _phase2_html(D, pfigs, fragments, fig_files, replay_index)),
        ("timeline", "Discovery timeline", _timeline_html(tl, replay_index)),
        ("continual", "Continual learning",
         "<p>Retention matrices, forward and backward transfer, forgetting rates and acquisition cost per phase. "
         "Individual capabilities are shown in G07.</p>" + cont_html),
        ("introspection", "Architecture introspection",
         "<p>Only numeric outputs the learner actually recorded (predictive outputs, prediction errors, proposed "
         "actions and goals, skills, planning horizon, memory use, parameter-update statistics). No internal "
         "reasoning or natural-language thought is shown or generated.</p><div class='controls'><label>metric "
         "<select id='i-met'></select></label></div><div id='intro-plot'></div>"),
        ("figures", "Benchmark figures G01-G15", fig_html),
        ("supplementary", "Supplementary figures S01-S05",
         "<p>Throughput, training loss components, parameter-update magnitudes and model size, the compute vs "
         "sample-efficiency Pareto frontier, and discovery efficiency per parameter (RECOVERY_DIRECTIVE section 18, "
         "additional graphs). Drawn only where records carry the quantity; otherwise NOT MEASURED.</p>" + sup_html),
        ("skills", "Skill evidence", _skills_html(getattr(D, "skills", None), D, figs, fig_files)),
        ("engineering", "Engineering evidence", _engineering_html(getattr(D, "engineering", None), efigs,
                                                                fragments, fig_files)),
        ("historical", "Historical evidence", historical_cards(D)),
        ("replays", "Replays and world inspector", _replays_html(D, replay_links, replay_index)),
        ("integrity", "Data integrity", _integrity_html(D)),
    ]
    nav = "".join(f"<a href='#{k}'>{E(t)}</a>" for k, t, _ in sections)
    body = "".join(f"<section id='{k}'><h2>{E(t)}</h2>{c}</section>" for k, t, c in sections)
    meta = (f"Generated {E(D.generated_at)} from records only | source commit <code>{E((D.source_commit or 'unknown')[:12])}"
            f"</code> | telemetry roots: {E(', '.join(D.telemetry_roots) or 'none')} | registries: verified "
            f"{'present' if D.verified.present else 'absent'}, candidates {'present' if D.candidates.present else 'absent'}")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{E(title)}</title><style>{CSS}</style>"
            f"{plotly_tag}</head><body><header><h1>{E(title)}</h1><div class='meta'>{meta}</div></header>"
            f"<nav><div>{nav}</div></nav><main>{body}</main>"
            f"<script type='application/json' id='obs-data'>{_json_script(data)}</script><script>{JS}</script>"
            f"</body></html>")


def finite(obj):
    """JSON-safe copy: non-finite floats become null (the page shows them as missing, never as numbers)."""
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def _json_script(obj) -> str:
    return json.dumps(finite(obj), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).replace(
        "</", "<\\/")
