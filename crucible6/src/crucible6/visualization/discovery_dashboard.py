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
from .figures import dedup_events, depth_of, in_discovery_protocol, verified_for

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
                if isinstance(v, bool) or not isinstance(v, (int, float)):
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
                        "levels": levels, "metric": f"{kind}:{m}", "points": pts})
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
function opt(sel,vals,all){sel.innerHTML=(all?'<option value="*">all</option>':'')+vals.map(v=>`<option>${v}</option>`).join('');}
const S=DATA.comparison, box=document.getElementById('cmp-plot'), note=document.getElementById('cmp-note');
const f={exp:document.getElementById('f-exp'),fam:document.getElementById('f-fam'),seed:document.getElementById('f-seed'),
 ver:document.getElementById('f-ver'),lvl:document.getElementById('f-lvl'),met:document.getElementById('f-met'),
 x:document.getElementById('f-x'),hist:document.getElementById('f-hist')};
if(S.length===0){box.innerHTML='<div class="empty">No evaluation series exist (NOT MEASURED).</div>';}
else{
 opt(f.exp,uniq(S.map(s=>s.experiment)),true);opt(f.fam,uniq(S.map(s=>s.world_family)),true);
 opt(f.seed,uniq(S.map(s=>String(s.seed))),true);opt(f.ver,uniq(S.map(s=>s.arch_version)),true);
 opt(f.lvl,['D1','D2','D3','D4','D5'],true);opt(f.met,uniq(S.map(s=>s.metric)),false);
 const draw=()=>{const xk=f.x.value;let miss=0;const tr=[];const exps=new Set();
  S.filter(s=>(f.exp.value==='*'||s.experiment===f.exp.value)&&(f.fam.value==='*'||s.world_family===f.fam.value)
   &&(f.seed.value==='*'||String(s.seed)===f.seed.value)&&(f.ver.value==='*'||s.arch_version===f.ver.value)
   &&(f.lvl.value==='*'||s.levels.includes(f.lvl.value))&&s.metric===f.met.value&&(f.hist.checked||s.source!=='HISTORICAL'))
  .forEach(s=>{const p=s.points.filter(q=>q[xk]!==null&&q[xk]!==undefined);if(!p.length){miss++;return;}
   exps.add(s.experiment);
   tr.push({x:p.map(q=>q[xk]),y:p.map(q=>q.y),mode:'lines+markers',name:(s.source==='HISTORICAL'?'HISTORICAL ':'')+s.arch+' '+s.condition+' s'+s.seed,
    line:{dash:s.source==='HISTORICAL'?'dot':'solid'},hovertext:p.map(()=>s.run_id+' | '+s.experiment)});});
  let msg=`${tr.length} series shown.`;if(miss)msg+=` ${miss} series have no ${f.x.selectedOptions[0].text} values (NOT MEASURED) and are not drawn.`;
  if(exps.size>1)msg+=` WARNING: ${exps.size} different experiments are overlaid; they may differ in worlds, budgets and protocol. Filter by experiment for a scientific comparison.`;
  note.textContent=msg;
  if(!hasPlotly()){box.innerHTML='<div class="empty">plotly.js is not loaded: the interactive comparison needs it (open through the Observatory server or the standalone export). The data is in benchmark_curves.csv.</div>';return;}
  Plotly.react(box,tr,{height:420,margin:{l:60,r:20,t:20,b:50},xaxis:{title:f.x.selectedOptions[0].text,type:(xk==='x_exp'&&tr.every(t=>t.x.every(v=>v>0)))?'log':'linear'},colorway:COLORS,
   yaxis:{title:f.met.value},legend:{font:{size:10}},paper_bgcolor:'rgba(0,0,0,0)'},{displaylogo:false,responsive:true});};
 Object.values(f).forEach(el=>el.addEventListener('change',draw));draw();}
const I=DATA.introspection, ib=document.getElementById('intro-plot'), isel=document.getElementById('i-met');
if(I.length===0){ib.innerHTML='<div class="empty">NOT MEASURED: no learner has recorded training or introspection metrics in telemetry yet.</div>';isel.style.display='none';}
else{opt(isel,uniq(I.map(s=>s.metric)),false);const d=()=>{if(!hasPlotly()){ib.innerHTML='<div class="empty">plotly.js not loaded.</div>';return;}
 Plotly.react(ib,I.filter(s=>s.metric===isel.value).map(s=>({x:s.points.map(p=>p[0]),y:s.points.map(p=>p[1]),mode:'lines',name:s.run_id})),
 {height:360,colorway:COLORS,margin:{l:60,r:20,t:20,b:50},xaxis:{title:'agent-environment transitions'},yaxis:{title:isel.value},paper_bgcolor:'rgba(0,0,0,0)'},{displaylogo:false});};
 isel.addEventListener('change',d);d();}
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
            f"<tr><td>{E(r['run_id'])}{' (reference controller)' if r['reference'] else ''}</td>"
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


def _timeline_html(t: dict) -> str:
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
        return (f"<div class='card {cls}'><b>{E(x['discovery_id'])}</b> {E(desc)}<div class='scroll'><table>{cells}"
                f"</table></div></div>")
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


def _replays_html(D, replay_links: list) -> str:
    items = "".join(f"<li><a href='{E(x['href'])}'>{E(x['title'])}</a> <span class='meta'>{E(x.get('label', ''))}"
                    f"</span></li>" for x in replay_links)
    return ("<p>Replays of significant discoveries: <b>none</b> (0 verified discoveries).</p>"
            + (f"<p>Replay and inspector files:</p><ul>{items}</ul>" if items else
               _empty("No replay or inspector files were found in this report's replays/ directory.")))


def _integrity_html(D) -> str:
    if not D.runs:
        return _empty("No telemetry files found under: " + E(", ".join(D.telemetry_roots) or "(no roots configured)"))
    rows = "".join(f"<tr><td>{E(str(r.path))}</td><td>{E(r.run_id or '?')}</td><td>{len(r.records)}</td>"
                   f"<td>{len(r.chain_errors)}</td><td>{len(r.invalid_lines)}</td><td>{len(r.torn_lines)}</td></tr>"
                   for r in D.runs)
    return ("<div class='scroll'><table><tr><th>file</th><th>run</th><th>valid records</th><th>chain errors</th>"
            f"<th>invalid lines</th><th>torn lines</th></tr>{rows}</table></div>")


def render_index(D, figs: list, fragments: dict, fig_files: dict, plotly_tag: str, replay_links: list,
                 title: str = "Crucible Superlearning Observatory") -> str:
    rows = overview_rows(D)
    tl = timeline(D)
    nver = len(D.verified_discoveries)
    ncand = len(D.open_candidates)
    running = sum(1 for r in D.runs if r.end is None)
    done = sum(1 for r in D.runs if r.end is not None)
    data = {"comparison": comparison_series(D), "introspection": introspection_series(D)}
    fig_html = "".join(figure_block(f, fragments.get(f.gid), fig_files.get(f.gid, {})) for f in figs)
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
        ("overview", "Overview", banner + f"<div class='tiles'>{tiles}</div>" + _overview_html(D, rows)),
        ("comparison", "Architecture comparison",
         "<div class='controls'><label>x-axis <select id='f-x'><option value='x_exp'>environmental experience "
         "(agent-environment transitions)</option><option value='x_wall'>wall-clock seconds</option>"
         "<option value='x_cpu'>computational expenditure (CPU-hours)</option></select></label>"
         "<label>experiment <select id='f-exp'></select></label><label>world family <select id='f-fam'></select>"
         "</label><label>learner seed <select id='f-seed'></select></label><label>architecture version "
         "<select id='f-ver'></select></label><label>discovery level <select id='f-lvl'></select></label>"
         "<label>metric <select id='f-met'></select></label><label><input type='checkbox' id='f-hist' checked> "
         "include HISTORICAL (dotted)</label></div><div id='cmp-plot'></div><p class='meta' id='cmp-note'></p>"
         "<p class='meta'>GPU-hours are not interchangeable with CPU-hours and are not offered as a common axis.</p>"),
        ("timeline", "Discovery timeline", _timeline_html(tl)),
        ("continual", "Continual learning",
         "<p>Retention matrices, forward and backward transfer, forgetting rates and acquisition cost per phase. "
         "Individual capabilities are shown in G07.</p>" + cont_html),
        ("introspection", "Architecture introspection",
         "<p>Only numeric outputs the learner actually recorded (predictive outputs, prediction errors, proposed "
         "actions and goals, skills, planning horizon, memory use, parameter-update statistics). No internal "
         "reasoning or natural-language thought is shown or generated.</p><div class='controls'><label>metric "
         "<select id='i-met'></select></label></div><div id='intro-plot'></div>"),
        ("figures", "Benchmark figures G01-G15", fig_html),
        ("historical", "Historical evidence", historical_cards(D)),
        ("replays", "Replays and world inspector", _replays_html(D, replay_links)),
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
