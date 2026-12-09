"""Discovery evidence and replay pages (RECOVERY_DIRECTIVE section 19; DISCOVERY_DIRECTIVE 26.4), built READ-ONLY from
the WS-DX registry records and the evaluator-side trajectory records (discovery/trajectory.py) they point to.

For every verified discovery one page `replays/discoveries/<discovery_id>.html` with three anchored parts:
* #observed: a replay of the trajectory record named by the record's timeline.first_occurrence (run, checkpoint,
  world alias, tick, agent slot), centred on that tick;
* #reproduction: the evaluation trajectory of the learner at timeline.first_deliberate_reproduction's checkpoint, when
  such a record exists, plus the checkpoint interval;
* #verification: the verifier's verdict and per-check outcome, the independent verification (time, set commitment),
  the checkpoint hash and every evidence path with its sha256 and size.
A part whose record cannot be found says so (NOT FOUND, with what was looked for); nothing is reconstructed.

Also: representative failures (one per architecture: a discovery-protocol run that ended with 0 verified
discoveries, replayed from its latest trajectory record, classification "unknown" unless a ruling is recorded) and
side-by-side pages pairing a CAM trajectory with a baseline trajectory on the SAME world set (equal content hash).

What a page shows is exactly what the trajectory record holds: per tick and agent the action id (named from the world
configuration), alive flag, success flag, credited chemistry, energy and its change, position, heading, carried
units, and per tick the world's spontaneous and agent-catalysed reaction counts. These records are evaluator-side
(PRIVILEGED, researcher only). They do not contain the learner's observation tensors or internal outputs (only a
projection used for leak tests), so no learner-visible view, prediction or "reasoning" is shown or invented.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..telemetry.loader import SMOKE_DIR

TRAJ_SCHEMA = "crucible6/discovery-trajectory/v1"
MAX_TICKS = 400
MAX_HASH_BYTES = 256 * 2 ** 20
REC_FIELDS = ("actions", "valid", "ok", "credited", "energy", "denergy", "carry_units", "r_star")
E = html.escape


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))[:120]


# ------------------------------------------------------------------------------------------------ discovery of records
def find_trajectories(roots, max_depth: int = 8) -> list:
    """[{dir, header}] for every trajectory record (header.json + trajectory.npz) under the roots. Read-only."""
    out = []
    for root in roots or []:
        root = Path(root)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if len(Path(dirpath).parts) - base >= max_depth:
                dirnames[:] = []
            dirnames[:] = sorted(x for x in dirnames if not SMOKE_DIR.search(x))
            if "header.json" in filenames and "trajectory.npz" in filenames:
                try:
                    h = json.loads((Path(dirpath) / "header.json").read_text())
                except (OSError, ValueError):
                    continue
                if h.get("schema") == TRAJ_SCHEMA:
                    out.append({"dir": str(dirpath), "header": h})
    return sorted(out, key=lambda t: t["dir"])


def _ck_id(ck) -> str | None:
    return None if not isinstance(ck, dict) else (ck.get("id") if ck.get("id") is not None else ck.get("transitions"))


def _ck_n(ck):
    return ck.get("transitions") if isinstance(ck, dict) else None


def load_window(tdir: str, world=None, tick: int | None = None, max_ticks: int = MAX_TICKS) -> dict:
    """The replay data of one world of a trajectory record: a tick window (centred on `tick` when given)."""
    from .. import schema
    from ..config import WorldConfig
    d = Path(tdir)
    h = json.loads((d / "header.json").read_text())
    z = np.load(d / "trajectory.npz")
    rec = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("rec/")}
    wld = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("world/")}
    T, B, A = rec["actions"].shape[:3]
    aliases = list(h.get("aliases") or [])
    b = aliases.index(world) if (world is not None and world in aliases) else (
        int(world) if isinstance(world, int) and 0 <= world < B else 0)
    if tick is None:
        t0 = 0
    else:
        t0 = max(0, min(int(tick) - max_ticks // 4, T - max_ticks))
    t1 = min(T, t0 + max_ticks)
    try:
        cfg = WorldConfig.from_json(json.dumps(h["cfg"]))
        H, W = int(cfg.height), int(cfg.width)
        names = {}
        for a in np.unique(rec["actions"][t0:t1, b]):
            try:
                ty, arg = schema.decode_action(cfg, int(a))
                names[int(a)] = f"{ty}({arg})" if ty not in ("WAIT", "MOVE", "TURN_L", "TURN_R") else ty
            except ValueError:
                names[int(a)] = f"id {int(a)}"
    except Exception as e:  # noqa: BLE001  (an unreadable configuration: ids are shown raw)
        H = W = None
        names = {int(a): f"id {int(a)}" for a in np.unique(rec["actions"][t0:t1, b])}
        names["_error"] = f"{type(e).__name__}"

    def arr(k, dtype=float):
        if k not in rec:
            return None
        return np.asarray(rec[k][t0:t1, b]).astype(dtype).round(4).tolist() if dtype is float else \
            np.asarray(rec[k][t0:t1, b]).astype(dtype).tolist()
    data = {"t0": int(t0), "T": int(t1 - t0), "A": int(A), "H": H, "W": W, "world_index": int(b),
            "world": aliases[b] if b < len(aliases) else b, "actions": arr("actions", int), "valid": arr("valid", int),
            "ok": arr("ok", int), "credited": arr("credited"), "energy": arr("energy"), "denergy": arr("denergy"),
            "carry": arr("carry_units", int), "r_star": arr("r_star", int),
            "pos": np.asarray(rec["pos"][t0:t1, b]).astype(int).tolist() if "pos" in rec else None,
            "dir": arr("dir", int), "action_names": {str(k): v for k, v in names.items()},
            "rx_cell": np.asarray(wld["rx_cell"][t0:t1, b]).sum(-1).astype(int).tolist() if "rx_cell" in wld else None,
            "rx_agent": np.asarray(wld["rx_agent"][t0:t1, b]).sum(-1).astype(int).tolist()
            if "rx_agent" in wld else None,
            "header": {k: h.get(k) for k in ("run_id", "learner_id", "checkpoint", "source", "exact_transitions",
                                              "development", "T", "world_set")},
            "dir_path": str(d), "missing_fields": h.get("missing_fields") or []}
    return data


def file_evidence(paths) -> list:
    out = []
    for p in paths or []:
        q = Path(str(p))
        ent = {"path": str(p)}
        try:
            if q.is_file():
                st = q.stat()
                ent["bytes"] = st.st_size
                if st.st_size <= MAX_HASH_BYTES:
                    h = hashlib.sha256()
                    with open(q, "rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
                    ent["sha256"] = h.hexdigest()
                else:
                    ent["sha256"] = "not hashed (larger than 256 MiB)"
            elif q.is_dir():
                ent["kind"] = "directory"
                ent["files"] = sum(1 for _ in q.iterdir())
            else:
                ent["missing"] = True
        except OSError as e:
            ent["error"] = type(e).__name__
        out.append(ent)
    return out


# ------------------------------------------------------------------------------------------------ page
CSS = """:root{color-scheme:light;--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--accent:#257de0;
--priv:#dc3c3d;--good:#0aac23;--warn:#fbb315}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0b0b0b;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:#303030;--accent:#338ced}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030;
--accent:#338ced}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:16px}h1{font-size:19px}h2{font-size:16px;border-bottom:1px solid var(--line);
padding-bottom:4px;margin-top:26px}.meta{color:var(--ink2);font-size:12px}.card{background:var(--surface);
border:1px solid var(--line);border-radius:8px;padding:10px;margin:10px 0}.priv{border-left:4px solid var(--priv)}
.nf{border:1px dashed var(--ink2);border-radius:8px;padding:10px;color:var(--ink2)}table{border-collapse:collapse;
font-size:12px;width:100%}th,td{border:1px solid var(--line);padding:3px 6px;text-align:left;vertical-align:top}
.scroll{overflow-x:auto}.replay{display:flex;flex-wrap:wrap;gap:12px}.pane{flex:1 1 360px;min-width:0}
canvas{background:var(--surface);border:1px solid var(--line);border-radius:6px;max-width:100%}
.controls{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;margin:6px 0}button,select{font:inherit;font-size:12px}
.badge{display:inline-block;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:600;color:#fff;background:var(--priv)}
code{font-size:12px}"""

VIEWER_JS = r"""
(function(){
const R=JSON.parse(document.getElementById('replay-data').textContent);
const COL=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'];
document.querySelectorAll('.replay-block').forEach(block=>{
 const ids=block.dataset.items.split(',');const items=ids.map(i=>R[i]);const n=Math.max(...items.map(d=>d.T));
 let t=0,timer=null;const agentSel=block.querySelector('.agent'),speed=block.querySelector('.speed'),lab=block.querySelector('.tick');
 const A=Math.max(...items.map(d=>d.A));agentSel.innerHTML=[...Array(A).keys()].map(a=>`<option value="${a}">agent slot ${a}</option>`).join('');
 const mark=parseInt(block.dataset.mark||'-1');if(mark>=0){agentSel.value=String(block.dataset.agent||0);}
 function draw(){items.forEach((d,k)=>{const cv=block.querySelectorAll('canvas.map')[k],info=block.querySelectorAll('.info')[k];
  const ctx=cv.getContext('2d');const tt=Math.min(t,d.T-1);const W=d.W||32,H=d.H||32;const s=Math.floor(Math.min(cv.width/W,cv.height/H));
  ctx.clearRect(0,0,cv.width,cv.height);ctx.strokeStyle='#c2c2c2';ctx.strokeRect(0,0,W*s,H*s);
  const sel=parseInt(agentSel.value||'0');
  if(d.pos){ctx.strokeStyle=COL[sel%8];ctx.globalAlpha=0.35;ctx.beginPath();
   for(let u=Math.max(0,tt-40);u<=tt;u++){const p=d.pos[u][sel];if(!p)continue;const x=p[1]*s+s/2,y=p[0]*s+s/2;if(u===Math.max(0,tt-40))ctx.moveTo(x,y);else ctx.lineTo(x,y);}
   ctx.stroke();ctx.globalAlpha=1;
   for(let a=0;a<d.A;a++){const p=d.pos[tt][a];if(!p)continue;const alive=d.valid?d.valid[tt][a]:1;
    ctx.fillStyle=alive?COL[a%8]:'#9c9c9c';ctx.beginPath();ctx.arc(p[1]*s+s/2,p[0]*s+s/2,Math.max(3,s*0.45),0,6.283);ctx.fill();
    if(a===sel){ctx.strokeStyle='#191919';ctx.lineWidth=2;ctx.stroke();ctx.lineWidth=1;}
    if(d.credited&&d.credited[tt][a]>0){ctx.strokeStyle='#0aac23';ctx.beginPath();ctx.arc(p[1]*s+s/2,p[0]*s+s/2,Math.max(6,s*0.9),0,6.283);ctx.stroke();}}}
  const abs=d.t0+tt;let rows='';for(let a=0;a<d.A;a++){const act=d.actions?d.actions[tt][a]:null;
   rows+=`<tr${a===sel?' style="font-weight:600"':''}><td>${a}</td><td>${d.valid?d.valid[tt][a]:'-'}</td><td>${act===null?'-':(d.action_names[String(act)]||act)}</td><td>${d.ok?d.ok[tt][a]:'-'}</td><td>${d.credited?d.credited[tt][a]:'-'}</td><td>${d.energy?d.energy[tt][a]:'-'}</td><td>${d.denergy?d.denergy[tt][a]:'-'}</td><td>${d.carry?d.carry[tt][a]:'-'}</td><td>${d.pos?d.pos[tt][a].join(','):'-'}</td></tr>`;}
  info.innerHTML=`<div class="meta">tick ${abs} (record ${d.header.run_id||''}, checkpoint ${JSON.stringify(d.header.checkpoint)}, world ${d.world}); world reactions this tick: spontaneous ${d.rx_cell?d.rx_cell[tt]:'n/a'}, agent-catalysed ${d.rx_agent?d.rx_agent[tt]:'n/a'}${(mark>=0&&abs===mark)?' <b>&larr; recorded first occurrence</b>':''}</div>`+
   `<div class="scroll"><table><tr><th>slot</th><th>alive</th><th>action</th><th>ok</th><th>credited</th><th>energy</th><th>&Delta;energy</th><th>carry</th><th>pos</th></tr>${rows}</table></div>`;
  const sp=block.querySelectorAll('canvas.spark')[k];if(sp&&d.energy){const c2=sp.getContext('2d');c2.clearRect(0,0,sp.width,sp.height);
   const e=d.energy.map(r=>r[sel]);const lo=Math.min(...e),hi=Math.max(...e);c2.strokeStyle=COL[sel%8];c2.beginPath();
   e.forEach((v,u)=>{const x=u/(d.T-1||1)*sp.width,y=sp.height-4-(hi>lo?(v-lo)/(hi-lo):0.5)*(sp.height-8);if(u)c2.lineTo(x,y);else c2.moveTo(x,y);});c2.stroke();
   if(mark>=0&&mark>=d.t0&&mark<d.t0+d.T){c2.strokeStyle='#dc3c3d';const mx=(mark-d.t0)/(d.T-1||1)*sp.width;c2.beginPath();c2.moveTo(mx,0);c2.lineTo(mx,sp.height);c2.stroke();}
   c2.strokeStyle='#191919';const cx=tt/(d.T-1||1)*sp.width;c2.beginPath();c2.moveTo(cx,0);c2.lineTo(cx,sp.height);c2.stroke();}
 });lab.textContent=`step ${t+1} / ${n}`;}
 block.querySelector('.play').onclick=()=>{if(timer){clearInterval(timer);timer=null;return;}timer=setInterval(()=>{if(t>=n-1){clearInterval(timer);timer=null;return;}t++;draw();},1000/parseFloat(speed.value));};
 block.querySelector('.prev').onclick=()=>{t=Math.max(0,t-1);draw();};block.querySelector('.next').onclick=()=>{t=Math.min(n-1,t+1);draw();};
 block.querySelector('.tomark').onclick=()=>{if(mark>=0){t=Math.max(0,mark-items[0].t0);draw();}};
 agentSel.onchange=draw;speed.onchange=()=>{if(timer){clearInterval(timer);timer=null;block.querySelector('.play').click();}};
 if(mark>=0)t=Math.max(0,Math.min(n-1,mark-items[0].t0));draw();});
})();
"""


def _replay_block(ids: list, titles: list, mark: int | None = None, agent=None) -> str:
    panes = "".join(f"<div class='pane'><div class='meta'><b>{E(tt)}</b></div><canvas class='map' width='320' "
                    f"height='320'></canvas><canvas class='spark' width='320' height='60'></canvas>"
                    f"<div class='info'></div></div>" for tt in titles)
    return (f"<div class='replay-block card priv' data-items='{','.join(ids)}' data-mark='{-1 if mark is None else mark}'"
            f" data-agent='{'' if agent is None else agent}'><span class='badge'>PRIVILEGED evaluator record"
            f"</span><div class='controls'><button class='play'>play / pause</button><button class='prev'>&larr; step"
            f"</button><button class='next'>step &rarr;</button><button class='tomark'>go to recorded event</button>"
            f"<label>speed <select class='speed'><option value='2'>2 ticks/s</option><option value='5' selected>5 "
            f"ticks/s</option><option value='15'>15 ticks/s</option></select></label><label>agent <select "
            f"class='agent'></select></label><span class='tick meta'></span></div><div class='replay'>{panes}</div>"
            f"<p class='meta'>Small sparkline: the selected agent's energy over the window (red line: the recorded "
            f"event; black: the current tick). Green ring: credited chemistry this tick.</p></div>")


def _kv_table(d: dict) -> str:
    rows = "".join(f"<tr><th>{E(str(k))}</th><td><code>{E(json.dumps(v, default=str)[:600])}</code></td></tr>"
                   for k, v in d.items())
    return f"<div class='scroll'><table>{rows}</table></div>"


def _page(title: str, intro: str, body: str, data: dict) -> str:
    blob = json.dumps(data, separators=(",", ":"), default=str).replace("</", "<\\/")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{E(title)}</title><style>{CSS}</style></head><body>"
            f"<main><h1>{E(title)}</h1>{intro}{body}<p class='meta'>Built read-only from evaluator-side records. No "
            f"internal reasoning, thought or explanation is generated; only recorded actions and their recorded "
            f"consequences are shown. The learner-visible observation is not stored in discovery trajectory records, "
            f"so no learner-visible view is available here.</p></main><script type='application/json' "
            f"id='replay-data'>{blob}</script><script>{VIEWER_JS}</script></body></html>")


# ------------------------------------------------------------------------------------------------ builders
def _match(trajs: list, run_id=None, learner_id=None, checkpoint=None, source=None) -> list:
    out = []
    for t in trajs:
        h = t["header"]
        if run_id is not None and h.get("run_id") != run_id and h.get("learner_id") != run_id:
            continue
        if learner_id is not None and h.get("learner_id") != learner_id and h.get("run_id") != learner_id:
            continue
        if checkpoint is not None and str(_ck_id(h.get("checkpoint"))) != str(checkpoint) and \
                str(_ck_n(h.get("checkpoint"))) != str(checkpoint):
            continue
        if source is not None and h.get("source") != source:
            continue
        out.append(t)
    return out


def discovery_page(x: dict, trajs: list) -> tuple[str, dict]:
    ext = x.get("extension") if isinstance(x.get("extension"), dict) else {}
    tl = ext.get("timeline") or {}
    occ = tl.get("first_occurrence") or {}
    rep = tl.get("first_deliberate_reproduction") or {}
    ver = ext.get("verification") or {}
    data, parts, found = {}, [], {"observed": False, "reproduction": False, "verification": bool(ver)}
    # evidence paths that are trajectory directories count as candidates too
    ev_dirs = [{"dir": str(p), "header": json.loads((Path(p) / "header.json").read_text())}
               for p in (x.get("evidence_paths") or []) if (Path(str(p)) / "header.json").is_file()
               and (Path(str(p)) / "trajectory.npz").is_file()]
    pool = ev_dirs + trajs
    obs = _match(pool, run_id=occ.get("run_id"), checkpoint=_ck_id(occ.get("checkpoint")),
                 source=occ.get("record_source")) if occ else []
    parts.append("<h2 id='observed'>1. Observed event (first occurrence)</h2>" + _kv_table(
        {k: occ.get(k) for k in ("run_id", "record_source", "checkpoint", "world", "tick", "agent_slot",
                                 "exact_transition")} if occ else {"first_occurrence": None}))
    if obs:
        d = load_window(obs[0]["dir"], occ.get("world"), occ.get("tick"))
        data["obs"] = d
        found["observed"] = True
        parts.append(_replay_block(["obs"], [f"observed: {d['header'].get('run_id')} world {d['world']}"],
                                   mark=occ.get("tick"), agent=occ.get("agent_slot")))
    else:
        parts.append(f"<div class='nf'>Trajectory record NOT FOUND for the observed event (looked for run "
                     f"{E(str(occ.get('run_id')))}, checkpoint {E(str(_ck_id(occ.get('checkpoint'))))}, source "
                     f"{E(str(occ.get('record_source')))} under the telemetry roots and the record's evidence paths)."
                     f"</div>")
    parts.append("<h2 id='reproduction'>2. Reliable reproduction</h2>" + _kv_table(
        {"first_deliberate_reproduction": rep or None,
         "first_competent_checkpoint": tl.get("first_competent_checkpoint"),
         "verification_interval": x.get("verification_interval"),
         "first_verified_checkpoint": x.get("first_verified_checkpoint")}))
    rp = _match(pool, learner_id=x.get("learner_id"), checkpoint=rep.get("checkpoint"), source="evaluation") \
        if rep.get("checkpoint") is not None else []
    if rp:
        d = load_window(rp[0]["dir"], 0, None)
        data["rep"] = d
        found["reproduction"] = True
        parts.append(_replay_block(["rep"], [f"reproduction: checkpoint {rep.get('checkpoint')} evaluation, world "
                                              f"{d['world']}"]))
    else:
        parts.append("<div class='nf'>Evaluation trajectory at the reproduction checkpoint NOT FOUND (no trajectory "
                     "record of this learner at that checkpoint); the interval above is the registry's record.</div>")
    parts.append("<h2 id='verification'>3. Independent verification evidence</h2>")
    parts.append(_kv_table({"verification_status": x.get("verification_status"), "verdict": ver.get("verdict"),
                            "first_independent_verification": tl.get("first_independent_verification"),
                            "evaluation_seed_commitment": x.get("evaluation_seed_commitment"),
                            "checkpoint_hash": x.get("checkpoint_hash"),
                            "prediction_accuracy": x.get("prediction_accuracy"),
                            "intervention_score": x.get("intervention_score"),
                            "generalization_score": x.get("generalization_score"),
                            "retention_score": x.get("retention_score")}))
    checks = ver.get("checks")
    if isinstance(checks, dict):
        checks = [dict(name=k, **(v if isinstance(v, dict) else {"value": v})) for k, v in checks.items()]
    if checks:
        cols = sorted({k for c in checks if isinstance(c, dict) for k in c})[:8]
        parts.append("<div class='scroll'><table><tr>" + "".join(f"<th>{E(c)}</th>" for c in cols) + "</tr>" + "".join(
            "<tr>" + "".join(f"<td>{E(json.dumps(c.get(k), default=str)[:200])}</td>" for k in cols) + "</tr>"
            for c in checks if isinstance(c, dict)) + "</table></div>")
    else:
        parts.append("<div class='nf'>No per-check verifier outcome is recorded in this registry record.</div>")
    ev = file_evidence(x.get("evidence_paths"))
    parts.append("<h3>Evidence files</h3>" + ("<div class='scroll'><table><tr><th>path</th><th>bytes</th><th>sha256"
                                               "</th><th>note</th></tr>" + "".join(
        f"<tr><td><code>{E(e['path'])}</code></td><td>{e.get('bytes', '')}</td><td><code>"
        f"{E(str(e.get('sha256', '')))}</code></td><td>{'MISSING' if e.get('missing') else E(e.get('kind', ''))}"
        f"</td></tr>" for e in ev) + "</table></div>" if ev else "<div class='nf'>No evidence paths recorded.</div>"))
    intro = (f"<p class='meta'>Discovery <code>{E(x['discovery_id'])}</code>, level {E(str(x.get('discovery_level')))},"
             f" learner {E(str(x.get('learner_id')))}, mechanism fingerprint "
             f"<code>{E(str(x.get('mechanism_fingerprint')))}</code>, status {E(str(x.get('verification_status')))}"
             f"{' (development data)' if ext.get('development') else ''}. Jump to <a href='#observed'>observed event"
             f"</a> | <a href='#reproduction'>reproduction</a> | <a href='#verification'>verification</a>.</p>")
    return _page(f"Discovery {x['discovery_id']}: evidence and replay", intro, "".join(parts), data), found


def _run_index(D) -> dict:
    return {r.run_id: r for r in D.runs if r.header is not None}


def _p2_obs(t) -> dict:
    ob = t["header"].get("observatory")
    return ob if isinstance(ob, dict) else {}


def _p2_table(ob: dict) -> str:
    """Recorded vs replayed per-world values of a Phase 2 replay record."""
    rows = (ob.get("check") or {}).get("per_world") or []
    if not rows:
        return ""
    body = "".join(
        f"<tr><td>{E(r['world_id'])}</td><td>{E(r.get('mtype') or '')}</td>"
        + "".join(f"<td>{E(str((r.get('recorded') or {}).get(k)))}</td><td>{E(str((r.get('replay') or {}).get(k)))}"
                  f"</td>" for k in ("caused", "return", "ep_len"))
        + f"<td>{'' if r.get('equal') is None else ('equal' if r['equal'] else 'DIFFERENT')}</td></tr>" for r in rows)
    return ("<div class='scroll'><table><tr><th>world</th><th>type</th><th>caused recorded</th><th>caused replay</th>"
            "<th>return recorded</th><th>return replay</th><th>ep_len recorded</th><th>ep_len replay</th><th></th></tr>"
            f"{body}</table></div>")


def _p2_title(t, arm_label: str) -> str:
    ob = _p2_obs(t)
    ck = ob.get("checkpoint") or {}
    return f"{arm_label} s{ob.get('seed')} @ {ck.get('transitions'):,} transitions" if isinstance(
        ck.get("transitions"), int) else f"{arm_label} s{ob.get('seed')}"


def build_phase2(D, out: Path, trajs: list) -> dict:
    """Pages for the Phase 2 replay records (visualization/phase2_replays.py): per held-out world, every arm at its
    final checkpoint side by side (seed 0, the same worlds); per arm, a representative failure (an ended arm with 0
    verified discoveries; an arm still running is IN PROGRESS, not a failure) with its initial and final checkpoints
    on every replayed world. Every page carries the Phase 2 labels, the record's mode (exact re-run of the recorded
    evaluation, or a CAM re-run) and the recorded per-world values beside the replay's."""
    from . import phase2 as P2
    exps = set(P2.experiments(D))
    mine = [t for t in trajs if _p2_obs(t).get("experiment_id") in exps]
    res = {"phase2": [], "failures": [], "comparisons": [], "runs": set()}
    if not mine:
        return res
    for exp in sorted(exps):
        st = P2.stats_for(D, exp)
        labs = P2.labels(D, exp, st)
        ts = [t for t in mine if _p2_obs(t).get("experiment_id") == exp]
        by_arm = defaultdict(list)
        for t in ts:
            by_arm[_p2_obs(t).get("arm")].append(t)
        lab_html = "<ul>" + "".join(f"<li>{E(x)}</li>" for x in labs) + "</ul>"
        sig = P2.declared_signal(st.arms)

        def arm_label(a):
            return st.arms[a].label if a in st.arms else str(a)

        def final_of(a, seed=0):
            c = [t for t in by_arm.get(a, []) if _p2_obs(t).get("seed") == seed]
            return max(c, key=lambda t: (_p2_obs(t).get("checkpoint") or {}).get("target") or -1) if c else None

        def initial_of(a, seed=0):
            c = [t for t in by_arm.get(a, []) if _p2_obs(t).get("seed") == seed and
                 (_p2_obs(t).get("checkpoint") or {}).get("target") == 0]
            return c[0] if c else None
        arms = [a for a in st.arms if a in by_arm] + sorted(a for a in by_arm if a not in st.arms)
        worlds = []
        for t in ts:
            for w in _p2_obs(t).get("worlds") or []:
                if w["alias"] not in [x["alias"] for x in worlds]:
                    worlds.append(w)
        (out / "phase2").mkdir(parents=True, exist_ok=True)
        # 1. per world: every arm's final checkpoint (seed 0), synchronised by tick
        for w in worlds:
            items, titles, data, notes = [], [], {}, []
            for a in arms:
                t = final_of(a)
                if t is None or w["alias"] not in (t["header"].get("aliases") or []):
                    continue
                k = f"p{len(items)}"
                data[k] = load_window(t["dir"], w["alias"], None)
                items.append(k)
                titles.append(_p2_title(t, arm_label(a)))
                notes.append(f"<li><b>{E(arm_label(a))}</b>: {E(_p2_obs(t).get('mode') or '')}; "
                             f"{E((_p2_obs(t).get('check') or {}).get('summary') or '')}</li>")
            if not items:
                continue
            name = f"phase2-world-{_safe(w['alias'])}.html"
            title = (f"Phase 2 held-out world {w['alias']} ({P2.type_label(w['mtype'], sig)}): every arm at its final "
                     "checkpoint, seed 0")
            intro = (f"<div class='card'><b>{E(exp)}: DEVELOPMENT DATA.</b>{lab_html}</div><p class='meta'>The same "
                     f"held-out world for every arm (WorldSet content sha256 "
                     f"<code>{E(str((ts[0]['header'].get('world_set') or {}).get('content_sha256')))}</code>), "
                     f"synchronised by tick. Per arm:</p><ul>{''.join(notes)}</ul>")
            (out / "phase2" / name).write_text(_page(title, intro, _replay_block(items, titles), data))
            ent = {"href": f"replays/phase2/{name}", "title": title}
            res["comparisons"].append(ent)
            res["phase2"].append(ent)
        # 2. per arm: initial vs final on every replayed world (the representative failure of an ended arm)
        for a in arms:
            A = st.arms.get(a)
            fin, ini = final_of(a), initial_of(a)
            if fin is None:
                continue
            runs = A.runs if A is not None else {}
            r0 = runs.get(0)
            res["runs"] |= {r.run_id for r in runs.values()}
            ended = A is not None and not A.in_progress
            rc = P2.registry_counts(D, exp)
            pair = [fin] if ini is None or ini is fin else [ini, fin]
            blocks, data = [], {}
            for w in worlds:
                ids, titles = [], []
                for x in pair:
                    if w["alias"] not in (x["header"].get("aliases") or []):
                        continue
                    k = f"b{len(data)}"
                    data[k] = load_window(x["dir"], w["alias"], None)
                    ids.append(k)
                    titles.append(f"{'initial weights' if (_p2_obs(x).get('checkpoint') or {}).get('target') == 0 else 'final'}"
                                  f": {_p2_title(x, arm_label(a))}")
                if ids:
                    blocks.append(f"<h2>World {E(w['alias'])}: {E(P2.type_label(w['mtype'], sig))}</h2>"
                                  + _replay_block(ids, titles) + _p2_table(_p2_obs(pair[-1])))
            if not blocks:
                continue
            status = ("ended with 0 verified discoveries" if ended else "IN PROGRESS (not a failure yet; latest "
                      "checkpoint replayed)")
            title = (f"Representative failure: {arm_label(a)} ({status})" if ended else
                     f"{arm_label(a)}: {status}")
            fails = [f"{f['kind']}: {f['message'][:200]}" for f in (r0.by_type("failure") if r0 else [])]
            intro = (f"<div class='card'><b>{E(exp)}: DEVELOPMENT DATA.</b>{lab_html}</div>"
                     f"<p class='meta'>Arm <b>{E(arm_label(a))}</b>, seed 0 (run {E(str(r0.run_id if r0 else '?'))},"
                     f" status {E(r0.status if r0 else '?')}). Verified discoveries in the experiment's registry: "
                     f"<b>{rc['verified_discoveries']}</b>. Failure classification: <b>unknown</b> (no recorded "
                     f"ruling). Recorded failure events: {E('; '.join(fails)) if fails else 'none'}. Replay mode: "
                     f"{E(_p2_obs(fin).get('mode') or '')}. Checkpoints sha256-checked against the run record: "
                     + ", ".join(f"<code>{E(str((_p2_obs(x).get('checkpoint') or {}).get('sha256'))[:16])}</code>"
                                 for x in pair) + ".</p>")
            name = f"phase2-arm-{_safe(a)}.html"
            (out / "phase2" / name).write_text(_page(title, intro, "".join(blocks), data))
            ent = {"run_id": r0.run_id if r0 else None, "family": A.family if A else None, "arm": a,
                   "status": r0.status if r0 else None, "href": f"replays/phase2/{name}", "title": title}
            res["failures"].append(ent)
            res["phase2"].append({"href": ent["href"], "title": title})
    return res


def build(D, out_dir, roots=None, extra_roots=()) -> dict:
    """Write discovery, failure and comparison pages under out_dir (report's replays/). Returns the link index:
    {"discoveries": {id: {href, observed, reproduction, verification}}, "failures": [...], "comparisons": [...],
     "phase2": [...], "trajectories": n}. Trajectory records are searched under the telemetry roots ('kind=path'
    labels allowed) and `extra_roots` (the Observatory's own replay directories)."""
    from .evidence import root_paths
    from .figures import adapter_tag, dedup_events, family, in_discovery_protocol, verified_for
    out = Path(out_dir)
    roots = root_paths(list(roots if roots is not None else D.telemetry_roots)) + [Path(r) for r in extra_roots or []]
    trajs = find_trajectories(roots)
    res = {"discoveries": {}, "failures": [], "comparisons": [], "phase2": [], "trajectories": len(trajs)}
    for x in D.verified_discoveries:
        page, found = discovery_page(x, trajs)
        (out / "discoveries").mkdir(parents=True, exist_ok=True)
        name = f"{_safe(x['discovery_id'])}.html"
        (out / "discoveries" / name).write_text(page)
        res["discoveries"][x["discovery_id"]] = {"href": f"replays/discoveries/{name}", **found}
    p2 = build_phase2(D, out, trajs)
    res["phase2"] = p2["phase2"]
    res["failures"] += p2["failures"]
    res["comparisons"] += p2["comparisons"]
    from . import phase2 as P2
    p2_exps = set(P2.experiments(D))
    trajs = [t for t in trajs if _p2_obs(t).get("experiment_id") not in p2_exps]     # Phase 2: pages above
    runs = _run_index(D)
    by_run = defaultdict(list)
    for t in trajs:
        by_run[t["header"].get("run_id")].append(t)
        if t["header"].get("learner_id") != t["header"].get("run_id"):
            by_run[t["header"].get("learner_id")].append(t)
    # representative failures: per architecture family and condition (a CAM adapter version is its own condition),
    # an ended discovery-protocol run with 0 verified discoveries
    seen_fam = {(x.get("family"), x.get("arm")) for x in p2["failures"]}
    for rid, r in sorted(runs.items()):
        fam = (family(r), r.header["condition"])
        if fam in seen_fam or r.end is None or not in_discovery_protocol(D, r) or dedup_events(verified_for(D, r)):
            continue
        ts = sorted(by_run.get(rid, []), key=lambda t: (_ck_n(t["header"].get("checkpoint")) or -1))
        entry = {"run_id": rid, "family": fam[0], "arm": fam[1], "status": r.status, "href": None,
                 "title": f"Representative failure: {rid} ({fam[0]}, {fam[1]}{adapter_tag(r)}) ended {r.status} with "
                          "0 verified discoveries"}
        seen_fam.add(fam)
        if ts:
            d = load_window(ts[-1]["dir"], 0, None)
            fails = [f"{f['kind']}: {f['message'][:200]}" for f in r.by_type("failure")]
            intro = (f"<p class='meta'>Run <code>{E(rid)}</code> ({E(fam[0])}{E(adapter_tag(r))}) ended {E(r.status)} "
                     f"(termination {E(str(r.end.get('termination_reason')))}) with <b>0 verified discoveries</b>. "
                     f"Failure classification: <b>unknown</b> (no recorded ruling). Recorded failure events: "
                     f"{E('; '.join(fails)) if fails else 'none'}. Replay of its latest trajectory record "
                     f"(checkpoint {E(json.dumps(d['header'].get('checkpoint')))}).</p>")
            name = f"failure-{_safe(rid)}.html"
            (out / "failures").mkdir(parents=True, exist_ok=True)
            (out / "failures" / name).write_text(_page(entry["title"], intro, _replay_block(
                ["f"], [f"{rid} world {d['world']}"]), {"f": d}))
            entry["href"] = f"replays/failures/{name}"
        res["failures"].append(entry)
    # side by side: each CAM condition (an adapter version is its own condition; never pooled) vs each baseline
    # condition on the same world set (equal content hash), latest checkpoint each
    by_ws = defaultdict(lambda: defaultdict(list))
    for t in trajs:
        r = runs.get(t["header"].get("run_id")) or runs.get(t["header"].get("learner_id"))
        ws = ((t["header"].get("world_set") or {}).get("content_sha256"))
        if r is None or ws is None:
            continue
        by_ws[ws][(family(r), r.header["condition"])].append((t, r))
    for ws, fams in sorted(by_ws.items()):
        for ck_, cams in sorted((k, v) for k, v in fams.items() if k[0] == "cam"):
            cam_t, cam_r = max(cams, key=lambda q: _ck_n(q[0]["header"].get("checkpoint")) or -1)
            _side_by_side(out, res, ws, cam_t, cam_r, fams, adapter_tag)
    return res


def _side_by_side(out, res, ws, cam_t, cam_r, fams, adapter_tag) -> None:
    for fam, lst in sorted(fams.items()):
        if fam[0] == "cam":
            continue
        bt, br = max(lst, key=lambda q: _ck_n(q[0]["header"].get("checkpoint")) or -1)
        a, b = load_window(cam_t["dir"], 0, None), load_window(bt["dir"], 0, None)
        name = f"compare-{_safe(cam_r.run_id)}-vs-{_safe(br.run_id)}.html"
        title = f"CAM {cam_r.run_id}{adapter_tag(cam_r)} vs {fam[0]} {br.run_id} on world set {ws[:12]}"
        intro = (f"<p class='meta'>Both trajectories ran on the same world set (content sha256 <code>{E(ws)}</code>),"
                 f" world index 0, synchronised by tick. CAM checkpoint {E(json.dumps(a['header']['checkpoint']))};"
                 f" {E(fam[0])} checkpoint {E(json.dumps(b['header']['checkpoint']))}.</p>")
        (out / "compare").mkdir(parents=True, exist_ok=True)
        (out / "compare" / name).write_text(_page(title, intro, _replay_block(
            ["a", "b"], [f"CAM{adapter_tag(cam_r)}: {cam_r.run_id}", f"{fam[0]}: {br.run_id}"]), {"a": a, "b": b}))
        res["comparisons"].append({"href": f"replays/compare/{name}", "title": title})
