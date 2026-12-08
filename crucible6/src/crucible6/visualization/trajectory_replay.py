"""Discovery replay and world inspector (directive 26.4, Part II, Part III section 23).

Recording happens EVALUATOR-SIDE (Part III section 3): `TrajectoryRecorder` reads the simulator state, which the
learner never sees, and keeps two physically separate streams:

* evaluator (PRIVILEGED, researcher only): the full world state each tick (terrain, matter, heat, agents, ledgers),
  per-tick events, the hidden law summary (reactions, species properties) and the evaluator's verification results;
* learner (LEARNER-VISIBLE): exactly what the learner received and produced: its observation tensors (grid
  [A, V, V, C], vec [A, D]), the declared reward, its action ids, its communication symbols, and outputs the learner
  itself exposes (policy distribution, value / predictions). Nothing derived from the state or params enters this
  stream: `record` builds it only from its `obs`, `actions`, `utter`, `reward` and `outputs` arguments.

A replay is a dict {"schema", "meta", "evaluator": packed, "learner": packed}; a packed stream is
{"index": {name: {dtype, shape, offset, nbytes}}, "data_gz_b64": ...} (exact little-endian arrays, gzip, base64), so
the raw tensors are exact. `viewer_html(replays)` writes one self-contained HTML page (no network) with play / pause /
step / speed / trajectory selection, a side-by-side comparison of two trajectories on equivalent worlds, and the world
inspector panels (action ids and parameter ranges from the configuration, artifacts, energy and material flows,
communication events, persistent discoveries) with privileged and learner-visible panels visually distinct.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json

import numpy as np

from .. import schema
from ..config import WorldConfig

REPLAY_SCHEMA = "crucible6.replay/1"
EVALUATOR_STATE_KEYS = ("cell_terrain", "cell_matter", "cell_heat", "agent_alive", "agent_pos", "agent_dir",
                        "agent_energy", "agent_carry", "agent_signal", "agent_last_action", "agent_last_ok",
                        "agent_last_denergy", "ledger_energy_in", "ledger_energy_out")
OPTIONAL_STATE_KEYS = ("cell_bond", "cell_excite", "cell_mark", "cell_record", "agent_utter")
LEARNER_KEYS = ("obs_grid", "obs_vec", "reward", "action", "symbols")


def _narrow(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind == "b":
        return a.astype(np.uint8)
    if a.dtype.kind in "iu" and a.size:
        lo, hi = int(a.min()), int(a.max())
        for dt in (np.uint8, np.int8, np.uint16, np.int16, np.int32):
            info = np.iinfo(dt)
            if info.min <= lo and hi <= info.max:
                return a.astype(dt)
        return a.astype(np.int64) if a.dtype.itemsize > 4 else a.astype(np.int32)
    if a.dtype.kind == "f":
        return a.astype(np.float32)
    return a


def pack(arrays: dict) -> dict:
    index, chunks, off = {}, [], 0
    for name in sorted(arrays):
        a = np.ascontiguousarray(_narrow(arrays[name]))
        b = a.astype(a.dtype.newbyteorder("<")).tobytes()
        pad = (-off) % 8
        if pad:
            chunks.append(b"\0" * pad)
            off += pad
        index[name] = {"dtype": a.dtype.name, "shape": list(a.shape), "offset": off, "nbytes": len(b)}
        chunks.append(b)
        off += len(b)
    raw = b"".join(chunks)
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    return {"index": index, "data_gz_b64": base64.b64encode(gz).decode(), "sha256": hashlib.sha256(raw).hexdigest()}


def unpack(packed: dict) -> dict:
    raw = gzip.decompress(base64.b64decode(packed["data_gz_b64"]))
    out = {}
    for name, e in packed["index"].items():
        out[name] = np.frombuffer(raw, dtype=np.dtype(e["dtype"]).newbyteorder("<"), count=int(np.prod(e["shape"])),
                                  offset=e["offset"]).reshape(e["shape"])
    return out


def action_table(cfg: WorldConfig) -> list:
    """[{id, type, arg, cost}] for every action id of the configuration (resolved, never assumed)."""
    costs = schema.action_cost_table(cfg)
    return [{"id": a, "type": schema.decode_action(cfg, a)[0], "arg": int(schema.decode_action(cfg, a)[1]),
             "cost": int(costs[a])} for a in range(schema.n_actions(cfg))]


def interface_meta(cfg: WorldConfig) -> dict:
    """Learner-interface facts from the configuration only (what a learner may legitimately know)."""
    sh = schema.obs_shapes(cfg)
    m3 = getattr(cfg, "m3", None)
    return {"schema_version": int(cfg.schema_version), "n_actions": schema.n_actions(cfg),
            "actions": action_table(cfg), "grid_channels": list(schema.obs_grid_channels(cfg)),
            "vec_fields": list(schema.obs_vec_fields(cfg)), "obs_shapes": {k: list(v) for k, v in sh.items()},
            "n_symbols": int(cfg.n_symbols),
            "utter_bandwidth": int(schema.utter_bandwidth(cfg)) if m3 is not None else 0,
            "parameter_ranges": {"physical_action_id": [0, schema.n_actions(cfg) - 1],
                                 "communication_symbol": [0, int(cfg.n_symbols)],
                                 "note": "communication_symbols: 0 = silent; v1/v2 worlds communicate through the "
                                         "EMIT(s) action ids; v3+ worlds through an utterance of utter_bandwidth "
                                         "symbols"},
            "view": int(cfg.view), "n_agents": int(cfg.n_agents), "height": int(cfg.height),
            "width": int(cfg.width), "n_species": int(cfg.chemistry.n_species), "v5": v5_interface(cfg)}


def v5_interface(cfg: WorldConfig) -> dict:
    """The v5 contract's view of this configuration (WS-LI env.observation.ObservationLayout and
    env.capabilities.action_space) when that code is present in this checkout; else a note saying so."""
    try:
        from ..env.capabilities import action_space
        from ..env.observation import ObservationLayout
    except ImportError:
        return {"available": False, "note": "v5 ObservationLayout / action_space not in this checkout (WS-LI c6/li-1 "
                                            "not merged); fields shown from schema.py's packed layout"}
    sp = action_space(cfg)
    return {"available": True, "fields": ObservationLayout(cfg).describe(),
            "action_space": {"n_physical": int(sp.n_physical), "names": list(sp.names),
                             "communication_bandwidth": int(sp.communication_bandwidth),
                             "n_symbols": int(sp.n_symbols), "channel": sp.channel}}


def privileged_laws(params: dict) -> dict:
    """Hidden law summary for the researcher panel (PRIVILEGED: never a learner input)."""
    p = {k: np.asarray(v) for k, v in params.items() if k != "seed"}
    out = {}
    for k in ("species_mass", "species_mu", "species_cond", "species_mobility"):
        if k in p:
            out[k] = p[k].tolist()
    if "rx_reactants" in p:
        R = p["rx_reactants"].shape[0]
        valid = p["rx_valid"] != 0 if "rx_valid" in p else np.ones(R, bool)       # jaxb padding
        out["reactions"] = [{"r": r, "reactants": p["rx_reactants"][r].tolist(),
                             "products": p["rx_products"][r].tolist(), "delta_e": int(p["rx_delta_e"][r]),
                             "activation": int(p["rx_activation"][r]), "catalyst": int(p["rx_catalyst"][r])}
                            for r in range(R) if valid[r]]
    if "src_species" in p:
        sv = p["src_valid"] != 0 if "src_valid" in p else np.ones(len(p["src_species"]), bool)
        out["sources"] = [{"species": int(s), "y": int(y), "x": int(x), "period": int(t)} for s, y, x, t, ok in
                          zip(p["src_species"], p["src_y"], p["src_x"], p["src_period"], sv) if ok]
    return out


def world_slice(batched: dict, b: int) -> dict:
    """World b of a batched (jaxb / VecEnv) state or params dict as numpy arrays, for the recorder and inspector
    (the jax backend adds one leading world axis to every field; schema.py)."""
    return {k: np.asarray(v)[b] for k, v in batched.items()}


class TrajectoryRecorder:
    """Evaluator-side recorder of one trajectory. Call record() once per tick BEFORE stepping (state_t, the
    observation the learner received at t, its action at t), then finish(final_state)."""

    def __init__(self, cfg: WorldConfig, params: dict, *, replay_id: str, title: str, label: str, learner: dict,
                 world: dict, verification: dict | None = None):
        self.cfg = cfg
        self.params = params
        self.meta = {"replay_id": replay_id, "title": title, "label": label, "learner": learner, "world": world,
                     "verification": verification or {"status": "none", "text": "No discovery verification is "
                                                      "attached to this trajectory."}}
        self.ev = {k: [] for k in EVALUATOR_STATE_KEYS}
        self.ev_opt = {}
        self.events = {"energy_in": [], "energy_out": [], "died": [], "ok": []}
        self.lr = {k: [] for k in LEARNER_KEYS}
        self.outputs = {}

    def _state(self, state: dict) -> None:
        for k in EVALUATOR_STATE_KEYS:
            self.ev[k].append(np.asarray(state[k]).copy())
        for k in OPTIONAL_STATE_KEYS:
            if k in state:
                self.ev_opt.setdefault(k, []).append(np.asarray(state[k]).copy())

    def record(self, state: dict, obs: dict, actions, reward=None, utter=None, outputs: dict | None = None,
               events: dict | None = None) -> None:
        self._state(state)
        A = self.cfg.n_agents
        acts = np.asarray(actions, np.int32).reshape(A)
        self.lr["obs_grid"].append(np.asarray(obs["grid"], np.float32).copy())
        self.lr["obs_vec"].append(np.asarray(obs["vec"], np.float32).copy())
        self.lr["action"].append(acts)
        self.lr["reward"].append(np.zeros(A, np.float32) if reward is None else np.asarray(reward, np.float32))
        if utter is not None:
            sym = np.asarray(utter, np.int32).reshape(A, -1)
        else:                                   # v1/v2: the EMIT(s) action id carries symbol s + 1 (0 = silent)
            sym = np.zeros((A, 1), np.int32)
            for i, a in enumerate(acts):
                t, arg = schema.decode_action(self.cfg, int(a))
                if t == "EMIT":
                    sym[i, 0] = arg + 1
        self.lr["symbols"].append(sym)
        for k, v in (outputs or {}).items():
            self.outputs.setdefault(k, []).append(np.asarray(v, np.float32).copy())
        if events is not None:
            for k in self.events:
                if k in events:
                    self.events[k].append(np.asarray(events[k]).copy())

    def finish(self, final_state: dict) -> dict:
        self._state(final_state)
        ev = {k: np.stack(v) for k, v in self.ev.items()}
        ev.update({k: np.stack(v) for k, v in self.ev_opt.items()})
        ev.update({f"event_{k}": np.stack(v) for k, v in self.events.items() if v})
        lr = {k: np.stack(v) for k, v in self.lr.items()}
        lr.update({f"out_{k}": np.stack(v) for k, v in self.outputs.items()})
        meta = dict(self.meta, interface=interface_meta(self.cfg), n_ticks=len(self.lr["action"]),
                    learner_outputs=sorted(self.outputs), privileged={"laws": privileged_laws(self.params)})
        return {"schema": REPLAY_SCHEMA, "meta": meta, "evaluator": pack(ev), "learner": pack(lr)}


# ------------------------------------------------------------------------------------------------ policies
class RandomActions:
    name = "uniform random actions (control, not a learner)"

    def __init__(self, cfg, seed: int):
        self.rng = np.random.default_rng(seed)
        self.n = schema.n_actions(cfg)
        self.A = cfg.n_agents

    def act(self, obs, first):
        return self.rng.integers(0, self.n, self.A).astype(np.int32), {}


class WaitOnly:
    name = "WAIT-only (scripted control, not a learner)"

    def __init__(self, cfg):
        self.A = cfg.n_agents

    def act(self, obs, first):
        return np.zeros(self.A, np.int32), {}


class PPOCheckpoint:
    """A trained learn.ppo_rnn checkpoint acting on its observations only; exposes its own outputs (policy
    distribution, value estimate). Read-only on the checkpoint file."""

    def __init__(self, cfg, seed: int, ckpt_bytes: bytes, hp: dict, sample_seed: int = 0):
        import jax
        from ..learn import PPOHParams, PPORNN
        self.jax = jax
        self.learner = PPORNN(cfg, int(seed), hp=PPOHParams(**hp))
        self.params = self.learner.load(ckpt_bytes)["params"]
        self.hidden = self.learner.initial_hidden(cfg.n_agents)
        self.key = jax.random.PRNGKey(sample_seed)
        self.name = f"ppo_rnn checkpoint (seed {seed})"

    def act(self, obs, first):
        import jax.numpy as jnp
        jax = self.jax
        self.key, k = jax.random.split(self.key)
        o = {"grid": jnp.asarray(obs["grid"], jnp.float32), "vec": jnp.asarray(obs["vec"], jnp.float32)}
        f = jnp.asarray(first, bool)
        h, logits, value = self.learner.apply(self.params, self.hidden, o, f)
        h2, action, _, _ = self.learner.policy_step(self.params, self.hidden, o, f, k)
        self.hidden = h2
        probs = np.asarray(jax.nn.softmax(logits, axis=-1), np.float32)
        return np.asarray(action, np.int32), {"policy_probs": probs, "value": np.asarray(value, np.float32)}


def rollout(cfg: WorldConfig, params: dict, state0: dict, policy, n_ticks: int, rec: TrajectoryRecorder,
            signal_mode: str = "intake") -> dict:
    """Reference-backend rollout driving `policy` with the learner's actual observation (env.observe on public
    params and the world-side solidity map); stops early when every agent is dead."""
    from .. import ref
    from ..env import cell_solid, observe, public_params, signal
    pub = public_params(params)
    state = state0
    first = np.ones(cfg.n_agents, bool)
    for _ in range(int(n_ticks)):
        obs = observe(np, cfg, pub, state, solid=cell_solid(np, cfg, params, state))
        obs = {k: np.asarray(v) for k, v in obs.items()}
        actions, outputs = policy.act(obs, first)
        nxt, ev = ref.step(cfg, params, state, actions)
        r = np.asarray(signal(np, cfg, signal_mode, state, nxt))
        rec.record(state, obs, actions, reward=r, outputs=outputs, events=ev)
        state = nxt
        first = np.zeros(cfg.n_agents, bool)
        if not np.any(np.asarray(state["agent_alive"]) > 0):
            break
    return rec.finish(state)


# ------------------------------------------------------------------------------------------------ viewer
VIEWER_CSS = """
:root{color-scheme:light;--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--priv:#dc3c3d;
--learn:#0aac23;--accent:#257de0}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0b0b0b;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:#303030;--accent:#338ced}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030}
body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main{max-width:1400px;margin:auto;padding:8px 16px}h1{font-size:18px;margin:4px 0}
.ctl{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;position:sticky;top:0;background:var(--bg);
padding:6px 0;border-bottom:1px solid var(--line);z-index:3}button,select,input{font:inherit;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px;margin-top:10px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px;min-width:0}
.panel.priv{border:2px solid var(--priv)}.panel.learn{border:2px solid var(--learn)}
.tag{display:inline-block;font-size:10.5px;font-weight:700;padding:1px 7px;border-radius:9px;color:#fff;margin-right:6px}
.tag.priv{background:var(--priv)}.tag.learn{background:var(--learn)}.tag.ctl{background:#666}
h3{font-size:13px;margin:2px 0 6px}canvas{image-rendering:pixelated;max-width:100%;border:1px solid var(--line)}
table{border-collapse:collapse;font-size:11.5px;width:100%}td,th{border:1px solid var(--line);padding:2px 4px;
text-align:left}.num{text-align:right;font-variant-numeric:tabular-nums}.scroll{max-height:260px;overflow:auto}
.meta{color:var(--ink2);font-size:11.5px}.warn{color:var(--priv);font-weight:600}.side{display:none}
.side.on{display:block}pre{white-space:pre-wrap;word-break:break-word;margin:0}
"""

VIEWER_JS = r"""
(async function(){
const R=JSON.parse(document.getElementById('replays').textContent);
async function gunzip(b64){const bin=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
 if(typeof DecompressionStream==='undefined')throw new Error('this browser lacks DecompressionStream (gzip)');
 const s=new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'));return await new Response(s).arrayBuffer();}
const TA={uint8:Uint8Array,int8:Int8Array,uint16:Uint16Array,int16:Int16Array,int32:Int32Array,float32:Float32Array,int64:BigInt64Array};
async function unpackPart(p){const buf=await gunzip(p.data_gz_b64);const o={};for(const[k,e]of Object.entries(p.index)){
 const T=TA[e.dtype];const n=e.shape.reduce((a,b)=>a*b,1);let arr=new T(buf,e.offset,n);if(T===BigInt64Array)arr=Float64Array.from(arr,Number);
 o[k]={a:arr,s:e.shape};}return o;}
function at(x,idx){let off=0,st=1;for(let i=x.s.length-1;i>=0;i--){off+=(idx[i]||0)*st;st*=x.s[i];}return x.a[off];}
function slice(x,t){const per=x.a.length/x.s[0];return x.a.subarray(t*per,(t+1)*per);}
const D=[];for(const r of R){try{D.push({m:r.meta,ev:await unpackPart(r.evaluator),lr:await unpackPart(r.learner)});}
 catch(e){document.getElementById('err').textContent='Cannot decode replays: '+e.message;return;}}
const $=id=>document.getElementById(id);
const selA=$('trajA'),selB=$('trajB'),selAg=$('agent'),selCh=$('chan'),slider=$('tick'),speed=$('speed');
D.forEach((d,i)=>{selA.add(new Option(d.m.title,i));selB.add(new Option(d.m.title,i));});
selB.add(new Option('(no comparison)',-1),0);selB.value=-1;
let t=0,timer=null;
function cur(){return D[+selA.value];}
function setup(){const d=cur(),I=d.m.interface;selAg.innerHTML='';for(let a=0;a<I.n_agents;a++)selAg.add(new Option('agent '+a,a));
 selCh.innerHTML='';I.grid_channels.forEach((c,i)=>selCh.add(new Option(i+': '+c,i)));
 slider.max=d.m.n_ticks-1;t=Math.min(t,d.m.n_ticks-1);slider.value=t;staticInfo();draw();}
const TER=['#e9e4d8','#5b5b5b','#a07850'];
function drawWorld(cv,d,tt,ag){const ev=d.ev,H=d.m.interface.height,W=d.m.interface.width,K=d.m.interface.n_species,V=d.m.interface.view;
 const z=Math.max(6,Math.floor(Math.min(420,cv.parentElement.clientWidth-20)/W));cv.width=W*z;cv.height=H*z;const g=cv.getContext('2d');
 const ter=slice(ev.cell_terrain,tt),mat=slice(ev.cell_matter,tt),heat=slice(ev.cell_heat,tt);
 const mode=$('overlay').value;let hmax=1;for(const v of heat)hmax=Math.max(hmax,v);
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){const i=y*W+x;g.fillStyle=TER[ter[i]]||'#f0f';g.fillRect(x*z,y*z,z,z);
  if(mode==='matter'){let m=0;for(let k=0;k<K;k++)m+=mat[i*K+k];if(m>0){g.fillStyle=`rgba(37,125,224,${Math.min(0.9,0.15+Math.log2(1+m)/7)})`;g.fillRect(x*z,y*z,z,z);}}
  else if(mode==='heat'){const h=heat[i];if(h>0){g.fillStyle=`rgba(236,70,71,${Math.min(0.85,Math.log2(1+h)/Math.log2(1+hmax))})`;g.fillRect(x*z,y*z,z,z);}}
  else if(mode.startsWith('sp')){const k=+mode.slice(2);const m=mat[i*K+k];if(m>0){g.fillStyle=`rgba(0,138,23,${Math.min(0.9,0.2+Math.log2(1+m)/6)})`;g.fillRect(x*z,y*z,z,z);}}}
 const A=d.m.interface.n_agents;const DIRS=[[-1,0],[0,1],[1,0],[0,-1]];
 for(let a=0;a<A;a++){const alive=at(ev.agent_alive,[tt,a]);const py=at(ev.agent_pos,[tt,a,0]),px=at(ev.agent_pos,[tt,a,1]),dr=at(ev.agent_dir,[tt,a]);
  g.fillStyle=alive?(a==ag?'#f47230':'#191919'):'#bbbbbb';const cx=px*z+z/2,cy=py*z+z/2,[dy,dx]=DIRS[dr];
  g.beginPath();g.moveTo(cx+dx*z*0.55,cy+dy*z*0.55);g.lineTo(cx-dy*z*0.4-dx*z*0.3,cy+dx*z*0.4-dy*z*0.3);g.lineTo(cx+dy*z*0.4-dx*z*0.3,cy-dx*z*0.4-dy*z*0.3);g.closePath();g.fill();
  if(a==ag&&alive){const c=(V-1)/2;const f=DIRS[dr],r=DIRS[(dr+1)%4];g.strokeStyle='#f47230';g.lineWidth=2;g.beginPath();
   const corner=(i,j)=>[px+(c-i)*f[1]+(j-c)*r[1],py+(c-i)*f[0]+(j-c)*r[0]];
   const pts=[corner(-0.5,-0.5),corner(-0.5,V-0.5),corner(V-0.5,V-0.5),corner(V-0.5,-0.5)];
   pts.forEach((p,k)=>{const X=(p[0]+0.5)*z,Y=(p[1]+0.5)*z;k?g.lineTo(X,Y):g.moveTo(X,Y);});g.closePath();g.stroke();}}}
function drawObs(cv,d,tt,ag,ch){const lr=d.lr,I=d.m.interface,V=I.view,C=I.grid_channels.length,z=Math.floor(Math.min(36,(cv.parentElement.clientWidth-20)/V));
 cv.width=V*z;cv.height=V*z;const g=cv.getContext('2d');const per=V*V*C,A=I.n_agents;const base=(tt*A+ag)*per;let mx=1e-9;
 for(let i=0;i<V*V;i++)mx=Math.max(mx,Math.abs(lr.obs_grid.a[base+i*C+ch]));
 for(let i=0;i<V;i++)for(let j=0;j<V;j++){const v=lr.obs_grid.a[base+(i*V+j)*C+ch];const q=Math.abs(v)/mx;
  g.fillStyle=`rgba(10,172,35,${0.05+0.9*q})`;g.fillRect(j*z,i*z,z,z);g.fillStyle='#191919';g.font=Math.max(8,z/3.2)+'px sans-serif';
  if(z>=24)g.fillText(v===0?'0':v.toFixed(2),j*z+2,i*z+z/2+3);}
 g.strokeStyle='#f47230';g.lineWidth=2;const c=(V-1)/2;g.strokeRect(c*z,c*z,z,z);}
function name(d,a){const e=d.m.interface.actions[a];return e?`${a} ${e.type}${['GRASP','RELEASE','EMIT','ATTACH','DETACH','MARK','TRANSFER_M','MEASURE'].includes(e.type)?'('+e.arg+')':''}`:String(a);}
function panelText(d,tt,ag,pre){const I=d.m.interface,ev=d.ev,lr=d.lr,K=I.n_species,T=d.m.n_ticks;
 const vec=slice(lr.obs_vec,tt).subarray(ag*I.vec_fields.length,(ag+1)*I.vec_fields.length);
 $(pre+'shape').textContent=`grid [${I.obs_shapes.grid}] (all agents: [${lr.obs_grid.s.slice(1)}]), vec [${I.obs_shapes.vec}] float32; channel ${I.grid_channels[+selCh.value]}`;
 $(pre+'vec').innerHTML='<tr><th>vec field</th><th>value</th></tr>'+I.vec_fields.map((f,i)=>`<tr><td>${f}</td><td class=num>${vec[i].toFixed(4)}</td></tr>`).join('');
 const a=at(lr.action,[tt,ag]),sym=[...slice(lr.symbols,tt).subarray(ag*lr.symbols.s[2],(ag+1)*lr.symbols.s[2])];
 let out=`<tr><td>action (learner output)</td><td>${name(d,a)}</td></tr><tr><td>symbols (learner output)</td><td>${sym.join(',')} ${sym.every(s=>s==0)?'(silent)':''}</td></tr>`+
  `<tr><td>declared reward received</td><td class=num>${at(lr.reward,[tt,ag]).toFixed(4)}</td></tr>`;
 if(lr.out_value)out+=`<tr><td>value estimate (learner output)</td><td class=num>${at(lr.out_value,[tt,ag]).toFixed(3)}</td></tr>`;
 if(lr.out_policy_probs){const n=lr.out_policy_probs.s[2];const p=[];for(let i=0;i<n;i++)p.push([at(lr.out_policy_probs,[tt,ag,i]),i]);p.sort((x,y)=>y[0]-x[0]);
  out+=`<tr><td>policy (learner output, top 3)</td><td>${p.slice(0,3).map(([q,i])=>name(d,i)+' '+q.toFixed(2)).join('; ')}</td></tr>`;}
 $(pre+'act').innerHTML=out;
 const e0=at(ev.agent_energy,[tt,ag]),e1=at(ev.agent_energy,[Math.min(tt+1,T),ag]);
 const c0=[],c1=[];for(let k=0;k<K;k++){c0.push(at(ev.agent_carry,[tt,ag,k]));c1.push(at(ev.agent_carry,[Math.min(tt+1,T),ag,k]));}
 $(pre+'priv').innerHTML=`<tr><td>alive</td><td>${at(ev.agent_alive,[tt,ag])}</td></tr><tr><td>position (y,x), dir</td><td>${at(ev.agent_pos,[tt,ag,0])},${at(ev.agent_pos,[tt,ag,1])}, ${at(ev.agent_dir,[tt,ag])}</td></tr>`+
  `<tr><td>energy t -> t+1 (exact)</td><td class=num>${e0} -> ${e1} (${e1-e0>=0?'+':''}${e1-e0})</td></tr><tr><td>carry t -> t+1</td><td>[${c0}] -> [${c1}]</td></tr>`+
  `<tr><td>action succeeded (t+1)</td><td>${at(ev.agent_last_ok,[Math.min(tt+1,T),ag])}</td></tr>`+
  `<tr><td>world energy in / out (ledger, t+1)</td><td class=num>${at(ev.ledger_energy_in,[Math.min(tt+1,T)])} / ${at(ev.ledger_energy_out,[Math.min(tt+1,T)])}</td></tr>`;
 const W=20;const before={},after={};for(let s=Math.max(0,tt-W);s<tt;s++){const x=at(lr.action,[s,ag]);before[x]=(before[x]||0)+1;}
 for(let s=tt;s<Math.min(T,tt+W);s++){const x=at(lr.action,[s,ag]);after[x]=(after[x]||0)+1;}
 const keys=[...new Set([...Object.keys(before),...Object.keys(after)])].sort((x,y)=>x-y);
 $(pre+'beh').innerHTML='<tr><th>action</th><th>previous '+W+'</th><th>next '+W+'</th></tr>'+keys.map(k=>`<tr><td>${name(d,+k)}</td><td class=num>${before[k]||0}</td><td class=num>${after[k]||0}</td></tr>`).join('');
 const pe=$(pre+'pred');if(lr.out_value){let ret=0,g=1;for(let s=tt;s<T;s++){ret+=g*at(lr.reward,[s,ag]);g*=0.99;if(!at(ev.agent_alive,[s+1,ag]))break;}
  const v=at(lr.out_value,[tt,ag]);pe.innerHTML=`<tr><td>value estimate</td><td class=num>${v.toFixed(3)}</td></tr><tr><td>realised discounted return (gamma 0.99, truncated at replay end)</td><td class=num>${ret.toFixed(3)}</td></tr><tr><td>error</td><td class=num>${(v-ret).toFixed(3)}</td></tr>`;}
 else pe.innerHTML='<tr><td>NOT MEASURED: this policy exposes no predictions of consequences.</td></tr>';}
function drawSpark(cv,d,tt,ag){const T=d.m.n_ticks,ev=d.ev;cv.width=Math.min(420,cv.parentElement.clientWidth-20);cv.height=70;const g=cv.getContext('2d');
 let mx=1;for(let s=0;s<=T;s++)mx=Math.max(mx,at(ev.agent_energy,[s,ag]));g.strokeStyle='#257de0';g.beginPath();
 for(let s=0;s<=T;s++){const x=s/T*cv.width,y=cv.height-4-at(ev.agent_energy,[s,ag])/mx*(cv.height-8);s?g.lineTo(x,y):g.moveTo(x,y);}g.stroke();
 g.strokeStyle='#f47230';g.beginPath();g.moveTo(tt/T*cv.width,0);g.lineTo(tt/T*cv.width,cv.height);g.stroke();}
function staticInfo(){const d=cur(),I=d.m.interface;
 $('meta').innerHTML=`<b>${d.m.title}</b> | ${d.m.label} | learner: ${d.m.learner.description||''} | world: ${d.m.world.description||''} | ${d.m.n_ticks} ticks`;
 $('actions').innerHTML='<tr><th>id</th><th>type</th><th>arg</th><th>cost</th></tr>'+I.actions.map(a=>`<tr><td>${a.id}</td><td>${a.type}</td><td>${a.arg}</td><td>${a.cost}</td></tr>`).join('');
 $('ranges').textContent=JSON.stringify(I.parameter_ranges)+' | n_symbols '+I.n_symbols+', utter bandwidth '+I.utter_bandwidth;
 const V5=I.v5||{};$('v5').innerHTML=V5.available?'<tr><th>field</th><th>status</th><th>grid channels / shape</th><th>vec entries / shape</th></tr>'+
  Object.entries(V5.fields).map(([f,x])=>x.status==='ABSENT'?`<tr><td>${f}</td><td>ABSENT</td><td colspan=2>${x.reason}</td></tr>`:
  `<tr><td>${f}</td><td>PRESENT</td><td>${(x.grid_channels||[]).join(', ')} ${x.grid_shape?'['+x.grid_shape+']':''}</td><td>${(x.vec_entries||[]).join(', ')} ${x.vec_shape?'['+x.vec_shape+']':''}</td></tr>`).join(''):
  `<tr><td>${V5.note||'v5 layout unavailable'}</td></tr>`;
 const L=d.m.privileged.laws;$('laws').innerHTML='<tr><th>r</th><th>reactants</th><th>products</th><th>delta_e</th><th>activation</th><th>catalyst</th></tr>'+(L.reactions||[]).map(r=>`<tr><td>${r.r}</td><td>[${r.reactants}]</td><td>[${r.products}]</td><td>${r.delta_e}</td><td>${r.activation}</td><td>${r.catalyst}</td></tr>`).join('');
 const ev=d.ev,T=d.m.n_ticks,A=I.n_agents;let comm=[];for(let s=0;s<T;s++)for(let a=0;a<A;a++){const sy=[...slice(d.lr.symbols,s).subarray(a*d.lr.symbols.s[2],(a+1)*d.lr.symbols.s[2])];if(sy.some(x=>x>0))comm.push(`t${s} agent ${a}: ${sy.join(',')}`);}
 $('comm').textContent=comm.length?comm.slice(0,200).join('\n'):'No communication events (every symbol 0 = silent).';
 const arts=['cell_bond','cell_mark','cell_record'].filter(k=>ev[k]);$('arts').textContent=arts.length?arts.map(k=>{const x=slice(ev[k],T);let n=0;for(const v of x)if(v)n++;return `${k}: ${n} non-zero entries at the end`;}).join('\n'):
  'This configuration has no artifact state (v'+I.schema_version+' world: no bonds, marks or records). Agent-created artifacts: none possible here.';
 let flows=[];let mtot0=0,mtot1=0;const m0=slice(ev.cell_matter,0),m1=slice(ev.cell_matter,T);for(const v of m0)mtot0+=v;for(const v of m1)mtot1+=v;
 flows.push(`world ledger energy in/out at end: ${at(ev.ledger_energy_in,[T])} / ${at(ev.ledger_energy_out,[T])}`);flows.push(`matter units in cells: ${mtot0} -> ${mtot1}`);
 let ae0=0,ae1=0;for(let a=0;a<A;a++){ae0+=at(ev.agent_energy,[0,a]);ae1+=at(ev.agent_energy,[T,a]);}flows.push(`agent energy total: ${ae0} -> ${ae1}`);
 $('flows').textContent=flows.join('\n');$('verif').textContent=JSON.stringify(d.m.verification,null,1);
 $('disc').textContent=d.m.discoveries||'Persistent discoveries in this world: none registered (0 verified discoveries).';}
function draw(){const d=cur(),ag=+selAg.value||0,ch=+selCh.value||0;$('tlabel').textContent=`t = ${t} / ${d.m.n_ticks-1}`;
 drawWorld($('world'),d,t,ag);drawObs($('obs'),d,t,ag,ch);panelText(d,t,ag,'a_');drawSpark($('spark'),d,t,ag);
 const b=+selB.value;$('sideB').classList.toggle('on',b>=0);
 if(b>=0){const db=D[b];const tb=Math.min(t,db.m.n_ticks-1);$('bmeta').textContent=db.m.title+' | '+db.m.label+(tb<t?` (ended at t=${db.m.n_ticks-1})`:'');
  drawWorld($('worldB'),db,tb,ag);drawObs($('obsB'),db,tb,ag,ch);panelText(db,tb,ag,'b_');}}
function play(){if(timer){clearInterval(timer);timer=null;$('play').textContent='Play';return;}$('play').textContent='Pause';
 timer=setInterval(()=>{const d=cur();if(t>=d.m.n_ticks-1){play();return;}t++;slider.value=t;draw();},1000/(+speed.value));}
$('play').onclick=play;$('next').onclick=()=>{t=Math.min(cur().m.n_ticks-1,t+1);slider.value=t;draw();};
$('prev').onclick=()=>{t=Math.max(0,t-1);slider.value=t;draw();};slider.oninput=()=>{t=+slider.value;draw();};
speed.onchange=()=>{if(timer){play();play();}};selA.onchange=setup;selB.onchange=draw;selAg.onchange=draw;selCh.onchange=draw;$('overlay').onchange=draw;
setup();})();
"""


def _learner_block(pre: str) -> str:
    return (f"<div class='panel learn'><h3><span class='tag learn'>LEARNER-VISIBLE</span>observation window (raw "
            f"tensor)</h3><canvas id='{'obs' if pre == 'a_' else 'obsB'}'></canvas><div class='meta' id='{pre}shape'>"
            f"</div><div class='scroll'><table id='{pre}vec'></table></div></div>"
            f"<div class='panel learn'><h3><span class='tag learn'>LEARNER-VISIBLE</span>actions, symbols, reward, "
            f"learner outputs</h3><table id='{pre}act'></table><h3>Predicted vs actual consequences</h3>"
            f"<table id='{pre}pred'></table><h3>Subsequent behaviour (own actions)</h3><div class='scroll'>"
            f"<table id='{pre}beh'></table></div></div>"
            f"<div class='panel priv'><h3><span class='tag priv'>PRIVILEGED</span>actual consequences (evaluator)</h3>"
            f"<table id='{pre}priv'></table></div>")


def viewer_html(replays: list, title: str = "Crucible discovery replay and world inspector") -> str:
    for r in replays:
        if r.get("schema") != REPLAY_SCHEMA:
            raise ValueError("not a crucible6.replay/1 record")
    data = json.dumps(replays, sort_keys=True, separators=(",", ":")).replace("</", "<\\/")
    E = html.escape
    k = replays[0]["meta"]["interface"]["n_species"] if replays else 0
    overlay = "".join(f"<option value='sp{i}'>species {i}</option>" for i in range(k))
    return (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>{E(title)}</title><style>{VIEWER_CSS}</style></head>"
        f"<body><header><h1>{E(title)}</h1><div class='meta'>Researcher tool. "
        "<span class='tag priv'>PRIVILEGED</span> panels show simulator state the learner never receives. "
        "<span class='tag learn'>LEARNER-VISIBLE</span> panels show only what the learner received or produced "
        "(recorded separately, evaluator-side). No internal reasoning is shown or generated.</div>"
        "<div class='meta warn' id='err'></div></header><main>"
        "<div class='ctl'><label>trajectory <select id='trajA'></select></label><label>compare with "
        "<select id='trajB'></select></label><button id='prev'>Step -</button><button id='play'>Play</button>"
        "<button id='next'>Step +</button><label>speed <select id='speed'><option>2</option><option selected>5"
        "</option><option>10</option><option>25</option></select> ticks/s</label><input type='range' id='tick' "
        "min='0' value='0' style='width:220px'><span id='tlabel'></span><label>agent <select id='agent'></select>"
        "</label><label>obs channel <select id='chan'></select></label><label>world overlay <select id='overlay'>"
        f"<option value='matter'>matter (all species)</option><option value='heat'>heat</option>{overlay}"
        "<option value='none'>terrain only</option></select></label></div><div class='meta' id='meta'></div>"
        "<div class='grid'><div class='panel priv'><h3><span class='tag priv'>PRIVILEGED</span>actual world state "
        "(researcher only)</h3><canvas id='world'></canvas><div class='meta'>agent energy over time (exact, "
        "evaluator)</div><canvas id='spark'></canvas></div>" + _learner_block("a_") + "</div>"
        "<div class='side' id='sideB'><h3>Comparison trajectory (equivalent world)</h3><div class='meta' id='bmeta'>"
        "</div><div class='grid'><div class='panel priv'><h3><span class='tag priv'>PRIVILEGED</span>world state"
        "</h3><canvas id='worldB'></canvas></div>" + _learner_block("b_") + "</div></div>"
        "<h2 style='font-size:15px;margin-top:18px'>World inspector</h2><div class='grid'>"
        "<div class='panel learn'><h3><span class='tag learn'>LEARNER INTERFACE</span>action ids and parameter "
        "ranges (resolved from the configuration)</h3><div class='meta' id='ranges'></div><div class='scroll'>"
        "<table id='actions'></table></div><h3>v5 observation fields (learner interface)</h3><div class='scroll'>"
        "<table id='v5'></table></div></div>"
        "<div class='panel priv'><h3><span class='tag priv'>PRIVILEGED</span>hidden laws (reactions)</h3>"
        "<div class='scroll'><table id='laws'></table></div></div>"
        "<div class='panel priv'><h3><span class='tag priv'>PRIVILEGED</span>energy and material flows</h3>"
        "<pre id='flows' class='meta'></pre><h3>Agent-created artifacts and dependencies</h3><pre id='arts' "
        "class='meta'></pre></div>"
        "<div class='panel'><h3><span class='tag ctl'>EVENTS</span>communication events</h3><pre id='comm' "
        "class='meta scroll'></pre></div>"
        "<div class='panel priv'><h3><span class='tag priv'>EVALUATOR</span>verification results and persistent "
        "discoveries</h3><pre id='verif' class='meta'></pre><pre id='disc' class='meta'></pre></div></div>"
        f"</main><script type='application/json' id='replays'>{data}</script><script>{VIEWER_JS}</script>"
        "</body></html>")
