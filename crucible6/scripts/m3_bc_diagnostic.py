"""M3 (B)(i): behaviour-cloning CAPACITY DIAGNOSTIC on F2 L1i-r (lead D6-57 / D6-58; plan: EL_M3_pilots.md
section 13, committed before the run).

DIAGNOSTIC ONLY - NOT TRACK A EVIDENCE.
* Isolation (Track D rule).
  * The clones, their data and their weights never initialise, warm-start or distil into any Track A learner, and
    they are never an L-test arm.
  * Every run directory this script writes carries meta {"diagnostic_only": true, "label": LABEL}.
    m3_pilot.refuse_diagnostic refuses such runs in train --continue-finished, evaluate_run and learner_from_meta, and hence in
    m3_l3_score.
  * Every clone checkpoint header carries "diagnostic_clone", so it never loads into a registered PopLearner.
* (i-b)'s privileged inputs are the Track D expert's design knowledge: the fuel species and the option's unit count.
  They are built only here, only with the explicit flag --diagnostic-privileged, and m3_pilot refuses that flag.

Teacher.
* The Track D pair: ref.trackd_l1i Expert = the assay body, slot 0; Novice = slot 1.
* The channel is cut: receivers are silent, as in the no-channel arm.
* The expert's naming is switched off, so the teacher's symbols are silence, which is the clones' symbol target. The
  "speaking" teacher (as in run_pair) is run only to check that driving the functional env reproduces
  trackd_l1i.run_pair.
* The teacher is driven through the SAME functional env the learners are trained and evaluated in
  (make_functional_v3, team_intake, sequential order, silence frames: evaluate_run's C0 for the no-channel arm). The
  recorded observations are therefore exactly the learners' observations.

Student.
* m3_pilot's no-channel PopLearner: independent groups, one FactorisedActorCriticGRU per slot, m3_pilot.HP (conv 8,
  GRU 128, vec 64).
* (i-a) uses the observation only. (i-b) appends the privileged inputs to vec.
* Training is recurrent cross-entropy on the teacher's action over full first episodes (hidden state reset at t = 0,
  dead ticks masked), plus cross-entropy of every symbol head against silence.
* Adam 3e-4, global-norm clip 0.5, batch 16 episodes, 3,000 steps per body, seed 0.

Read-outs (frozen in section 13).
* Closed-loop rollouts on the 128 validation worlds: evaluate_run's C0 for the no-channel arm, re-implemented here so
  that (i-b) can take its extra inputs. It is checked to reproduce evaluate_run exactly on a registered checkpoint
  (check-evaluator). There are 2 sampled repeats with keys 1000 + e; a greedy rollout is reported, not read.
* Teacher-forced action-match accuracy and per-step cross-entropy on the HELD-OUT expert trajectories: the first 32
  validation worlds, never trained on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

FAMILY, LEVEL = "F2_assay_novice", "L1i-r"
LABEL = "diagnostic, not Track A evidence"
PRIV_FLAG = "--diagnostic-privileged"
N_TRAIN, N_HELDOUT = 256, 32          # the first 256 training-pool worlds; the first 32 validation-pool worlds
STEPS, BATCH, LR, CLIP, SEED = 3000, 16, 3e-4, 0.5, 0
L_BUCKET = 64                         # batch sequences padded to a multiple of this (few compiled shapes)
EVAL_EPISODES = 2
OUT = Path("/workspace/crucible6-runs/m3-pilots/bc")
EXPERT_CUT = 509.0                    # Track D expert (assay body), channel cut, validation (trackd_split.json)
THRESH = {"rl": 255.0, "low": 51.0, "tf_repr": 0.6, "tf_shift": 0.8}
NAV_IDS = [0, 0, 0]                   # set below from schema: MOVE, TURN_L, TURN_R (D6-60 navigation class)


def _nav_ids():
    from crucible6 import schema
    return [schema.A_MOVE, schema.A_TURN_L, schema.A_TURN_R]


NAV_IDS = _nav_ids()


class DiagnosticFlagRequired(PermissionError):
    pass


# ------------------------------------------------------------------------------------------------ context
def ctx():
    import m3_families as MF
    import m3_pilot as MP
    cfg = MF.pilot_cfg(FAMILY, LEVEL)
    tr, va = MP.pools(FAMILY, LEVEL, train=True)
    return cfg, tr, va


def subpool(pool, idx):
    from crucible6.env.pool import WorldPool
    idx = list(idx)
    return WorldPool(pool.cfg, [pool.seeds[i] for i in idx], [pool.params[i] for i in idx],
                     [pool.states[i] for i in idx], [pool.summaries[i] for i in idx] if pool.summaries else [])


def privileged_features(cfg, pool, *, diagnostic_privileged: bool = False) -> np.ndarray:
    """(i-b) only: the Track D expert's design knowledge per world: one-hot fuel species, then units / 2 (units are 1
    or 2 on L1i-r). Refused without the explicit diagnostic-only flag."""
    if not diagnostic_privileged:
        raise DiagnosticFlagRequired(f"privileged inputs are diagnostic-only: pass {PRIV_FLAG} explicitly")
    from crucible6.ref import trackd_l1i as TD
    out = []
    for p, s0 in zip(pool.params, pool.states):
        fuel, units = TD.fuel_option(cfg, p, s0)
        n = int(np.asarray(p["species_mass"]).shape[0])
        out.append(np.concatenate([np.eye(n, dtype=np.float32)[fuel], [units / 2.0]]).astype(np.float32))
    return np.stack(out)


def clone_learner(cfg, clone: str, n_extra: int = 0, *, diagnostic_privileged: bool = False):
    """The no-channel arm's PopLearner (m3_pilot.learner, seed SEED). Its header is marked "diagnostic_clone", so
    its checkpoints never load into a registered learner. (i-b) widens vec by the privileged inputs (flag
    required)."""
    import m3_pilot as MP
    if clone not in ("ia", "ib"):
        raise ValueError(clone)
    if clone == "ib" and not diagnostic_privileged:
        raise DiagnosticFlagRequired(f"clone (i-b) is diagnostic-only: pass {PRIV_FLAG} explicitly")
    PL = MP.learner(cfg, "nochannel", SEED, 1)
    mark = {"label": LABEL, "clone": clone}
    if clone == "ib":
        PL.vec_dim += int(n_extra)
        mark["privileged_inputs"] = {"n_extra": int(n_extra), "fields": "one-hot fuel species, units / 2"}
    base = PL.header
    PL.header = lambda: dict(base(), diagnostic_clone=mark)
    return PL


def _augment(obs, extra):
    import jax.numpy as jnp
    if extra is None:
        return obs
    W, A = obs["vec"].shape[:2]
    e = jnp.broadcast_to(jnp.asarray(extra, jnp.float32)[:, None], (W, A, extra.shape[-1]))
    return {"grid": obs["grid"], "vec": jnp.concatenate([jnp.asarray(obs["vec"], jnp.float32), e], -1)}


# ------------------------------------------------------------------------------------------------ teacher data
def collect(cfg, pool, speak: bool = False, record: bool = True, log=print) -> dict:
    """Drive the Track D pair (channel cut) through make_functional_v3 on every pool world (slot w = world w),
    first world episode. Returns per-world chem / ticks and, with record, the observations, actions and alive masks
    per tick (float16 observations)."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.env.vecenv import make_functional_v3
    from crucible6.gen import m3levels
    from crucible6.ref import trackd_l1i as TD
    W, A, T = len(pool), cfg.n_agents, cfg.horizon
    fe = make_functional_v3(cfg, pool, W, "team_intake", T, order="sequential")
    Bo, Bw = schema.obs_bandwidth(cfg), fe.utter_bandwidth

    def silence(sent):
        return jnp.zeros((W, A, A, Bo), jnp.int32)
    step = jax.jit(lambda es, a, u: fe.step(es, a, u, frames=silence))
    es, obs = jax.jit(fe.reset)(jax.random.PRNGKey(0))
    pols, pers = [], []
    for p, s0 in zip(pool.params, pool.states):
        a_slot, _, n_slot, _ = m3levels.bodies(cfg, p)
        if (a_slot, n_slot) != (0, 1):
            raise ValueError("expected the assay body in slot 0 and the novice in slot 1")
        fuel, units = TD.fuel_option(cfg, p, s0)
        pols.append({a_slot: TD.Expert(cfg, 1, fuel, units), n_slot: TD.Novice(cfg, 2)})   # run_pair seeds (seed 0)
        pers.append(TD.Perceiver(cfg, p))
    live = np.ones(W, bool)
    length = np.zeros(W, np.int64)
    chem = np.zeros((W, A), np.float64)
    ticks_alive = np.zeros((W, A), np.int64)
    rec = None
    if record:
        g0, v0 = obs["grid"].shape[2:], obs["vec"].shape[2:]
        rec = {"grid": np.zeros((T, W, A) + tuple(g0), np.float16), "vec": np.zeros((T, W, A) + tuple(v0), np.float16),
               "act": np.zeros((T, W, A), np.int16), "alive": np.zeros((T, W, A), bool)}
    t0 = time.time()
    for t in range(T):
        st = jax.device_get(es["state"])
        acts = np.full((W, A), schema.A_WAIT, np.int32)
        utt = np.zeros((W, A, Bw), np.int32)
        al = np.zeros((W, A), bool)
        for w in np.flatnonzero(live):
            s_w = {k: v[w] for k, v in st.items()}
            for i, pol in pols[w].items():
                if int(s_w["agent_alive"][i]) != 1:
                    continue
                a, u = pol.act(pers[w].view(s_w, i, []))          # channel cut: nothing is ever heard
                acts[w, i] = a
                al[w, i] = True
                if speak and Bw:
                    utt[w, i, :min(len(u), Bw)] = np.asarray(u[:Bw], np.int32)
        if record:
            o = jax.device_get(obs)
            rec["grid"][t], rec["vec"][t] = o["grid"], o["vec"]
            rec["act"][t], rec["alive"][t] = acts, al & live[:, None]
        es, obs, _, _, info = step(es, jnp.asarray(acts), jnp.asarray(utt))
        cs, wd, valid = (np.asarray(info[k]) for k in ("chem_step", "world_done", "valid"))
        chem += cs * live[:, None]
        ticks_alive += valid & live[:, None]
        length[live] = t + 1
        live &= ~wd
        if t % 50 == 0:
            log(f"collect t={t} live={int(live.sum())}/{W} {time.time() - t0:.0f}s")
        if not live.any():
            break
    out = {"length": length, "chem": chem, "ticks_alive": ticks_alive}
    if record:
        Lm = int(length.max())
        out.update({k: np.ascontiguousarray(np.swapaxes(v[:Lm], 0, 1)) for k, v in rec.items()})   # [W, L, A, ...]
    return out


def save_split(d: dict, path: Path, seeds) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    man = {}
    for k in ("grid", "vec", "act", "alive", "length", "chem", "ticks_alive"):
        np.save(path / f"{k}.npy", d[k])
        man[k] = hashlib.sha256((path / f"{k}.npy").read_bytes()).hexdigest()
    (path / "seeds.json").write_text(json.dumps([int(s) for s in seeds]))
    (path / "MANIFEST.json").write_text(json.dumps({"label": LABEL, "sha256": man}, indent=1))
    return man


def load_split(path: Path, mmap: bool = True) -> dict:
    return {k: np.load(path / f"{k}.npy", mmap_mode="r" if mmap and k in ("grid", "vec") else None)
            for k in ("grid", "vec", "act", "alive", "length", "chem", "ticks_alive")}


# ------------------------------------------------------------------------------------------------ the student
def _seq_loss(net, params, grid, vec, act, mask):
    """[L, B, ...] sequences from t = 0: masked mean action CE + symbol-head CE against silence; accuracy."""
    import jax
    import jax.numpy as jnp
    L, B = act.shape
    first = jnp.zeros((L, B), bool).at[0].set(True)
    h0 = jnp.zeros((B, net.hidden), jnp.float32)
    _, logits, sym, _ = net.apply(params, h0, grid.astype(jnp.float32), vec.astype(jnp.float32), first)
    lp = jax.nn.log_softmax(logits)
    ce_a = -jnp.take_along_axis(lp, act[..., None].astype(jnp.int32), -1)[..., 0]
    ce_s = -jax.nn.log_softmax(sym)[..., 0].sum(-1)
    m = mask.astype(jnp.float32)
    n = jnp.maximum(m.sum(), 1.0)
    acc = ((jnp.argmax(logits, -1) == act) * m).sum() / n
    return ((ce_a + ce_s) * m).sum() / n, {"ce_action": (ce_a * m).sum() / n, "ce_symbol": (ce_s * m).sum() / n,
                                           "acc": acc, "n": n, "pred": jnp.argmax(logits, -1)}


def train_body(cfg, data: dict, clone: str, body: int, extra, out: Path, steps: int = STEPS, log=print,
               diagnostic_privileged: bool = False) -> dict:
    import jax
    import jax.numpy as jnp
    import optax
    from flax import serialization
    PL = clone_learner(cfg, clone, 0 if extra is None else extra.shape[1], diagnostic_privileged=diagnostic_privileged)
    ls = PL.init()
    net, params = PL.nets[body], ls["groups"][body]["params"]
    tx = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR))
    opt = tx.init(params)
    grid = jnp.asarray(data["grid"][:, :, body])                       # [W, L, ...] float16, device-resident
    vec = jnp.asarray(data["vec"][:, :, body])
    act = jnp.asarray(data["act"][:, :, body].astype(np.int32))
    alive = jnp.asarray(data["alive"][:, :, body])
    ext = None if extra is None else jnp.asarray(extra, jnp.float32)
    lengths = np.asarray(data["length"])
    W = grid.shape[0]

    import functools

    @functools.lru_cache(maxsize=None)
    def update_fn(L):
        def upd(params, opt, idx, D):                  # the data arrays are arguments, never baked-in constants
            grid, vec, act, alive, ext = D
            g = jnp.swapaxes(grid[idx, :L], 0, 1)
            v = jnp.swapaxes(vec[idx, :L], 0, 1).astype(jnp.float32)
            if ext is not None:
                v = jnp.concatenate([v, jnp.broadcast_to(ext[idx][None], (L, idx.shape[0], ext.shape[1]))], -1)
            a, m = jnp.swapaxes(act[idx, :L], 0, 1), jnp.swapaxes(alive[idx, :L], 0, 1)
            (loss, aux), gr = jax.value_and_grad(lambda p: _seq_loss(net, p, g, v, a, m), has_aux=True)(params)
            upd_, opt = tx.update(gr, opt, params)
            aux = {k: aux[k] for k in ("ce_action", "ce_symbol", "acc")}
            return optax.apply_updates(params, upd_), opt, loss, aux
        return jax.jit(upd)

    D = (grid, vec, act, alive, ext)

    rng = np.random.default_rng(SEED + 7 * body + (0 if clone == "ia" else 1000))
    curve, t0 = [], time.time()
    for s in range(1, steps + 1):
        idx = rng.choice(W, min(BATCH, W), replace=False)
        L = int(min(grid.shape[1], -(-int(lengths[idx].max()) // L_BUCKET) * L_BUCKET))
        params, opt, loss, aux = update_fn(L)(params, opt, jnp.asarray(idx), D)
        if s % 100 == 0 or s == 1:
            row = {"step": s, "loss": float(loss), **{k: float(v) for k, v in aux.items()},
                   "elapsed_s": round(time.time() - t0, 1)}
            curve.append(row)
            log(json.dumps(row))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"params_body{body}.msgpack").write_bytes(serialization.to_bytes(params))
    (out / f"curve_body{body}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in curve))
    return {"final": curve[-1], "params_sha256": hashlib.sha256((out / f"params_body{body}.msgpack").read_bytes())
            .hexdigest()}


def load_clone(cfg, run: Path, clone: str, extra_dim: int, diagnostic_privileged: bool = False):
    import jax.numpy as jnp
    from flax import serialization
    PL = clone_learner(cfg, clone, extra_dim, diagnostic_privileged=diagnostic_privileged)
    ls = PL.init()
    for b in range(cfg.n_agents):
        p = serialization.from_bytes(ls["groups"][b]["params"], (run / f"params_body{b}.msgpack").read_bytes())
        ls["groups"][b]["params"] = jax_tree_as(p, ls["groups"][b]["params"], jnp)
    return PL, ls


def jax_tree_as(p, template, jnp):
    import jax
    return jax.tree_util.tree_map(lambda t, x: jnp.asarray(x, dtype=jnp.asarray(t).dtype), template, p)


def teacher_forced(cfg, PL, ls, data: dict, extra, n_worlds: int | None = None) -> dict:
    """Per body: action-match accuracy (argmax = teacher), per-step CE (action), symbol CE, and accuracy by action
    class, on the given expert trajectories (teacher-forced: the hidden state follows the teacher's history)."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    W = data["grid"].shape[0] if n_worlds is None else min(int(n_worlds), data["grid"].shape[0])
    L = int(np.asarray(data["length"][:W]).max())
    classes = {"WAIT": [schema.A_WAIT], "MOVE": [schema.A_MOVE], "TURN": [schema.A_TURN_L, schema.A_TURN_R],
               "GRASP": [schema.a_grasp(cfg, k) for k in range(8)], "REACT": [schema.a_react(cfg)],
               "NAVIGATION": NAV_IDS}                                   # D6-60: MOVE / TURN action ids only
    out = {}
    for b in range(cfg.n_agents):
        g = jnp.swapaxes(jnp.asarray(data["grid"][:W, :L, b]), 0, 1)
        v = jnp.swapaxes(jnp.asarray(data["vec"][:W, :L, b]), 0, 1).astype(jnp.float32)
        if extra is not None:
            e = jnp.asarray(extra[:W], jnp.float32)
            v = jnp.concatenate([v, jnp.broadcast_to(e[None], (L, W, e.shape[1]))], -1)
        a = jnp.swapaxes(jnp.asarray(np.asarray(data["act"][:W, :L, b]).astype(np.int32)), 0, 1)
        m = jnp.swapaxes(jnp.asarray(data["alive"][:W, :L, b]), 0, 1)
        _, aux = jax.jit(lambda p, g, v, a, m, net=PL.nets[b]: _seq_loss(net, p, g, v, a, m))(
            ls["groups"][b]["params"], g, v, a, m)
        pred, an, mn = np.asarray(aux["pred"]), np.asarray(a), np.asarray(m)
        by = {}
        for name, ids in classes.items():
            sel = mn & np.isin(an, ids)
            by[name] = {"n": int(sel.sum()), "acc": float((pred[sel] == an[sel]).mean()) if sel.any() else None}
        nav = an[mn & np.isin(an, NAV_IDS)]
        by["NAVIGATION"]["majority_baseline_acc"] = (float(np.bincount(nav).max() / nav.size) if nav.size else None)
        x = an[mn]
        glob = float(np.bincount(x).max() / max(x.size, 1)) if x.size else None
        per_w = [np.bincount(an[:, w][mn[:, w]]).max() for w in range(an.shape[1]) if mn[:, w].any()]
        out[str(b)] = {"acc": float(aux["acc"]), "ce_action": float(aux["ce_action"]),
                       "ce_symbol": float(aux["ce_symbol"]), "n_steps": int(aux["n"]), "by_class": by,
                       "baseline_global_majority_acc": glob,                    # always the most frequent action id
                       "baseline_per_world_majority_acc": float(sum(per_w) / max(x.size, 1)) if x.size else None}
    return out


# ------------------------------------------------------------------------------------------------ rollouts
def make_rollout(cfg, pool, PL, extra):
    """evaluate_run's C0 for the no-channel arm (m3_pilot.make_eval with cond "C1": silence frames; reset key 0; per
    tick key, k1, k2 = split(key, 3); act(groups, hidden, obs, first, k1)), with (i-b)'s inputs appended to vec, and
    a greedy variant (argmax of both heads). Returns per-tick chem [T, W, A] and alive."""
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    from crucible6.env.vecenv import make_functional_v3
    from crucible6.learn.pop import _flat_heads, make_pop_act
    W, A, T = len(pool), cfg.n_agents, cfg.horizon
    fe = make_functional_v3(cfg, pool, W, "team_intake", T, order="sequential")
    Bo = schema.obs_bandwidth(cfg)
    act, _ = make_pop_act(PL, W)

    def silence(sent):
        return jnp.zeros((W, A, A, Bo), jnp.int32)

    def greedy(groups, hidden, obs, first):
        a = jnp.zeros((W, A), jnp.int32)
        u = jnp.zeros((W, A, PL.Bw), jnp.int32)
        hs = []
        for g, slots in enumerate(PL.groups):
            O = PL._group_obs(obs, g)
            F = jnp.asarray(first)[:, jnp.asarray(slots)].reshape(-1)
            h, logits, sym, _ = _flat_heads(PL.nets[g], groups[g]["params"], hidden[g], O, F)
            a = a.at[:, jnp.asarray(slots)].set(jnp.argmax(logits, -1).reshape(W, len(slots)).astype(jnp.int32))
            u = u.at[:, jnp.asarray(slots)].set(jnp.argmax(sym, -1).reshape(W, len(slots), PL.Bw).astype(jnp.int32))
            hs.append(h)
        return a, u, hs

    def run(groups, key, is_greedy):
        es, obs = fe.reset(jax.random.PRNGKey(0))
        hidden = [jnp.zeros((W * len(sl), PL.hps[g].hidden), jnp.float32) for g, sl in enumerate(PL.groups)]
        first = jnp.ones((W, A), bool)
        live = jnp.ones((W,), bool)

        def tick(c, t):
            es, obs, first, hidden, live, key = c
            key, k1, k2 = jax.random.split(key, 3)
            o = _augment(obs, extra)
            if is_greedy:
                a, u, h2 = greedy(groups, hidden, o, first)
            else:
                a, u, _, _, h2 = act(groups, hidden, o, first, k1)
            es2, obs2, r, done, info = fe.step(es, a, u, frames=silence)
            liv = live.astype(jnp.float32)
            out = {"chem": info["chem_step"] * liv[:, None], "alive": info["valid"] & live[:, None]}
            return (es2, obs2, done, h2, live & ~info["world_done"], key), out

        _, outs = jax.lax.scan(tick, (es, obs, first, hidden, live, key), jnp.arange(T))
        return outs

    return jax.jit(run, static_argnums=(2,))


def rollouts(cfg, pool, PL, ls, extra) -> dict:
    import jax
    run = make_rollout(cfg, pool, PL, extra)
    res = {"sampled": [], "greedy": None}
    for e in range(EVAL_EPISODES):
        o = jax.device_get(run(ls["groups"], jax.random.PRNGKey(1000 + e), False))
        res["sampled"].append({"agent_chem": np.asarray(o["chem"]).sum(0).tolist(),
                               "survival": np.asarray(o["alive"]).sum(0).tolist()})
    o = jax.device_get(run(ls["groups"], jax.random.PRNGKey(1000), True))
    res["greedy"] = {"agent_chem": np.asarray(o["chem"]).sum(0).tolist(),
                     "survival": np.asarray(o["alive"]).sum(0).tolist()}
    return res


def summarise_rollouts(r: dict) -> dict:
    s = np.asarray([x["agent_chem"] for x in r["sampled"]])          # [E, W, A]
    sv = np.asarray([x["survival"] for x in r["sampled"]])
    g = np.asarray(r["greedy"]["agent_chem"])
    return {"assay_chem": float(s[:, :, 0].mean()), "novice_chem": float(s[:, :, 1].mean()),
            "team_chem": float(s.sum(-1).mean()), "assay_nonzero": float((s[:, :, 0] != 0).mean()),
            "assay_survival": float(sv[:, :, 0].mean()), "novice_survival": float(sv[:, :, 1].mean()),
            "greedy_assay_chem": float(g[:, 0].mean()), "greedy_novice_chem": float(g[:, 1].mean()),
            "assay_chem_ci95": _boot(s[:, :, 0].mean(0))}


def _boot(x, n=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def reading(ia_assay: float, ib_assay: float, ib_nav_acc: float, ib_nav_baseline: float) -> dict:
    """The frozen reading (section 13 as amended by D6-60 at 13:38 UTC, before any training output): assay-body chem
    per agent-episode, sampled rollouts, validation; in the "both rollouts <= 51" branch, the teacher-forced
    NAVIGATION-class accuracy (MOVE / TURN ids) of (i-b)'s assay body on the 32 held-out worlds. If that class's
    majority baseline is itself >= 0.6, REPRESENTATION cannot be reached; COVARIATE SHIFT (>= 0.8) stays readable and
    anything else reads INCONCLUSIVE (D6-60 addendum, lead clarification about 13:45 UTC)."""
    t = THRESH
    both_low = ia_assay <= t["low"] and ib_assay <= t["low"]
    if ia_assay >= t["rl"]:
        r, why = "RL", "(i-a) >= 255: the network and encoding represent an observation-to-intake policy; the " \
                       "bottleneck is RL credit / discrimination"
    elif ia_assay <= t["low"] and ib_assay >= t["rl"]:
        r, why = "INFORMATION", "(i-a) <= 51 and (i-b) >= 255: the information the expert uses is not readily " \
                                "obtainable from the observation"
    elif both_low and ib_nav_acc >= t["tf_shift"]:
        r, why = "COVARIATE_SHIFT", "both rollouts <= 51 but (i-b) navigation teacher-forced accuracy >= 0.8: " \
                                    "covariate shift; inconclusive about representation (follow-up: one DAgger " \
                                    "round, proposed)"
    elif both_low and ib_nav_baseline < t["tf_repr"] and ib_nav_acc < t["tf_repr"]:
        r, why = "REPRESENTATION", "both rollouts <= 51 and (i-b) navigation teacher-forced accuracy < 0.6 (navigation " \
                                   "majority baseline < 0.6)"
    elif both_low and ib_nav_baseline >= t["tf_repr"]:
        r, why = "INCONCLUSIVE", "both rollouts <= 51, navigation accuracy < 0.8, and the navigation majority " \
                                 "baseline is >= 0.6: REPRESENTATION cannot be reached (D6-60 addendum)"
    else:
        r, why = "INCONCLUSIVE", "no frozen condition holds"
    return {"reading": r, "why": why, "inputs": {"ia_assay_chem": ia_assay, "ib_assay_chem": ib_assay,
                                                 "ib_nav_tf_acc_assay": ib_nav_acc,
                                                 "ib_nav_majority_baseline": ib_nav_baseline},
            "thresholds": dict(t), "amendment": "D6-60 (13:38 UTC) + addendum (about 13:45 UTC): navigation-class accuracy in the "
                          "both-low branch; a navigation baseline >= 0.6 blocks only REPRESENTATION"}


# ------------------------------------------------------------------------------------------------ commands
def _meta(out: Path, clone: str, extra: dict | None = None) -> dict:
    m = {"diagnostic_only": True, "label": LABEL, "clone": clone, "privileged_inputs": clone == "ib",
         "family": FAMILY, "level": LEVEL, "steps": STEPS, "batch": BATCH, "lr": LR, "clip": CLIP, "seed": SEED,
         "n_train_worlds": N_TRAIN, "n_heldout_worlds": N_HELDOUT, **(extra or {})}
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(m, indent=1))
    return m


def _log_to(path: Path):
    f = open(path, "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def cmd_collect(a):
    cfg, tr, va = ctx()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = _log_to(out / f"collect_{a.split}.log")
    if a.split == "train":
        pool, idx = subpool(tr, range(N_TRAIN)), list(range(N_TRAIN))
    else:
        pool, idx = va, list(range(len(va)))
    n = int(a.n) if a.n else len(pool)
    pool, idx = subpool(pool, range(n)), idx[:n]
    d = collect(cfg, pool, speak=a.speak, record=not a.speak, log=log)
    name = f"{a.split}{'_speaking' if a.speak else ''}"
    summ = {"label": LABEL, "split": a.split, "speaking_teacher": bool(a.speak), "n_worlds": len(pool),
            "seeds": [int(s) for s in pool.seeds], "chem": np.asarray(d["chem"]).tolist(),
            "length": np.asarray(d["length"]).tolist(), "ticks_alive": np.asarray(d["ticks_alive"]).tolist(),
            "expert_chem_mean": float(np.asarray(d["chem"])[:, 0].mean()),
            "novice_chem_mean": float(np.asarray(d["chem"])[:, 1].mean())}
    if not a.speak:
        summ["data_sha256"] = save_split(d, out / name, pool.seeds)
    (out / f"teacher_{name}.json").write_text(json.dumps(summ))
    log(json.dumps({k: summ[k] for k in ("split", "speaking_teacher", "n_worlds", "expert_chem_mean",
                                         "novice_chem_mean")}))


def cmd_check_runpair(a):
    """The functional-env teacher (speaking, channel cut) equals trackd_l1i.run_pair(..., "ablated") per world."""
    from crucible6.ref import trackd_l1i as TD
    cfg, _, va = ctx()
    sp = json.loads((Path(a.data) / "teacher_val_speaking.json").read_text())
    rows, ok = [], True
    for w in range(int(a.n)):
        r = TD.run_pair(cfg, va.params[w], va.states[w], "ablated")
        mine = (sp["chem"][w][0], sp["chem"][w][1], sp["length"][w])
        ref = (r["expert_chem"], r["novice_chem"], r["ticks"])
        rows.append({"world": w, "functional": mine, "run_pair": ref})
        ok &= np.allclose(mine, ref)
    out = {"n": int(a.n), "identical": bool(ok), "rows": rows}
    (Path(a.data) / "check_runpair.json").write_text(json.dumps(out))
    print(json.dumps({"n": out["n"], "identical": out["identical"]}))


def cmd_check_evaluator(a):
    """This rollout reproduces evaluate_run's C0 (no-channel arm) on a REGISTERED run's checkpoint."""
    import m3_pilot as MP
    cfg, _, va = ctx()
    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    ev = json.loads((run / "eval_final.json").read_text())
    PL = MP.learner_from_meta(cfg, meta)
    ls = PL.load((run / "final.msgpack").read_bytes())
    r = rollouts(cfg, va, PL, ls, None)
    want = ev["conditions"]["C0"]["agent_chem"]
    got = [x["agent_chem"] for x in r["sampled"]]
    diff = float(np.abs(np.asarray(want) - np.asarray(got)).max())
    out = {"run": str(run), "max_abs_diff_agent_chem": diff, "identical": diff == 0.0,
           "evaluate_run_C0_team": float(np.asarray(want).sum(-1).mean()),
           "this_rollout_team": float(np.asarray(got).sum(-1).mean())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def _extra_for(cfg, pool, clone, a):
    if clone != "ib":
        return None
    return privileged_features(cfg, pool, diagnostic_privileged=bool(getattr(a, "diagnostic_privileged", False)))


def cmd_train(a):
    if a.clone == "ib" and not a.diagnostic_privileged:
        raise DiagnosticFlagRequired(f"clone (i-b) is diagnostic-only: pass {PRIV_FLAG} explicitly")
    cfg, tr, _ = ctx()
    out = Path(a.out)
    _meta(out, a.clone)
    log = _log_to(out / f"train_body{a.body}.log")
    data = load_split(Path(a.data) / "train", mmap=False)
    extra = _extra_for(cfg, subpool(tr, range(N_TRAIN)), a.clone, a)
    res = train_body(cfg, data, a.clone, int(a.body), extra, out, steps=int(a.steps), log=log,
                     diagnostic_privileged=a.diagnostic_privileged)
    log(json.dumps({"done": True, **res}))


def cmd_evaluate(a):
    if a.clone == "ib" and not a.diagnostic_privileged:
        raise DiagnosticFlagRequired(f"clone (i-b) is diagnostic-only: pass {PRIV_FLAG} explicitly")
    cfg, tr, va = ctx()
    run = Path(a.run)
    log = _log_to(run / "evaluate.log")
    extra = _extra_for(cfg, va, a.clone, a)
    PL, ls = load_clone(cfg, run, a.clone, 0 if extra is None else extra.shape[1],
                        diagnostic_privileged=a.diagnostic_privileged)
    (run / "clone.msgpack").write_bytes(PL.save(ls))
    held = load_split(Path(a.data) / "val", mmap=True)
    tf_held = teacher_forced(cfg, PL, ls, held, None if extra is None else extra[:N_HELDOUT], N_HELDOUT)
    log(json.dumps({"teacher_forced_heldout": {b: {k: v[k] for k in ("acc", "ce_action")} for b, v in tf_held.items()}}))
    trd = load_split(Path(a.data) / "train", mmap=True)
    extra_tr = _extra_for(cfg, subpool(tr, range(N_HELDOUT)), a.clone, a)
    tf_train = teacher_forced(cfg, PL, ls, trd, extra_tr, N_HELDOUT)
    r = rollouts(cfg, va, PL, ls, extra)
    res = {"label": LABEL, "clone": a.clone, "teacher_forced_heldout": tf_held,
           "teacher_forced_train32": tf_train, "rollouts": r, "summary": summarise_rollouts(r)}
    (run / "evaluation.json").write_text(json.dumps(res))
    log(json.dumps({"summary": res["summary"]}))


def cmd_report(a):
    base = Path(a.base)
    ia = json.loads((base / "clone_ia" / "evaluation.json").read_text())
    ib = json.loads((base / "clone_ib" / "evaluation.json").read_text())
    nav = ib["teacher_forced_heldout"]["0"]["by_class"]["NAVIGATION"]
    rd = reading(ia["summary"]["assay_chem"], ib["summary"]["assay_chem"], nav["acc"], nav["majority_baseline_acc"])
    rep = {"label": LABEL, "reading": rd,
           "clones": {k: {"summary": v["summary"], "teacher_forced_heldout": v["teacher_forced_heldout"],
                          "teacher_forced_train32": v["teacher_forced_train32"]} for k, v in (("ia", ia), ("ib", ib))}}
    for f in ("teacher_train.json", "teacher_val.json", "teacher_val_speaking.json", "check_runpair.json",
              "check_evaluator.json"):
        p = base / "data" / f
        if p.exists():
            d = json.loads(p.read_text())
            rep[f.replace(".json", "")] = {k: d[k] for k in d if k not in ("chem", "length", "ticks_alive", "rows",
                                                                            "seeds")}
    (base / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rd))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--split", choices=["train", "val"], required=True)
    c.add_argument("--speak", action="store_true", help="the expert names the fuel (run_pair check only)")
    c.add_argument("--n", type=int, default=0)
    c.add_argument("--out", default=str(OUT / "data"))
    k = sp.add_parser("check-runpair")
    k.add_argument("--data", default=str(OUT / "data"))
    k.add_argument("--n", type=int, default=16)
    e = sp.add_parser("check-evaluator")
    e.add_argument("--run", required=True)
    e.add_argument("--out", default=str(OUT / "data" / "check_evaluator.json"))
    for name in ("train", "evaluate"):
        t = sp.add_parser(name)
        t.add_argument("--clone", choices=["ia", "ib"], required=True)
        t.add_argument(PRIV_FLAG, dest="diagnostic_privileged", action="store_true",
                       help="DIAGNOSTIC ONLY: (i-b)'s privileged inputs (refused by every registered entry point)")
        t.add_argument("--data", default=str(OUT / "data"))
        if name == "train":
            t.add_argument("--body", type=int, choices=[0, 1], required=True)
            t.add_argument("--steps", type=int, default=STEPS)
            t.add_argument("--out", required=True)
        else:
            t.add_argument("--run", required=True)
    r = sp.add_parser("report")
    r.add_argument("--base", default=str(OUT))
    a = ap.parse_args(argv)
    {"collect": cmd_collect, "check-runpair": cmd_check_runpair, "check-evaluator": cmd_check_evaluator,
     "train": cmd_train, "evaluate": cmd_evaluate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
