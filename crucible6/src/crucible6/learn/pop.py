"""Learner populations for v3 worlds (INTERFACE_CONTRACTS_v3 section 6; Track A).

    spec = PopulationSpec(mode="independent" | "shared" | "groups", groups=((0, 1), (2, 3)), arch={1: {...}},
                          agent_id_input=False, train_mask=(1, 1, 0, 1))
    PL = PopLearner(cfg, spec, seed); ls = PL.init()
    (actions[B, A], utter[B, A, Bw]), ls = PL.act(ls, obs, key, first=...)   # action head + Bw symbol heads
    ls, metrics = PL.update(ls, batch)            # each group's params trained only on its own agents' data
    ls = PL.reinit(ls, slots, seed)               # newcomers (transmission tests)
    PL.policy_dist(ls_snapshot, obs, rec_state)   # evaluator-only probe: distributions, no update, ls untouched

* A GROUP is a set of agent slots driven by one parameter set (its own optimiser state and RNG). independent: one
  group per slot (the only route between learners is the world; M10: only independent learners can be evidence that
  two learners agreed on a protocol); shared: one group with every slot, labelled "shared-policy population" in
  every declaration (report-only, never L3 evidence); groups: a partition of the slots, heterogeneous architectures
  allowed per group (`arch`: group index -> PPOHParams overrides).
* Policy: FactorisedActorCriticGRU; the joint log-probability of (action, utterance) is the sum of the action head's
  and every symbol head's; entropy likewise. In emit mode (Bw = 0) only the action head exists.
* train_mask: slots with 0 still act (with their group's params) but their data never enters an update; a group
  whose slots are all masked is never updated.
* agent_id_input (declared prior; shared / groups only): a one-hot of the slot index appended to the vector input.
* Learners receive observations only (env.observe output). Evaluator hooks (crucible6.env.intervention) are never
  passed to, stored in, or imported by this module.
"""
from __future__ import annotations

import dataclasses
import functools
import json
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .. import schema
from . import nets
from .base import TRACK_A_COMMON, spec_of, to_numpy_tree, tree_param_count
from .count_bonus import SimHashCounter
from .ppo_rnn import F32, PPOHParams, compute_gae, make_optimizer

MODES = ("independent", "shared", "groups")


@dataclass(frozen=True)
class PopulationSpec:
    mode: str = "independent"
    groups: tuple | None = None
    arch: dict = field(default_factory=dict)
    agent_id_input: bool = False
    train_mask: tuple | None = None

    def partition(self, n_agents: int) -> tuple:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode == "independent":
            if self.agent_id_input:
                raise ValueError("agent_id_input is meaningless for independent learners")
            return tuple((a,) for a in range(n_agents))
        if self.mode == "shared":
            return (tuple(range(n_agents)),)
        if not self.groups:
            raise ValueError("groups mode needs `groups`")
        gs = tuple(tuple(int(a) for a in g) for g in self.groups)
        flat = sorted(a for g in gs for a in g)
        if flat != list(range(n_agents)) or any(len(g) == 0 for g in gs):
            raise ValueError(f"groups {gs} must partition the {n_agents} slots")
        return gs

    def mask(self, n_agents: int) -> np.ndarray:
        if self.train_mask is None:
            return np.ones(n_agents, bool)
        m = np.asarray(self.train_mask, bool)
        if m.shape != (n_agents,):
            raise ValueError(f"train_mask must have {n_agents} entries")
        return m

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["arch"] = {str(k): v for k, v in self.arch.items()}
        return d


# ------------------------------------------------------------------------------------------- pure functions per net
def _flat_heads(net, params, hidden, obs, first):
    h, logits, sym, value = net.apply(params, hidden, obs["grid"][None], obs["vec"][None], first[None])
    return h, logits[0], sym[0], value[0]


def _step_fn(net):
    def step(params, hidden, obs, first, key):
        h, logits, sym, value = _flat_heads(net, params, hidden, obs, first)
        ka, ks = jax.random.split(key)
        action = nets.categorical_sample(ka, logits)
        utter = nets.categorical_sample(ks, sym)                                   # [N, Bw]
        logp = nets.categorical_logp(logits, action) + jnp.sum(nets.categorical_logp(sym, utter), axis=-1)
        return h, action, utter, logp, value
    return step


# Groups of one CLASS (identical network, hyperparameters and size) are evaluated and updated together: their
# parameters, optimiser states, RNGs and data are stacked on a leading group axis and the per-group function is
# vmapped (contract v3 6: independent learners' params stacked on an agent axis, vmapped forward and update). Each
# group still has its own parameters, optimiser state and RNG; vmapping changes nothing per group.
@functools.lru_cache(maxsize=None)
def _jit_step(net):
    return jax.jit(jax.vmap(_step_fn(net)))


@functools.lru_cache(maxsize=None)
def _jit_dist(net):
    def dist(params, hidden, obs, first):
        h, logits, sym, value = _flat_heads(net, params, hidden, obs, first)
        return h, jax.nn.softmax(logits, -1), jax.nn.softmax(sym, -1), value
    return jax.jit(jax.vmap(dist))


@functools.lru_cache(maxsize=None)
def _jit_init(net):
    if hasattr(type(net), "init_all"):                      # predictive nets: initialise the prediction head too
        return jax.jit(lambda *a: net.init(*a, method=type(net).init_all))
    return jax.jit(net.init)


@functools.lru_cache(maxsize=None)
def _jit_predict(net):
    def f(params, h0, grid, vec, first, plan):
        _, _, _, _, z = net.apply(params, h0, grid, vec, first, method=net.core)
        return jax.nn.softmax(net.apply(params, z[-1], plan, method=net.predict_logits), -1)
    return jax.jit(f)


@functools.lru_cache(maxsize=None)
def _jit_value(net):
    return jax.jit(jax.vmap(lambda params, hidden, obs, first: _flat_heads(net, params, hidden, obs, first)[3]))


def _stack(trees):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)


def _unstack(tree, n):
    return [jax.tree_util.tree_map(lambda x, i=i: x[i], tree) for i in range(n)]


def joint_logp_entropy(logits, sym, action, utter):
    lp = nets.categorical_logp(logits, action) + jnp.sum(nets.categorical_logp(sym, utter), axis=-1)
    ent = nets.categorical_entropy(logits) + jnp.sum(nets.categorical_entropy(sym), axis=-1)
    return lp, ent


def fppo_update(params, opt_state, batch, rng, *, net, tx, hp: PPOHParams, sym_ent_coef=None, axis_name=None,
                pred=None):
    """PPO (as ppo_rnn.ppo_update) on the factorised policy: batch grid/vec [T, N, ...], first/action/logp/value/
    reward/done/valid [T, N], utter [T, N, Bw], init_hidden [N, H], last_value [N]. The entropy bonus is
    hp.ent_coef * H(action head) + c_s * sum of H(symbol heads), c_s = sym_ent_coef (None: hp.ent_coef).

    axis_name (inside pmap over XLA host devices; each device holds N local sequences of the same group): every
    minibatch is the union of the devices' local minibatches (the replicated rng gives every device the same local
    permutation) and the loss is the GLOBAL masked mean: masked sums and valid counts, the advantage normalisation
    statistics and the gradients are summed across devices (lax.psum), so the update is the one-device update on the
    union of the devices' minibatches up to floating-point summation order; replicated params stay identical.

    pred = (coef, horizons, n_bins) for a PredictiveFactorisedActorCriticGRU: an auxiliary loss coef x the mean
    cross-entropy of the prediction head's bin distributions for obs[t + k] given the core state after obs[t] and the
    agent's own actions a[t .. t + k - 1], over k in horizons, on windows where every step is valid and no episode
    starts inside (contract v4 7.2 prediction head; trained on the agent's own experience only). An optional 4th
    element, a tuple of (option, value) pairs: ("blind", action id) makes the head ACTION-BLIND (every planned action
    it is given is replaced by that id, WAIT); ("stride", s) uses only the windows starting at t = 0, s, 2s, ... of
    each sequence (an s-fold cheaper auxiliary loss)."""
    c_sym = hp.ent_coef if sym_ent_coef is None else float(sym_ent_coef)
    ps = (lambda x: jax.lax.psum(x, axis_name)) if axis_name is not None else (lambda x: x)  # noqa: E731
    adv, targets = compute_gae(batch["reward"].astype(F32), batch["value"], batch["done"], batch["last_value"],
                               hp.gamma, hp.gae_lambda)
    N = batch["first"].shape[1]
    nmb = min(hp.n_minibatches, N)
    while N % nmb:
        nmb -= 1
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "utter", "logp", "value", "valid")}

    def loss_fn(p, h0, mb, a, t):
        if pred is None:
            _, logits, sym, value = net.apply(p, h0, mb["grid"], mb["vec"], mb["first"])
        else:
            _, logits, sym, value, zc = net.apply(p, h0, mb["grid"], mb["vec"], mb["first"], method=net.core)
        m = mb["valid"].astype(F32)
        msum = jnp.maximum(ps(jnp.sum(m)), 1.0)
        mean = lambda z: jnp.sum(z * m) / msum  # noqa: E731 (local share of the global masked mean)
        logp, _ = joint_logp_entropy(logits, sym, mb["action"], mb["utter"])
        ent_a = nets.categorical_entropy(logits)
        ent_s = jnp.sum(nets.categorical_entropy(sym), axis=-1)
        vc = mb["value"] + jnp.clip(value - mb["value"], -hp.clip_eps, hp.clip_eps)
        vl = 0.5 * mean(jnp.maximum(jnp.square(value - t), jnp.square(vc - t)))
        am = ps(mean(a))
        advn = (a - am) / (jnp.sqrt(ps(mean(jnp.square(a - am)))) + 1e-8)
        lr = logp - mb["logp"]
        ratio = jnp.exp(lr)
        pg = mean(-jnp.minimum(ratio * advn, jnp.clip(ratio, 1 - hp.clip_eps, 1 + hp.clip_eps) * advn))
        e_a, e_s = mean(ent_a), mean(ent_s)
        total = pg + hp.vf_coef * vl - hp.ent_coef * e_a - c_sym * e_s
        aux = {"loss": total, "pg_loss": pg, "v_loss": vl, "entropy": e_a + e_s, "entropy_sym": e_s,
               "approx_kl": mean((ratio - 1.0) - lr)}
        if pred is not None:
            coef, horizons, nb = pred[:3]
            opts = dict(pred[3]) if len(pred) > 3 else {}
            blind = opts.get("blind")                          # action-blind baseline: the plan is always WAIT
            s = int(opts.get("stride", 1))                     # windows starting at t = 0, s, 2s, ... only
            T = zc.shape[0]
            tgt_all = nets.obs_bins(mb["grid"], nb)
            vmask, fst = mb["valid"].astype(bool), mb["first"].astype(bool)
            pls = []
            for k in horizons:
                if k >= T:
                    continue
                acts = jnp.stack([mb["action"][i:T - k + i] for i in range(k)], axis=-1)[::s]      # [T-k, n, k]
                if blind is not None:
                    acts = jnp.full_like(acts, blind)
                lg = net.apply(p, zc[:T - k:s].reshape((-1, zc.shape[-1])), acts.reshape((-1, k)).astype(jnp.int32),
                               method=net.predict_logits)
                tgt = tgt_all[k::s].reshape((-1,) + tgt_all.shape[2:])
                ce = -jnp.take_along_axis(jax.nn.log_softmax(lg, -1), tgt[..., None], -1)[..., 0]
                ce = ce.reshape(ce.shape[0], -1).mean(axis=1)
                ok = vmask[:T - k]
                for i in range(1, k + 1):
                    ok = ok & vmask[i:T - k + i] & ~fst[i:T - k + i]
                okf = ok[::s].reshape(-1).astype(F32)
                pls.append(jnp.sum(ce * okf) / jnp.maximum(ps(jnp.sum(okf)), 1.0))
            if pls:
                pl = sum(pls) / len(pls)
                total = total + coef * pl
                aux = dict(aux, loss=total, pred_loss=pl)
        return total, aux

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def epoch(carry, _):
        p, o, r = carry
        r, k = jax.random.split(r)
        perm = jax.random.permutation(k, N)

        def split(x, axis):
            x = jnp.take(x, perm, axis=axis)
            x = jnp.reshape(x, x.shape[:axis] + (nmb, N // nmb) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (split(batch["init_hidden"], 0), jax.tree_util.tree_map(lambda z: split(z, 1), seq),
               split(adv, 1), split(targets, 1))

        def minibatch(c, xs):
            p, o = c
            h0, mb, a, t = xs
            (_, aux), g = grad_fn(p, h0, mb, a, t)
            if axis_name is not None:                  # local shares of the global loss -> global gradient / metrics
                g = ps(g)
                aux = ps(aux)
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), aux

        (p, o), aux = jax.lax.scan(minibatch, (p, o), mbs)
        return (p, o, r), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    return params, opt_state, rng, {k: jnp.mean(v) for k, v in aux.items()}


def _update_fn(net, hp: PPOHParams, sym_ent_coef=None, pred=None, axis_name=None):
    return jax.vmap(functools.partial(fppo_update, net=net, tx=make_optimizer(hp), hp=hp, sym_ent_coef=sym_ent_coef,
                                      axis_name=axis_name, pred=pred))


@functools.lru_cache(maxsize=None)
def _jit_update(net, hp: PPOHParams, sym_ent_coef=None, pred=None):
    return jax.jit(_update_fn(net, hp, sym_ent_coef, pred))


# ------------------------------------------------------------------------------------------- the population learner
class PopLearner:
    name = "pop_ppo_rnn"
    version = 1

    def __init__(self, cfg, spec: PopulationSpec, seed: int, hp: PPOHParams | None = None,
                 sym_ent_coef: float | None = None, sym_silence_bias: float = 0.0, predictive: bool = False,
                 pred_coef: float = 0.5, pred_horizons: tuple = (1, 2), n_bins: int = 4, count_bonus: bool = False,
                 action_blind: bool = False, pred_stride: int = 1):
        self.cfg, self.spec, self.seed = cfg, spec, int(seed)
        self.sym_ent_coef = None if sym_ent_coef is None else float(sym_ent_coef)
        self.sym_silence_bias = float(sym_silence_bias)
        self.A = cfg.n_agents
        self.obs_shapes, self.n_actions = spec_of(cfg)
        from ..config import WorldConfig
        self.Bw = schema.utter_bandwidth(cfg) if isinstance(cfg, WorldConfig) else int(cfg.utter_bandwidth)
        self.S = int(cfg.n_symbols)
        self.groups = spec.partition(self.A)
        self.slot_group = np.zeros(self.A, np.int32)
        for g, slots in enumerate(self.groups):
            self.slot_group[list(slots)] = g
        self.train_mask = spec.mask(self.A)
        base = hp or PPOHParams()
        self.hps = [dataclasses.replace(base, **dict(spec.arch.get(g, spec.arch.get(str(g), {}))))
                    for g in range(len(self.groups))]
        self.id_input = bool(spec.agent_id_input)
        self.vec_dim = int(self.obs_shapes["vec"][0]) + (self.A if self.id_input else 0)
        self.counter = None
        if count_bonus:                       # declared episodic count bonus (learn.count_bonus; D6-53 Step 1)
            from ..config import WorldConfig as _WC
            names = (schema.obs_grid_channels(cfg), schema.obs_vec_fields(cfg)) if isinstance(cfg, _WC) else (None, None)
            self.counter = SimHashCounter(self.obs_shapes, names[0], names[1], seed=self.seed)
        self.predictive = bool(predictive)
        self.action_blind = bool(action_blind)
        if self.action_blind and not self.predictive:
            raise ValueError("action_blind is a variant of the prediction head: it needs predictive=True")
        self.pred_stride = int(pred_stride)
        if self.pred_stride < 1 or (self.pred_stride != 1 and not self.predictive):
            raise ValueError("pred_stride is a positive option of the prediction head (predictive=True)")
        self.pred = (float(pred_coef), tuple(int(k) for k in pred_horizons), int(n_bins)) if predictive else None
        opts = {}
        if self.action_blind:          # memory-only P baseline (EL_L2_design 5a): the head never sees the plan
            opts["blind"] = int(schema.A_WAIT)
        if self.pred_stride != 1:
            opts["stride"] = self.pred_stride
        if opts:
            self.pred = self.pred + (tuple(sorted(opts.items())),)
        if predictive:
            self.nets = [nets.PredictiveFactorisedActorCriticGRU(
                n_actions=self.n_actions, n_sym_heads=self.Bw, n_sym=self.S + 1,
                grid_shape=tuple(int(x) for x in self.obs_shapes["grid"]), hidden=h.hidden,
                conv_channels=h.conv_channels, vec_hidden=h.vec_hidden, head_gain=h.head_gain,
                sym_silence_bias=self.sym_silence_bias, n_bins=int(n_bins)) for h in self.hps]
        else:
            self.nets = [nets.FactorisedActorCriticGRU(n_actions=self.n_actions, n_sym_heads=self.Bw, n_sym=self.S + 1,
                                                       hidden=h.hidden, conv_channels=h.conv_channels,
                                                       vec_hidden=h.vec_hidden, head_gain=h.head_gain,
                                                       sym_silence_bias=self.sym_silence_bias) for h in self.hps]
        self.txs = [make_optimizer(h) for h in self.hps]
        cls = {}
        for g, slots in enumerate(self.groups):
            cls.setdefault((self.nets[g], self.hps[g], len(slots)), []).append(g)
        self.classes = [tuple(v) for v in cls.values()]          # groups evaluated / updated together (vmapped)

    # ------------------------------------------------------------------ state
    def _group_init(self, g: int, seed: int) -> dict:
        k = jax.random.fold_in(jax.random.PRNGKey(int(seed)), g)
        net = self.nets[g]
        grid = jnp.zeros((1, 1) + tuple(self.obs_shapes["grid"]), F32)
        vec = jnp.zeros((1, 1, self.vec_dim), F32)
        params = _jit_init(net)(k, jnp.zeros((1, self.hps[g].hidden), F32), grid, vec, jnp.zeros((1, 1), bool))
        return {"params": params, "opt_state": self.txs[g].init(params),
                "rng": jax.random.fold_in(k, 1), "n_updates": jnp.zeros((), jnp.int32)}

    def init(self, n_worlds: int = 1) -> dict:
        return {"groups": [self._group_init(g, self.seed) for g in range(len(self.groups))],
                "hidden": [jnp.zeros((n_worlds * len(s), self.hps[g].hidden), F32) for g, s in enumerate(self.groups)]}

    def reinit(self, ls, slots, seed: int):
        """Newcomers: fresh parameters, optimiser state and RNG (seed `seed`) for every group made only of `slots`,
        and a fresh recurrent state for those slots. A slot that shares a group with slots outside `slots` cannot be
        re-initialised alone (ValueError)."""
        slots = {int(s) for s in slots}
        out = {"groups": list(ls["groups"]), "hidden": list(ls["hidden"])}
        for g, members in enumerate(self.groups):
            inside = slots & set(members)
            if not inside:
                continue
            if inside != set(members):
                raise ValueError(f"slots {sorted(inside)} share group {g} with {sorted(set(members) - inside)}")
            out["groups"][g] = self._group_init(g, seed)
            out["hidden"][g] = jnp.zeros_like(ls["hidden"][g])
        return out

    # ------------------------------------------------------------------ helpers
    def _group_obs(self, obs, g):
        """[B, A, ...] -> the group's flat [B * n_g, ...] (slot order within the group as listed)."""
        slots = list(self.groups[g])
        grid = jnp.asarray(obs["grid"], F32)[:, slots]
        vec = jnp.asarray(obs["vec"], F32)[:, slots]
        B = grid.shape[0]
        if self.id_input:
            oh = jnp.broadcast_to(jnp.eye(self.A, dtype=F32)[jnp.asarray(slots)], (B, len(slots), self.A))
            vec = jnp.concatenate([vec, oh], axis=-1)
        n = B * len(slots)
        return {"grid": grid.reshape((n,) + grid.shape[2:]), "vec": vec.reshape((n,) + vec.shape[2:])}

    def _scatter(self, parts, B, tail=()):
        out = np.zeros((B, self.A) + tail, dtype=np.asarray(parts[0]).dtype)
        for g, x in enumerate(parts):
            out[:, list(self.groups[g])] = np.asarray(x).reshape((B, len(self.groups[g])) + tail)
        return out

    # ------------------------------------------------------------------ acting
    def _class_inputs(self, cls, obs, first, hidden):
        """Stacked [G_c, B * n_g, ...] observations, first flags and recurrent states of the class's groups."""
        B = int(np.shape(obs["grid"])[0])
        os_ = [self._group_obs(obs, g) for g in cls]
        O = {k: jnp.stack([o[k] for o in os_]) for k in ("grid", "vec")}
        F = jnp.stack([jnp.asarray(first)[:, jnp.asarray(self.groups[g])].reshape(-1) for g in cls])
        hs = []
        for g in cls:
            n, H = B * len(self.groups[g]), self.hps[g].hidden
            h = None if hidden is None else hidden[g]
            hs.append(jnp.zeros((n, H), F32) if h is None or tuple(h.shape) != (n, H) else jnp.asarray(h, F32))
        return O, F, jnp.stack(hs)

    def _params(self, ls, cls):
        return _stack([ls["groups"][g]["params"] for g in cls])

    def act(self, ls, obs, key, first=None):
        """-> ((actions int32[B, A], utter int32[B, A, Bw]), ls with new recurrent state and last_logp/last_value)."""
        B = int(np.shape(obs["grid"])[0])
        first = np.zeros((B, self.A), bool) if first is None else np.asarray(first, bool).reshape(B, self.A)
        G = len(self.groups)
        acts, utts, lps, vals, hid = [None] * G, [None] * G, [None] * G, [None] * G, [None] * G
        for cls in self.classes:
            O, F, H = self._class_inputs(cls, obs, first, ls["hidden"])
            K = jnp.stack([jax.random.fold_in(key, g) for g in cls])
            h, a, u, lp, v = _jit_step(self.nets[cls[0]])(self._params(ls, cls), H, O, F, K)
            for i, g in enumerate(cls):
                acts[g], utts[g], lps[g], vals[g], hid[g] = a[i], u[i], lp[i], v[i], h[i]
        ls = dict(ls, hidden=hid, last_logp=self._scatter(lps, B), last_value=self._scatter(vals, B))
        return (self._scatter(acts, B).astype(np.int32), self._scatter(utts, B, (self.Bw,)).astype(np.int32)), ls

    def values(self, ls, obs, first):
        B = int(np.shape(obs["grid"])[0])
        first = np.asarray(first, bool).reshape(B, self.A)
        out = [None] * len(self.groups)
        for cls in self.classes:
            O, F, H = self._class_inputs(cls, obs, first, ls["hidden"])
            v = _jit_value(self.nets[cls[0]])(self._params(ls, cls), H, O, F)
            for i, g in enumerate(cls):
                out[g] = v[i]
        return self._scatter(out, B)

    def policy_dist(self, ls_snapshot, obs, rec_state, first=None) -> dict:
        """EVALUATOR-ONLY probe (causal influence of messages): the policy's distributions for `obs` [B, A, ...] from
        recurrent state `rec_state` (a list per group, as ls["hidden"]); nothing is sampled, updated or stored.
        Returns action_probs [B, A, n_actions], symbol_probs [B, A, Bw, S + 1], value [B, A], rec_state_next."""
        B = int(np.shape(obs["grid"])[0])
        first = np.zeros((B, self.A), bool) if first is None else np.asarray(first, bool).reshape(B, self.A)
        if rec_state is not None:
            for g, slots in enumerate(self.groups):
                want = (B * len(slots), self.hps[g].hidden)
                if tuple(np.shape(rec_state[g])) != want:
                    raise ValueError(f"rec_state[{g}] must be {list(want)}, got {list(np.shape(rec_state[g]))}")
        G = len(self.groups)
        ap, sp, vv, hn = [None] * G, [None] * G, [None] * G, [None] * G
        for cls in self.classes:
            O, F, H = self._class_inputs(cls, obs, first, rec_state)
            h, pa, ps, v = _jit_dist(self.nets[cls[0]])(self._params(ls_snapshot, cls), H, O, F)
            for i, g in enumerate(cls):
                ap[g], sp[g], vv[g], hn[g] = pa[i], ps[i], v[i], h[i]
        return {"action_probs": self._scatter(ap, B, (self.n_actions,)),
                "symbol_probs": self._scatter(sp, B, (self.Bw, self.S + 1)),
                "value": self._scatter(vv, B), "rec_state_next": hn}

    def predict(self, ls_snapshot, obs_history, rec_state, actions_plan, h: int, first=None) -> dict:
        """Contract v4 7.2 prediction query (EVALUATOR-issued; nothing is sampled, updated or stored). obs_history
        {"grid": [T, B, A, V, V, C], "vec": [T, B, A, D]}: the observations to condition on, from recurrent state
        `rec_state` (list per group as ls["hidden"], or None = zeros); actions_plan int [B, A, h]: each slot's own
        planned actions. Returns probs [B, A, V, V, C, n_bins]: the predicted distribution over the learner's own
        coarse observation bins (nets.obs_bins) of every window cell and grid channel after the h planned ticks
        (the evaluator scores its registered cells), and bins_of(grid) for the realised observation."""
        if not self.predictive:
            raise ValueError("this learner declares no prediction head (P is reported n/a, contract v4 7.2)")
        g_hist = jnp.asarray(obs_history["grid"], F32)
        v_hist = jnp.asarray(obs_history["vec"], F32)
        T, B = int(g_hist.shape[0]), int(g_hist.shape[1])
        plan = jnp.asarray(actions_plan, jnp.int32)
        if plan.shape != (B, self.A, int(h)):
            raise ValueError(f"actions_plan must be int[{B}, {self.A}, {h}]")
        if self.action_blind:                     # the action-blind head is queried with WAIT whatever the plan
            plan = jnp.full_like(plan, schema.A_WAIT)
        fst = np.zeros((T, B, self.A), bool) if first is None else np.asarray(first, bool).reshape(T, B, self.A)
        out = [None] * len(self.groups)
        for g, slots in enumerate(self.groups):
            n = B * len(slots)
            sl = jnp.asarray(list(slots))
            h0 = jnp.zeros((n, self.hps[g].hidden), F32) if rec_state is None else jnp.asarray(rec_state[g], F32)
            if h0.shape != (n, self.hps[g].hidden):
                raise ValueError(f"rec_state[{g}] must be [{n}, {self.hps[g].hidden}]")
            obs_g = [self._group_obs({"grid": g_hist[t], "vec": v_hist[t]}, g) for t in range(T)]
            gg = jnp.stack([o["grid"] for o in obs_g])
            vv = jnp.stack([o["vec"] for o in obs_g])
            ff = jnp.asarray(fst[:, :, list(slots)].reshape(T, n))
            pg = plan[:, sl].reshape((n, int(h)))
            out[g] = _jit_predict(self.nets[g])(ls_snapshot["groups"][g]["params"], h0, gg, vv, ff, pg)
        V1, V2, C = (int(x) for x in self.obs_shapes["grid"])
        return {"probs": self._scatter(out, B, (V1, V2, C, self.pred[2]))}

    def bins_of(self, grid):
        return np.asarray(nets.obs_bins(jnp.asarray(grid), self.pred[2] if self.pred else 4))

    # ------------------------------------------------------------------ learning
    def _group_batch(self, batch, g):
        """The group's own slots of a [T, B, A, ...] batch, flattened to [T, B * n_g, ...]; masked slots invalid."""
        slots = self.groups[g]
        sl = jnp.asarray(list(slots))
        T, B = batch["first"].shape[:2]
        n = B * len(slots)

        def take(x, tail):
            x = jnp.asarray(x)[:, :, sl]
            return x.reshape((T, n) + tail)

        vec = jnp.asarray(batch["vec"], F32)[:, :, sl]
        if self.id_input:
            oh = jnp.broadcast_to(jnp.eye(self.A, dtype=F32)[sl], vec.shape[:3] + (self.A,))
            vec = jnp.concatenate([vec, oh], axis=-1)
        mask = jnp.asarray(self.train_mask)
        return {"grid": take(batch["grid"], tuple(self.obs_shapes["grid"])), "vec": vec.reshape((T, n, -1)),
                "first": take(batch["first"], ()), "action": take(batch["action"], ()).astype(jnp.int32),
                "utter": take(batch["utter"], (self.Bw,)).astype(jnp.int32), "logp": take(batch["logp"], ()),
                "value": take(batch["value"], ()), "reward": take(batch["reward"], ()),
                "done": take(batch["done"], ()),
                "valid": take(jnp.asarray(batch["valid"]) & mask[None, None, :], ()),
                "init_hidden": batch["init_hidden"][g],
                "last_value": jnp.asarray(batch["last_value"])[:, sl].reshape(n)}

    def update(self, ls, batch):
        """batch (slots on axis 2): grid/vec [T, B, A, ...], first/action/logp/value/reward/done/valid [T, B, A],
        utter [T, B, A, Bw], init_hidden (list per group, [B * n_g, H]), last_value [B, A]. Each group is updated on
        its own slots only, with masked (train_mask = 0) slots' steps excluded."""
        groups, metrics = self._update_groups(ls["groups"], batch, _jit_update)
        return dict(ls, groups=groups), {k: float(v) for k, v in metrics.items()}

    def _update_groups(self, groups, batch, update_of):
        """One factorised-PPO update of every trainable group (class by class, vmapped over its trainable groups)."""
        groups, metrics = list(groups), {}
        for cls in self.classes:
            tg = [g for g in cls if self.train_mask[list(self.groups[g])].any()]
            if not tg:
                continue
            st = _stack([{k: groups[g][k] for k in ("params", "opt_state", "rng")} for g in tg])
            gb = _stack([self._group_batch(batch, g) for g in tg])
            p, o, r, m = update_of(self.nets[tg[0]], self.hps[tg[0]], self.sym_ent_coef, self.pred)(
                st["params"], st["opt_state"], gb, st["rng"])
            for i, g in enumerate(tg):
                groups[g] = {"params": jax.tree_util.tree_map(lambda x, i=i: x[i], p),
                             "opt_state": jax.tree_util.tree_map(lambda x, i=i: x[i], o),
                             "rng": r[i], "n_updates": groups[g]["n_updates"] + 1}
                metrics.update({f"g{g}/{k}": v[i] for k, v in m.items()})
        return groups, metrics

    # ------------------------------------------------------------------ declarations, save/load
    def param_count(self) -> int:
        return int(sum(tree_param_count(gr["params"]) for gr in self.init()["groups"]))

    def declared_priors(self) -> dict:
        label = {"independent": "independently learning population (one parameter set, optimiser and RNG per slot; "
                                "the only route between learners is the world)",
                 "shared": "SHARED-POLICY POPULATION (report-only; never evidence that two learners agreed on a "
                           "protocol, ruling M10)",
                 "groups": "groups: shared within a group, independent across groups"}[self.spec.mode]
        return dict(TRACK_A_COMMON, learner=self.name, population=label, spec=self.spec.to_dict(),
                    groups=[list(s) for s in self.groups], updates_weights=True,
                    architecture={"policy": "FactorisedActorCriticGRU: action head + utter_bandwidth symbol heads "
                                            "over 0..S (0 = silence), joint log-probability = sum of the heads",
                                  "per_group_hparams": [h.to_dict() for h in self.hps],
                                  "symbol_entropy_coef": self.sym_ent_coef if self.sym_ent_coef is not None
                                  else "= ent_coef",
                                  "symbol_silence_bias": self.sym_silence_bias,
                                  "count_bonus": (self.counter.declaration() if self.counter is not None else
                                                  {"declared": False}),
                                  "prediction_head": ({"declared": True, "aux_loss_coef": self.pred[0],
                                                       "train_horizons": list(self.pred[1]), "n_bins": self.pred[2],
                                                       "targets": "the learner's own coarse observation bins "
                                                                  "(nets.obs_bins) of every window cell and grid "
                                                                  "channel",
                                                       **({"action_blind": "every planned action given to the head "
                                                                           "(training and predict) is replaced by "
                                                                           "WAIT: a memory-only baseline"}
                                                          if self.action_blind else {}),
                                                       **({"window_stride": f"the auxiliary loss uses the windows "
                                                                            f"starting at every {self.pred_stride}th "
                                                                            "step of each sequence"}
                                                          if self.pred_stride != 1 else {})} if self.predictive else
                                                      {"declared": False}),
                                  "agent_id_input": self.id_input},
                    rewards="the environment signal mode declared by the experiment (e.g. team_intake, D6-25); no "
                            "reward for communicating",
                    references=["purejaxrl ppo_rnn.py (Lu et al. 2022)", "Craftax_Baselines ppo_rnn.py"])

    def header(self) -> dict:
        h = {"learner": self.name, "version": self.version, "spec": self.spec.to_dict(),
             "obs_shapes": {k: list(v) for k, v in self.obs_shapes.items()}, "n_actions": self.n_actions,
             "Bw": self.Bw, "S": self.S, "hparams": [h.to_dict() for h in self.hps]}
        if self.sym_ent_coef is not None:
            h["sym_ent_coef"] = self.sym_ent_coef
        if self.sym_silence_bias:
            h["sym_silence_bias"] = self.sym_silence_bias
        if self.predictive:
            h["prediction_head"] = {"coef": self.pred[0], "horizons": list(self.pred[1]), "n_bins": self.pred[2]}
            if self.action_blind:
                h["prediction_head"]["action_blind"] = True
            if self.pred_stride != 1:
                h["prediction_head"]["window_stride"] = self.pred_stride
        if self.counter is not None:
            h["count_bonus"] = self.counter.declaration()
        return h

    def save(self, ls) -> bytes:
        keep = {"groups": ls["groups"], "hidden": ls["hidden"]}
        return serialization.msgpack_serialize({"header": json.dumps(self.header(), sort_keys=True),
                                                "ls": serialization.to_state_dict(to_numpy_tree(keep))})

    def load(self, data: bytes) -> dict:
        payload = serialization.msgpack_restore(data)
        if json.loads(payload["header"]) != json.loads(json.dumps(self.header(), sort_keys=True)):
            raise ValueError("checkpoint header does not match this population learner")
        template = self.init()
        restored = serialization.from_state_dict(template, payload["ls"])
        return jax.tree_util.tree_map(lambda t, x: jnp.asarray(x, dtype=jnp.asarray(t).dtype), template, restored)


def train_python(E, PL: PopLearner, ls, n_updates: int, key, n_steps: int = 16):
    """Contract-level loop for population learners over an object env with step(actions[B, A], utter[B, A, Bw])
    (VecEnv v3 on either backend, or a toy). Returns (ls, curve)."""
    key, k = jax.random.split(key)
    obs = E.reset(k)
    B, A = E.n_worlds, E.n_agents
    first = np.ones((B, A), bool)
    ls = dict(ls, hidden=[jnp.zeros((B * len(s), PL.hps[g].hidden), F32) for g, s in enumerate(PL.groups)])
    curve = []
    for u in range(n_updates):
        h0 = list(ls["hidden"])
        cols = {k: [] for k in ("grid", "vec", "first", "action", "utter", "logp", "value", "reward", "done", "valid")}
        for _ in range(n_steps):
            key, k = jax.random.split(key)
            (a, ut), ls = PL.act(ls, obs, k, first=first)
            obs2, r, done, info = E.step(a, ut)
            for name, val in (("grid", obs["grid"]), ("vec", obs["vec"]), ("first", first), ("action", a),
                              ("utter", ut), ("logp", ls["last_logp"]), ("value", ls["last_value"]),
                              ("reward", np.asarray(r, np.float32)), ("done", np.asarray(done, bool)),
                              ("valid", np.asarray(info["valid"], bool))):
                cols[name].append(np.asarray(val))
            first = np.asarray(done, bool)
            obs = obs2
        batch = {k: jnp.asarray(np.stack(v)) for k, v in cols.items()}
        batch["init_hidden"] = h0
        batch["last_value"] = jnp.asarray(PL.values(ls, obs, first))
        ls, m = PL.update(ls, batch)
        m.update(update=u + 1, reward_mean=float(batch["reward"][batch["valid"]].mean()))
        curve.append(m)
    return ls, curve


def make_pop_act(PL: PopLearner, B: int):
    """Traceable acting / value functions of a population over B worlds (PopLearner.act / values inside jit, with
    the same per-class vmapped step and per-group keys fold_in(key, g)):
        act(groups, hidden, obs, first, key) -> (actions [B, A], utter [B, A, Bw], logp [B, A], value [B, A], hidden)
        values(groups, hidden, obs, first) -> value [B, A]"""
    A, Bw, G = PL.A, PL.Bw, len(PL.groups)

    def scatter(parts, tail, dtype):
        out = jnp.zeros((B, A) + tail, dtype)
        for g, x in enumerate(parts):
            out = out.at[:, jnp.asarray(PL.groups[g])].set(x.reshape((B, len(PL.groups[g])) + tail).astype(dtype))
        return out

    def act(groups, hidden, obs, first, k):
        acts, utts, lps, vals, hid = ([None] * G for _ in range(5))
        for cls in PL.classes:
            O, F, H = PL._class_inputs(cls, obs, first, hidden)
            K = jnp.stack([jax.random.fold_in(k, g) for g in cls])
            P = _stack([groups[g]["params"] for g in cls])
            h, a, u, lp, v = jax.vmap(_step_fn(PL.nets[cls[0]]))(P, H, O, F, K)
            for i, g in enumerate(cls):
                acts[g], utts[g], lps[g], vals[g], hid[g] = a[i], u[i], lp[i], v[i], h[i]
        return (scatter(acts, (), jnp.int32), scatter(utts, (Bw,), jnp.int32), scatter(lps, (), F32),
                scatter(vals, (), F32), hid)

    def values(groups, hidden, obs, first):
        out = [None] * G
        for cls in PL.classes:
            O, F, H = PL._class_inputs(cls, obs, first, hidden)
            P = _stack([groups[g]["params"] for g in cls])
            v = jax.vmap(lambda p, h, o, f, net=PL.nets[cls[0]]: _flat_heads(net, p, h, o, f)[3])(P, H, O, F)
            for i, g in enumerate(cls):
                out[g] = v[i]
        return scatter(out, (), F32)

    return act, values


@dataclass(frozen=True)
class TransitionStoreSpec:
    """Learner-side transition store (for an evaluator-side episodic k-NN predictor, EL_L2_design 5b; D6-72).

    Every update, `k` windows of the update's own rollout are sampled (per device) uniformly without replacement
    among the windows (t, world slot, agent slot) whose steps t .. t + max(horizons) are all valid with no episode
    start inside (the prediction head's training windows), with the key fold_in(the update's rollout key, 0x57A3):
    the training computation and its RNG stream are unchanged. Per sampled window the trainer emits, as metrics
    "_store/<field>" [n_updates, k, ...]: bins (obs_bins of the agent's grid at t, uint8), vec (its vector at t),
    actions (its own actions t .. t + max(h) - 1), target_h<h> (obs_bins of its grid at t + h, uint8), t, slot,
    agent, update (1-based index of the update the rollout feeds), ok (False for padding when fewer than k windows
    exist) and, with a VecEnv functional env, world (the pool index of the slot's world) and tick (the world's
    episode tick at t). These two are bookkeeping for the store's header (training-pool seeds); the learner never
    receives them. The runner writes the samples to durable files; nothing here is evaluator code."""
    k: int = 16
    horizons: tuple = (1, 2)
    n_bins: int = 4

    def to_dict(self) -> dict:
        return {"k_per_update_per_device": int(self.k), "horizons": [int(h) for h in self.horizons],
                "n_bins": int(self.n_bins), "sample_key": "fold_in(update rollout key, 0x57A3)",
                "window_rule": "steps t .. t + max(h) valid, no episode start in t + 1 .. t + max(h)"}


def store_samples(batch, key, spec: TransitionStoreSpec, update_index):
    """The TransitionStoreSpec sample of one rollout batch (grid/vec [T, B, A, ...], action/valid/first [T, B, A])."""
    hmax = max(int(h) for h in spec.horizons)
    T = batch["valid"].shape[0]
    if hmax >= T:
        raise ValueError(f"store horizons {spec.horizons} need rollouts longer than {T} steps")
    ok = batch["valid"][:T - hmax].astype(bool)
    for i in range(1, hmax + 1):
        ok = ok & batch["valid"][i:T - hmax + i].astype(bool) & ~batch["first"][i:T - hmax + i].astype(bool)
    shape = ok.shape                                               # [T - hmax, B, A]
    score = jnp.where(ok, jax.random.uniform(key, shape), -1.0).reshape(-1)
    top, idx = jax.lax.top_k(score, int(spec.k))
    t, b, a = jnp.unravel_index(idx, shape)
    nb = int(spec.n_bins)
    out = {"bins": nets.obs_bins(batch["grid"][t, b, a], nb).astype(jnp.uint8), "vec": batch["vec"][t, b, a],
           "actions": jnp.stack([batch["action"][t + i, b, a] for i in range(hmax)], axis=-1).astype(jnp.int32),
           "t": t.astype(jnp.int32), "slot": b.astype(jnp.int32), "agent": a.astype(jnp.int32),
           "update": jnp.full(t.shape, update_index, jnp.int32), "ok": top >= 0.0}
    if "_world" in batch:                       # the pool index of the slot's world and the world's episode tick at t
        out["world"], out["tick"] = batch["_world"][t, b], batch["_tick"][t, b]
    for h in spec.horizons:
        out[f"target_h{int(h)}"] = nets.obs_bins(batch["grid"][t + int(h), b, a], nb).astype(jnp.uint8)
    return out


def make_pop_train(fe, PL: PopLearner, n_steps: int = 16, n_devices: int = 1, debug: bool = False,
                   store: TransitionStoreSpec | None = None):
    """Fused population trainer over a FunctionalEnv (VecEnv(cfg_v3, "jax").functional(), or a functional toy): the
    same algorithm as train_python (identical key schedule), compiled as one lax.scan over updates, each a rollout of
    `n_steps` (every group acts with its own parameters) and one factorised-PPO update per trainable group on its own
    slots' valid steps (train_mask = 0 slots act but are never learned from).

        init, train = make_pop_train(fe, PL, n_steps)
        carry = init(ls, key)
        carry, metrics = train(carry, n_updates)          # jitted; call repeatedly (checkpoint between calls)
        ls = carry["ls"]                                 # PopLearner state (groups, hidden)
    metrics: per group g/{loss, pg_loss, v_loss, entropy, approx_kl}, reward_mean and, when the env reports episodes,
    stats/{n_agent_ep, n_world_ep, ep_return_sum, ep_len_sum, ep_chem_net_sum} (sums over the update's rollout), each
    [n_updates]; with ep_chem_net also stats/n_agent_ep_pos (agent-episodes ending in the rollout whose ep_chem_net
    is > 0; training telemetry from the env's episode info, never learned from).

    DATA PARALLEL (n_devices > 1; start the process with XLA_FLAGS=--xla_force_host_platform_device_count=n): `fe`
    describes ONE device's worlds (B/n of them); every device runs its own worlds (its own reset key, so its own world
    order) and its own sampling keys (fold_in(key, device)); the learner state is replicated and each group's update
    uses the GLOBAL batch through fppo_update(axis_name="dev") (global masked means, global advantage normalisation,
    summed gradients). `carry["ls"]` and the metrics then carry a leading device axis; `unreplicate(carry)` gives the
    PopLearner state (every replica identical: checked). With n_devices == 1 the trainer is unchanged (bit-identical
    to the single-device code: tests/test_learn_pop.py::test_fused_trainer_equals_python_loop).

    store (TransitionStoreSpec): adds the "_store/*" sample of every update's rollout to the metrics (per device
    under data parallelism); training is unchanged (tests/test_l2_learner.py)."""
    B, A, Bw, G = fe.n_worlds, fe.n_agents, PL.Bw, len(PL.groups)
    if (fe.n_agents, int(getattr(fe, "utter_bandwidth", 0))) != (PL.A, Bw):
        raise ValueError("the environment and the population disagree on n_agents or utter_bandwidth")
    D = int(n_devices)
    axis = "dev" if D > 1 else None

    act, values = make_pop_act(PL, B)
    counter = PL.counter

    def counts0(obs):
        if counter is None:
            return jnp.zeros((), jnp.int32)
        c, _ = counter.step(counter.init_counts((B, A)), obs["grid"], obs["vec"], jnp.ones((B, A), bool))
        return c

    def env_step(es, a, u):
        return fe.step(es, a, u) if Bw else fe.step(es, a)

    def one_update(carry, _):
        ls = carry["ls"]
        h0 = list(ls["hidden"])

        def rollout(c, _):
            es, obs, first, hidden, key, counts = c
            key, k = jax.random.split(key)
            a, u, lp, v, hid = act(ls["groups"], hidden, obs, first, k)
            es2, obs2, r, done, info = env_step(es, a, u)
            r_learn = r.astype(F32)
            if counter is not None:                    # learner-side bonus on the agent's own next observation
                counts, bonus = counter.step(counts, obs2["grid"], obs2["vec"], done.astype(bool))
                r_learn = r_learn + bonus
            row = {"grid": obs["grid"], "vec": obs["vec"], "first": first, "action": a, "utter": u, "logp": lp,
                   "value": v, "reward": r_learn, "reward_ext": r.astype(F32), "done": done.astype(bool),
                   "valid": info["valid"].astype(bool)}
            if store is not None and isinstance(es, dict) and "slot_world" in es:   # store bookkeeping only
                row["_world"], row["_tick"] = es["slot_world"].astype(jnp.int32), es["t"].astype(jnp.int32)
            if "ep_done" in info:                          # episode statistics for training curves (not learned from)
                ed = info["ep_done"].astype(F32)
                row["_stats"] = {"n_agent_ep": jnp.sum(ed),
                                 "n_world_ep": jnp.sum(info["world_done"].astype(F32)) if "world_done" in info
                                 else jnp.zeros((), F32)}
                for kk in ("ep_return", "ep_len", "ep_chem_net"):
                    if kk in info:
                        row["_stats"][kk + "_sum"] = jnp.sum(info[kk].astype(F32) * ed)
                if "ep_chem_net" in info:                  # agent-episodes ending with positive credited intake
                    row["_stats"]["n_agent_ep_pos"] = jnp.sum(ed * (info["ep_chem_net"] > 0).astype(F32))
            return (es2, obs2, done.astype(bool), hid, key, counts), row

        (es, obs, first, hidden, key, counts), batch = jax.lax.scan(
            rollout, (carry["es"], carry["obs"], carry["first"], h0, carry["key"], carry["counts"]), None, n_steps)
        batch = dict(batch, init_hidden=h0, last_value=values(ls["groups"], hidden, obs, first))
        groups, mets = PL._update_groups(ls["groups"], batch,
                                         lambda net, hp, sym, pred: _update_fn(net, hp, sym, pred, axis_name=axis))
        vm = batch["valid"].astype(F32)
        red = (lambda x: x) if axis is None else (lambda x: jax.lax.psum(x, axis))  # noqa: E731
        nv = jnp.maximum(red(jnp.sum(vm)), 1.0)
        mets["reward_mean"] = red(jnp.sum(batch["reward_ext"] * vm)) / nv          # the declared signal only
        if counter is not None:
            mets["bonus_mean"] = red(jnp.sum((batch["reward"] - batch["reward_ext"]) * vm)) / nv
        for kk, vv in batch.get("_stats", {}).items():
            mets["stats/" + kk] = jnp.sum(vv) if axis is None else jax.lax.psum(jnp.sum(vv), axis)
        if store is not None:                         # learner-side transition store (per device, never reduced)
            tg = [g for g in range(G) if PL.train_mask[list(PL.groups[g])].any()]
            u_idx = ls["groups"][tg[0] if tg else 0]["n_updates"] + 1
            for kk, vv in store_samples(batch, jax.random.fold_in(carry["key"], 0x57A3), store, u_idx).items():
                mets["_store/" + kk] = vv
        if debug:                                     # per-device (NOT reduced) rollout data, for trainer tests only
            mets["_dbg/action"] = batch["action"]
            mets["_dbg/reward"] = batch["reward"]
            mets["_dbg/vec_sum"] = jnp.sum(batch["vec"], axis=-1)
            mets["_dbg/first"] = batch["first"]
            mets["_dbg/rollout_key_in"] = carry["key"]
            mets["_dbg/slot_world"] = carry["es"]["slot_world"] if isinstance(carry["es"], dict) and \
                "slot_world" in carry["es"] else jnp.zeros((B,), jnp.int32)
        return {"es": es, "obs": obs, "first": first, "key": key, "counts": counts,
                "ls": dict(ls, groups=groups, hidden=hidden)}, mets

    def init_one(ls, key):
        key, k = jax.random.split(key)
        es, obs = fe.reset(k)
        hidden = [jnp.zeros((B * len(sl), PL.hps[g].hidden), F32) for g, sl in enumerate(PL.groups)]
        return {"es": es, "obs": obs, "first": jnp.ones((B, A), bool), "key": key, "counts": counts0(obs),
                "ls": {"groups": list(ls["groups"]), "hidden": hidden}}

    if D == 1:
        def init(ls, key):
            key, k = jax.random.split(key)
            es, obs = jax.jit(fe.reset)(k)
            hidden = [jnp.zeros((B * len(sl), PL.hps[g].hidden), F32) for g, sl in enumerate(PL.groups)]
            return {"es": es, "obs": obs, "first": jnp.ones((B, A), bool), "key": key, "counts": counts0(obs),
                    "ls": {"groups": list(ls["groups"]), "hidden": hidden}}

        @functools.partial(jax.jit, static_argnums=1)
        def train(carry, n_updates: int):
            return jax.lax.scan(one_update, carry, None, n_updates)

        return init, train

    devices = jax.devices()[:D]
    if len(devices) < D:
        raise RuntimeError(f"{D} devices requested, {len(devices)} available (set XLA_FLAGS="
                           f"--xla_force_host_platform_device_count={D} before importing jax)")

    def init(ls, key):
        keys = jnp.stack([jax.random.fold_in(key, d) for d in range(D)])
        rep = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (D,) + jnp.shape(x)), ls)
        return jax.pmap(init_one, devices=devices)(rep, keys)

    @functools.lru_cache(maxsize=None)
    def _chunk(n_updates: int):
        return jax.pmap(lambda c: jax.lax.scan(one_update, c, None, n_updates), axis_name="dev", devices=devices)

    def train(carry, n_updates: int):
        return _chunk(int(n_updates))(carry)

    return init, train


def unreplicate(carry, check: bool = True) -> dict:
    """The PopLearner state of a data-parallel carry (device 0's replica); with `check`, every replica's parameters
    must be identical (they are updated with the same global gradients)."""
    ls = carry["ls"]
    if check:
        for leaf in jax.tree_util.tree_leaves(ls["groups"]):
            x = np.asarray(leaf)
            if x.ndim and not all(np.array_equal(x[0], x[d]) for d in range(1, x.shape[0])):
                raise AssertionError("data-parallel replicas diverged")
    g = jax.tree_util.tree_map(lambda x: x[0], ls["groups"])
    hid = [jnp.reshape(jnp.asarray(h), (-1,) + jnp.shape(h)[2:]) for h in ls["hidden"]]   # device-major slots
    return {"groups": g, "hidden": hid}
