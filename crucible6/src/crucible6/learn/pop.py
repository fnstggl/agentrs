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


@functools.lru_cache(maxsize=None)
def _jit_step(net):
    def step(params, hidden, obs, first, key):
        h, logits, sym, value = _flat_heads(net, params, hidden, obs, first)
        ka, ks = jax.random.split(key)
        action = nets.categorical_sample(ka, logits)
        utter = nets.categorical_sample(ks, sym)                                   # [N, Bw]
        logp = nets.categorical_logp(logits, action) + jnp.sum(nets.categorical_logp(sym, utter), axis=-1)
        return h, action, utter, logp, value
    return jax.jit(step)


@functools.lru_cache(maxsize=None)
def _jit_dist(net):
    def dist(params, hidden, obs, first):
        h, logits, sym, value = _flat_heads(net, params, hidden, obs, first)
        return h, jax.nn.softmax(logits, -1), jax.nn.softmax(sym, -1), value
    return jax.jit(dist)


@functools.lru_cache(maxsize=None)
def _jit_init(net):
    return jax.jit(net.init)


@functools.lru_cache(maxsize=None)
def _jit_value(net):
    return jax.jit(lambda params, hidden, obs, first: _flat_heads(net, params, hidden, obs, first)[3])


def joint_logp_entropy(logits, sym, action, utter):
    lp = nets.categorical_logp(logits, action) + jnp.sum(nets.categorical_logp(sym, utter), axis=-1)
    ent = nets.categorical_entropy(logits) + jnp.sum(nets.categorical_entropy(sym), axis=-1)
    return lp, ent


def fppo_update(params, opt_state, batch, rng, *, net, tx, hp: PPOHParams):
    """PPO (as ppo_rnn.ppo_update) on the factorised policy: batch grid/vec [T, N, ...], first/action/logp/value/
    reward/done/valid [T, N], utter [T, N, Bw], init_hidden [N, H], last_value [N]."""
    adv, targets = compute_gae(batch["reward"].astype(F32), batch["value"], batch["done"], batch["last_value"],
                               hp.gamma, hp.gae_lambda)
    N = batch["first"].shape[1]
    nmb = min(hp.n_minibatches, N)
    while N % nmb:
        nmb -= 1
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "utter", "logp", "value", "valid")}

    def loss_fn(p, h0, mb, a, t):
        _, logits, sym, value = net.apply(p, h0, mb["grid"], mb["vec"], mb["first"])
        m = mb["valid"].astype(F32)
        msum = jnp.maximum(jnp.sum(m), 1.0)
        mean = lambda z: jnp.sum(z * m) / msum  # noqa: E731
        logp, ent = joint_logp_entropy(logits, sym, mb["action"], mb["utter"])
        vc = mb["value"] + jnp.clip(value - mb["value"], -hp.clip_eps, hp.clip_eps)
        vl = 0.5 * mean(jnp.maximum(jnp.square(value - t), jnp.square(vc - t)))
        am = mean(a)
        advn = (a - am) / (jnp.sqrt(mean(jnp.square(a - am))) + 1e-8)
        lr = logp - mb["logp"]
        ratio = jnp.exp(lr)
        pg = mean(-jnp.minimum(ratio * advn, jnp.clip(ratio, 1 - hp.clip_eps, 1 + hp.clip_eps) * advn))
        e = mean(ent)
        total = pg + hp.vf_coef * vl - hp.ent_coef * e
        return total, {"loss": total, "pg_loss": pg, "v_loss": vl, "entropy": e,
                       "approx_kl": mean((ratio - 1.0) - lr)}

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
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), aux

        (p, o), aux = jax.lax.scan(minibatch, (p, o), mbs)
        return (p, o, r), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    return params, opt_state, rng, {k: jnp.mean(v) for k, v in aux.items()}


@functools.lru_cache(maxsize=None)
def _jit_update(net, hp: PPOHParams):
    return jax.jit(functools.partial(fppo_update, net=net, tx=make_optimizer(hp), hp=hp))


# ------------------------------------------------------------------------------------------- the population learner
class PopLearner:
    name = "pop_ppo_rnn"
    version = 1

    def __init__(self, cfg, spec: PopulationSpec, seed: int, hp: PPOHParams | None = None):
        self.cfg, self.spec, self.seed = cfg, spec, int(seed)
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
        self.nets = [nets.FactorisedActorCriticGRU(n_actions=self.n_actions, n_sym_heads=self.Bw, n_sym=self.S + 1,
                                                   hidden=h.hidden, conv_channels=h.conv_channels,
                                                   vec_hidden=h.vec_hidden, head_gain=h.head_gain) for h in self.hps]
        self.txs = [make_optimizer(h) for h in self.hps]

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
    def act(self, ls, obs, key, first=None):
        """-> ((actions int32[B, A], utter int32[B, A, Bw]), ls with new recurrent state and last_logp/last_value)."""
        B = int(np.shape(obs["grid"])[0])
        first = np.zeros((B, self.A), bool) if first is None else np.asarray(first, bool).reshape(B, self.A)
        acts, utts, lps, vals, hid = [], [], [], [], []
        for g, slots in enumerate(self.groups):
            o = self._group_obs(obs, g)
            h = ls["hidden"][g]
            if h.shape[0] != B * len(slots):
                h = jnp.zeros((B * len(slots), self.hps[g].hidden), F32)
            f = jnp.asarray(first[:, list(slots)].reshape(-1))
            h, a, u, lp, v = _jit_step(self.nets[g])(ls["groups"][g]["params"], h, o, f, jax.random.fold_in(key, g))
            acts.append(a)
            utts.append(u)
            lps.append(lp)
            vals.append(v)
            hid.append(h)
        ls = dict(ls, hidden=hid, last_logp=self._scatter(lps, B), last_value=self._scatter(vals, B))
        return (self._scatter(acts, B).astype(np.int32), self._scatter(utts, B, (self.Bw,)).astype(np.int32)), ls

    def values(self, ls, obs, first):
        B = int(np.shape(obs["grid"])[0])
        first = np.asarray(first, bool).reshape(B, self.A)
        out = [_jit_value(self.nets[g])(ls["groups"][g]["params"], ls["hidden"][g], self._group_obs(obs, g),
                                        jnp.asarray(first[:, list(s)].reshape(-1)))
               for g, s in enumerate(self.groups)]
        return self._scatter(out, B)

    def policy_dist(self, ls_snapshot, obs, rec_state, first=None) -> dict:
        """EVALUATOR-ONLY probe (causal influence of messages): the policy's distributions for `obs` [B, A, ...] from
        recurrent state `rec_state` (a list per group, as ls["hidden"]); nothing is sampled, updated or stored.
        Returns action_probs [B, A, n_actions], symbol_probs [B, A, Bw, S + 1], value [B, A], rec_state_next."""
        B = int(np.shape(obs["grid"])[0])
        first = np.zeros((B, self.A), bool) if first is None else np.asarray(first, bool).reshape(B, self.A)
        ap, sp, vv, hn = [], [], [], []
        for g, slots in enumerate(self.groups):
            n = B * len(slots)
            h0 = jnp.zeros((n, self.hps[g].hidden), F32) if rec_state is None else jnp.asarray(rec_state[g])
            if h0.shape != (n, self.hps[g].hidden):
                raise ValueError(f"rec_state[{g}] must be [{n}, {self.hps[g].hidden}], got {h0.shape}")
            h, pa, ps, v = _jit_dist(self.nets[g])(ls_snapshot["groups"][g]["params"], h0,
                                                   self._group_obs(obs, g),
                                                   jnp.asarray(first[:, list(slots)].reshape(-1)))
            ap.append(pa)
            sp.append(ps)
            vv.append(v)
            hn.append(h)
        return {"action_probs": self._scatter(ap, B, (self.n_actions,)),
                "symbol_probs": self._scatter(sp, B, (self.Bw, self.S + 1)),
                "value": self._scatter(vv, B), "rec_state_next": hn}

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
        groups = list(ls["groups"])
        metrics = {}
        for g, slots in enumerate(self.groups):
            if not self.train_mask[list(slots)].any():
                continue
            gb = self._group_batch(batch, g)
            st = groups[g]
            p, o, r, m = _jit_update(self.nets[g], self.hps[g])(st["params"], st["opt_state"], gb, st["rng"])
            groups[g] = {"params": p, "opt_state": o, "rng": r, "n_updates": st["n_updates"] + 1}
            metrics.update({f"g{g}/{k}": float(v) for k, v in m.items()})
        return dict(ls, groups=groups), metrics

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
                                  "agent_id_input": self.id_input},
                    rewards="the environment signal mode declared by the experiment (e.g. team_intake, D6-25); no "
                            "reward for communicating",
                    references=["purejaxrl ppo_rnn.py (Lu et al. 2022)", "Craftax_Baselines ppo_rnn.py"])

    def header(self) -> dict:
        return {"learner": self.name, "version": self.version, "spec": self.spec.to_dict(),
                "obs_shapes": {k: list(v) for k, v in self.obs_shapes.items()}, "n_actions": self.n_actions,
                "Bw": self.Bw, "S": self.S, "hparams": [h.to_dict() for h in self.hps]}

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


def make_pop_train(fe, PL: PopLearner, n_steps: int = 16):
    """Fused population trainer over a FunctionalEnv (VecEnv(cfg_v3, "jax").functional(), or a functional toy): the
    same algorithm as train_python (identical key schedule), compiled as one lax.scan over updates, each a rollout of
    `n_steps` (every group acts with its own parameters) and one factorised-PPO update per trainable group on its own
    slots' valid steps (train_mask = 0 slots act but are never learned from).

        init, train = make_pop_train(fe, PL, n_steps)
        carry = init(ls, key)
        carry, metrics = train(carry, n_updates)          # jitted; call repeatedly (checkpoint between calls)
        ls = carry["ls"]                                 # PopLearner state (groups, hidden)
    metrics: per group g/{loss, pg_loss, v_loss, entropy, approx_kl} and reward_mean, each [n_updates]."""
    B, A, Bw, G = fe.n_worlds, fe.n_agents, PL.Bw, len(PL.groups)
    if (fe.n_agents, int(getattr(fe, "utter_bandwidth", 0))) != (PL.A, Bw):
        raise ValueError("the environment and the population disagree on n_agents or utter_bandwidth")
    trainable = [bool(PL.train_mask[list(sl)].any()) for sl in PL.groups]
    upd = [functools.partial(fppo_update, net=PL.nets[g], tx=PL.txs[g], hp=PL.hps[g]) for g in range(G)]

    def scatter(parts, tail, dtype):
        out = jnp.zeros((B, A) + tail, dtype)
        for g, x in enumerate(parts):
            out = out.at[:, jnp.asarray(PL.groups[g])].set(x.reshape((B, len(PL.groups[g])) + tail).astype(dtype))
        return out

    def heads(gparams, hidden, obs, first):
        outs = []
        for g, sl in enumerate(PL.groups):
            f = first[:, jnp.asarray(sl)].reshape(-1)
            outs.append(_flat_heads(PL.nets[g], gparams[g], hidden[g], PL._group_obs(obs, g), f))
        return outs

    def env_step(es, a, u):
        return fe.step(es, a, u) if Bw else fe.step(es, a)

    def one_update(carry, _):
        ls = carry["ls"]
        gparams = [gr["params"] for gr in ls["groups"]]
        h0 = list(ls["hidden"])

        def rollout(c, _):
            es, obs, first, hidden, key = c
            key, k = jax.random.split(key)
            acts, utts, lps, vals, hid = [], [], [], [], []
            for g, (h, logits, sym, value) in enumerate(heads(gparams, hidden, obs, first)):
                ka, ks = jax.random.split(jax.random.fold_in(k, g))
                a = nets.categorical_sample(ka, logits)
                u = nets.categorical_sample(ks, sym)
                acts.append(a)
                utts.append(u)
                lps.append(nets.categorical_logp(logits, a) + jnp.sum(nets.categorical_logp(sym, u), axis=-1))
                vals.append(value)
                hid.append(h)
            a, u = scatter(acts, (), jnp.int32), scatter(utts, (Bw,), jnp.int32)
            es2, obs2, r, done, info = env_step(es, a, u)
            row = {"grid": obs["grid"], "vec": obs["vec"], "first": first, "action": a, "utter": u,
                   "logp": scatter(lps, (), F32), "value": scatter(vals, (), F32), "reward": r.astype(F32),
                   "done": done.astype(bool), "valid": info["valid"].astype(bool)}
            return (es2, obs2, done.astype(bool), hid, key), row

        (es, obs, first, hidden, key), batch = jax.lax.scan(
            rollout, (carry["es"], carry["obs"], carry["first"], h0, carry["key"]), None, n_steps)
        last = [o[3] for o in heads(gparams, hidden, obs, first)]
        batch = dict(batch, init_hidden=h0, last_value=scatter(last, (), F32))
        groups, mets = list(ls["groups"]), {}
        for g in range(G):
            if not trainable[g]:
                continue
            st = groups[g]
            p, o, rr, m = upd[g](st["params"], st["opt_state"], PL._group_batch(batch, g), st["rng"])
            groups[g] = {"params": p, "opt_state": o, "rng": rr, "n_updates": st["n_updates"] + 1}
            mets.update({f"g{g}/{kk}": v for kk, v in m.items()})
        vm = batch["valid"].astype(F32)
        mets["reward_mean"] = jnp.sum(batch["reward"] * vm) / jnp.maximum(jnp.sum(vm), 1.0)
        return {"es": es, "obs": obs, "first": first, "key": key, "ls": dict(ls, groups=groups, hidden=hidden)}, mets

    def init(ls, key):
        key, k = jax.random.split(key)
        es, obs = jax.jit(fe.reset)(k)
        hidden = [jnp.zeros((B * len(sl), PL.hps[g].hidden), F32) for g, sl in enumerate(PL.groups)]
        return {"es": es, "obs": obs, "first": jnp.ones((B, A), bool), "key": key,
                "ls": {"groups": list(ls["groups"]), "hidden": hidden}}

    @functools.partial(jax.jit, static_argnums=1)
    def train(carry, n_updates: int):
        return jax.lax.scan(one_update, carry, None, n_updates)

    return init, train
