"""Option-PPO: a hierarchical comparison learner (WS-SK; docs/SKILLS.md section 9). Call-and-return options trained
end-to-end with PPO, as a v5 adapter.

    L = OptionPPO(cfg, seed, hp=OptionHParams(...))   # trains; fused path (benchmarks.runner.FusedRunner) and object path
    F = FrozenOptionLearner(cfg, seed, hp=hp)         # the same network at its initial weights, never updated (control)
    L.skill_index()                                   # evaluator-side read of the option chosen at the last act, [N]
    call_capability(L, "discover_skill", traj)        # the learned repertoire (section "discover_skill" below)

Architecture (declared). The encoder and recurrent core are those of recurrent PPO (learn.ppo_rnn / learn.nets
ActorCriticGRU: 2 x 3x3 conv over the egocentric grid, MLP over the internal vector, GRU), with the same
hyperparameters. On the GRU output h_t a policy torso Dense(hidden, relu) feeds three heads over K options:
  * high-level policy pi_Omega(omega | h_t)            Dense(K)
  * termination beta_omega(h_t) = sigmoid(logit)       Dense(K), bias initialised to `term_bias_init` (declared prior:
                                                       the initial mean option duration, about 1 + exp(-bias) steps)
  * intra-option policies pi_omega(a | h_t)            Dense(K x n_actions), one action head per option
and a critic torso Dense(hidden, relu) -> Dense(K + 1): V(h_t, omega_{t-1}) (index K: no option yet, episode start).

Acting (call-and-return; Sutton, Precup & Singh 1999; option-critic architecture, Bacon et al. 2017): with
omega_{t-1} the running option, b_t ~ Bernoulli(beta_{omega_{t-1}}(h_t)) (b_t = 1 at an episode start); if b_t, a new
option omega_t ~ pi_Omega(. | h_t), else omega_t = omega_{t-1}; then a_t ~ pi_{omega_t}(. | h_t). The executed
primitive action a_t is ONE environment transition; an option that runs k steps is k transitions (directive 12).

Learning. The tuple (b_t, omega_t, a_t) is one stochastic decision of an augmented-state policy (state h_t,
omega_{t-1}); its joint log-likelihood log P(b_t | h_t, omega_{t-1}) + b_t log pi_Omega(omega_t | h_t) +
log pi_{omega_t}(a_t | h_t) is the log-probability of PPO's clipped ratio (PPOC, Klissarov et al. 2017; the
augmented-MDP view of DAC, Zhang & Whiteson 2019; also the mechanism of CAM's 8 skills, docs/CAM_AUDIT.md 4.2).
Advantages: GAE(lambda) on the declared environment reward minus a deliberation cost `xi` on every voluntary
termination (Harb et al. 2018), computed inside the update from the stored decisions (an internal training cost;
batch["reward"] is the environment signal only). Entropy bonus: the active option's action entropy plus
`opt_ent_scale` x the high-level entropy on steps where an option is chosen. Everything else (Adam, clipping, value
clipping, minibatches of whole actor sequences, GRU re-run from the rollout's initial hidden state, `valid` masks)
is learn.ppo_rnn's.

Per-step record. The functional `policy_step` returns, in place of PPO's scalar log-probability, an [N, 3] array
(joint log-probability, option index omega_t, termination flag b_t) that only this core's update reads; the fused
harness stores it in the rollout batch unchanged. The recurrent state packs (GRU state [H], omega_{t-1}) per actor.

Evaluator access (never an input to the learner): `skill_index()` (omega_t of every actor at the last act),
`skill_terminated()` (b_t), `skill_levels()` = 1, `set_skill_mask(mask)` (the high-level policy may not choose the
masked options: the evaluator's selection-suppression intervention; episode-level, outside knowledge_state).

No skill content is hand-coded: K, the architecture and the objective are declared; what each option does is learned.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from ..learn import nets
from ..learn.base import TRACK_A_COMMON, LearnerBase, tree_param_count
from ..learn.ppo_rnn import compute_gae, make_optimizer
from .baselines import CoreAdapter
from .interface import CapabilityFailed

F32 = jnp.float32
NEG = -1e9


@dataclass(frozen=True)
class OptionHParams:
    """learn.ppo_rnn.PPOHParams fields (same meaning, same defaults) + the option hyperparameters."""
    lr: float = 3e-4
    anneal_lr: bool = False
    anneal_updates: int = 0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    n_minibatches: int = 4
    n_steps: int = 64
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01
    # options
    n_options: int = 4
    deliberation_cost: float = 0.005       # xi, per voluntary termination, in declared-reward units
    opt_ent_scale: float = 1.0             # high-level entropy weight relative to ent_coef (on choosing steps)
    term_bias_init: float = -2.0           # initial termination probability sigmoid(-2) = 0.12

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_ppo(cls, ppo_hp, **kw):
        """The PPO hyperparameters of `ppo_hp` (learn.ppo_rnn.PPOHParams) + option fields: equal settings."""
        return cls(**{**dataclasses.asdict(ppo_hp), **kw})


class OptionNet(nn.Module):
    """ActorCriticGRU's encoder and GRU, option heads (module docstring)."""
    n_actions: int
    n_options: int = 4
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01
    term_bias_init: float = -2.0

    @nn.compact
    def __call__(self, h, grid, vec, first):
        """h [N, H]; grid [T, N, V, V, C]; vec [T, N, D]; first [T, N] -> h', hi [T,N,K], term [T,N,K],
        intra [T,N,K,A], value [T,N,K+1]."""
        T, N = first.shape
        K, A = self.n_options, self.n_actions
        dense = functools.partial(nn.Dense, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        g = grid.reshape((T * N,) + grid.shape[2:]).astype(F32)
        g = nn.relu(nets.PatchConv3x3(self.conv_channels)(g))
        g = nn.relu(nets.PatchConv3x3(self.conv_channels)(g))
        g = g.reshape((T * N, -1))
        g = nn.relu(dense(self.hidden)(g))
        v = vec.reshape((T * N,) + vec.shape[2:]).astype(F32)
        v = nn.relu(dense(self.vec_hidden)(v))
        z = nn.relu(dense(self.hidden)(jnp.concatenate([g, v], axis=-1)))
        z = z.reshape((T, N, self.hidden))
        h, z = nets.ScannedGRU(self.hidden)(h, (z, first))
        p = nn.relu(dense(self.hidden)(z))
        hi = nn.Dense(K, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0), name="hi")(p)
        term = nn.Dense(K, kernel_init=orthogonal(self.head_gain), bias_init=constant(self.term_bias_init),
                        name="term")(p)
        intra = nn.Dense(K * A, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0), name="intra")(p)
        c = nn.relu(dense(self.hidden)(z))
        value = nn.Dense(K + 1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="value")(c)
        return h, hi, term, intra.reshape((T, N, K, A)), value


def _decide(hi, term, intra, prev, first, key, mask):
    """One call-and-return decision for N actors. hi/term [N, K], intra [N, K, A], prev int [N] (-1 none), first
    bool [N], mask bool [K] (options the high level may choose). -> option, terminated, action, joint logp."""
    N, K = hi.shape
    prev = jnp.where(first, -1, prev)
    has = prev >= 0
    pc = jnp.clip(prev, 0, K - 1)
    bl = jnp.take_along_axis(term, pc[:, None], -1)[:, 0]
    k1, k2, k3 = jax.random.split(key, 3)
    b = jax.random.bernoulli(k1, jax.nn.sigmoid(bl)) | ~has
    hil = hi + jnp.where(mask, 0.0, NEG)[None, :]
    new = jax.random.categorical(k2, hil, axis=-1).astype(jnp.int32)
    opt = jnp.where(b, new, pc)
    al = jnp.take_along_axis(intra, opt[:, None, None], 1)[:, 0]
    a = jax.random.categorical(k3, al, axis=-1).astype(jnp.int32)
    lp = _joint_logp(hil, bl, al, has, b, opt, a)
    return opt, b, a, lp


def _joint_logp(hil, bl, al, has, b, opt, a):
    lpb = jnp.where(has, jnp.where(b, jax.nn.log_sigmoid(bl), jax.nn.log_sigmoid(-bl)), 0.0)
    lpo = jnp.where(b, jnp.take_along_axis(jax.nn.log_softmax(hil, -1), opt[..., None], -1)[..., 0], 0.0)
    lpa = jnp.take_along_axis(jax.nn.log_softmax(al, -1), a[..., None], -1)[..., 0]
    return lpb + lpo + lpa


def _prev_options(batch, H):
    """omega_{t-1} per step [T, N] (-1 at episode starts) from the stored decisions and the rollout's initial state."""
    opts = batch["logp"][..., 1].astype(jnp.int32)
    p0 = batch["init_hidden"][:, H].astype(jnp.int32)
    prev = jnp.concatenate([p0[None], opts[:-1]], axis=0)
    return jnp.where(batch["first"], -1, prev)


def option_loss(params, apply_fn, hp: OptionHParams, H: int, init_hidden, mb, adv, targets):
    _, hi, term, intra, val = apply_fn(params, init_hidden[:, :H], mb["grid"], mb["vec"], mb["first"])
    K = hi.shape[-1]
    opt, b, prev = mb["opt"], mb["term"], mb["prev"]
    has = prev >= 0
    pc = jnp.clip(prev, 0, K - 1)
    bl = jnp.take_along_axis(term, pc[..., None], -1)[..., 0]
    al = jnp.take_along_axis(intra, opt[..., None, None], -2)[..., 0, :]
    logp = _joint_logp(hi, bl, al, has, b, opt, mb["action"])
    value = jnp.take_along_axis(val, jnp.where(has, pc, K)[..., None], -1)[..., 0]
    m = mb["valid"].astype(F32)
    msum = jnp.maximum(jnp.sum(m), 1.0)
    mm = lambda x: jnp.sum(x * m) / msum  # noqa: E731
    v_clip = mb["value"] + jnp.clip(value - mb["value"], -hp.clip_eps, hp.clip_eps)
    v_loss = 0.5 * mm(jnp.maximum(jnp.square(value - targets), jnp.square(v_clip - targets)))
    a_mean = mm(adv)
    a_std = jnp.sqrt(mm(jnp.square(adv - a_mean)))
    advn = (adv - a_mean) / (a_std + 1e-8)
    log_ratio = logp - mb["logp"]
    ratio = jnp.exp(log_ratio)
    pg = -jnp.minimum(ratio * advn, jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps) * advn)
    ent_a = mm(nets.categorical_entropy(al))
    ent_o = mm(nets.categorical_entropy(hi) * b.astype(F32))
    total = mm(pg) + hp.vf_coef * v_loss - hp.ent_coef * (ent_a + hp.opt_ent_scale * ent_o)
    aux = {"loss": total, "pg_loss": mm(pg), "v_loss": v_loss, "entropy": ent_a, "option_entropy": ent_o,
           "approx_kl": mm((ratio - 1.0) - log_ratio),
           "clip_frac": mm((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(F32)),
           "termination_rate": mm(jax.nn.sigmoid(bl) * has.astype(F32))}
    return total, aux


def option_update(params, opt_state, batch, rng, *, apply_fn, tx, hp: OptionHParams, H: int, axis_name=None):
    """learn.ppo_rnn.ppo_update with the joint (termination, option, action) likelihood and the deliberation cost."""
    prev = _prev_options(batch, H)
    opt = batch["logp"][..., 1].astype(jnp.int32)
    term = batch["logp"][..., 2] > 0.5
    voluntary = term & (prev >= 0)
    reward = batch["reward"].astype(F32) - hp.deliberation_cost * voluntary.astype(F32)
    adv, targets = compute_gae(reward, batch["value"], batch["done"], batch["last_value"], hp.gamma, hp.gae_lambda)
    N = batch["first"].shape[1]
    nmb = hp.n_minibatches
    assert N % nmb == 0, f"actors ({N}) must be divisible by n_minibatches ({nmb})"
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "value", "valid")}
    seq.update(logp=batch["logp"][..., 0], opt=opt, term=term, prev=prev)
    grad_fn = jax.value_and_grad(option_loss, has_aux=True)

    def epoch(carry, _):
        params, opt_state, rng = carry
        rng, k = jax.random.split(rng)
        perm = jax.random.permutation(k, N)

        def split(x, axis):
            x = jnp.take(x, perm, axis=axis)
            x = jnp.reshape(x, x.shape[:axis] + (nmb, N // nmb) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (jax.tree_util.tree_map(lambda x: split(x, 1), seq), split(batch["init_hidden"], 0),
               split(adv, 1), split(targets, 1))

        def minibatch(carry, xs):
            params, opt_state = carry
            mb, h0, a, t = xs
            (_, aux), grads = grad_fn(params, apply_fn, hp, H, h0, mb, a, t)
            if axis_name is not None:
                grads = jax.lax.pmean(grads, axis_name)
            updates, opt_state = tx.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), aux

        (params, opt_state), aux = jax.lax.scan(minibatch, (params, opt_state), mbs)
        return (params, opt_state, rng), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    metrics = {k: jnp.mean(v) for k, v in aux.items()}
    m = batch["valid"].astype(F32)
    msum = jnp.maximum(jnp.sum(m), 1.0)
    metrics["value_mean"] = jnp.sum(batch["value"] * m) / msum
    metrics["adv_mean"] = jnp.sum(adv * m) / msum
    metrics["voluntary_terminations_per_step"] = jnp.sum(voluntary.astype(F32) * m) / msum
    for k in range(hp.n_options):
        metrics[f"option_{k}_share"] = jnp.sum((opt == k).astype(F32) * m) / msum
    if axis_name is not None:
        metrics = jax.lax.pmean(metrics, axis_name)
    return params, opt_state, rng, metrics


@functools.lru_cache(maxsize=None)
def _jit_init(net):
    return jax.jit(net.init)


@functools.lru_cache(maxsize=None)
def _jit_update(net, hp: OptionHParams):
    return jax.jit(functools.partial(option_update, apply_fn=net.apply, tx=make_optimizer(hp), hp=hp, H=hp.hidden))


@functools.lru_cache(maxsize=None)
def _jit_step(net, H: int):
    def step(params, hidden, obs, first, key, mask):
        h2, hi, term, intra, val = net.apply(params, hidden[:, :H], obs["grid"][None], obs["vec"][None], first[None])
        prev = jnp.where(first, -1, hidden[:, H].astype(jnp.int32))
        opt, b, a, lp = _decide(hi[0], term[0], intra[0], prev, first, key, mask)
        K = hi.shape[-1]
        value = jnp.take_along_axis(val[0], jnp.where(prev >= 0, prev, K)[:, None], -1)[:, 0]
        hidden2 = jnp.concatenate([h2, opt[:, None].astype(F32)], axis=-1)
        rec = jnp.stack([lp, opt.astype(F32), b.astype(F32)], axis=-1)
        return hidden2, a, rec, value
    return jax.jit(step)


@functools.lru_cache(maxsize=None)
def _jit_value(net, H: int):
    def value(params, hidden, obs, first):
        _, hi, _, _, val = net.apply(params, hidden[:, :H], obs["grid"][None], obs["vec"][None], first[None])
        K = hi.shape[-1]
        prev = jnp.where(first, -1, hidden[:, H].astype(jnp.int32))
        return jnp.take_along_axis(val[0], jnp.where(prev >= 0, prev, K)[:, None], -1)[:, 0]
    return jax.jit(value)


class OptionPPOCore(LearnerBase):
    """learn.base functional core of Option-PPO (module docstring)."""

    name = "option_ppo"
    trains = True

    def __init__(self, cfg, seed: int, hp: OptionHParams | None = None, n_actors: int | None = None):
        super().__init__(cfg, seed, n_actors)
        self.hp = hp or OptionHParams()
        hp = self.hp
        if hp.n_options < 1:
            raise ValueError("n_options must be >= 1")
        self.K, self.H = int(hp.n_options), int(hp.hidden)
        self.net = OptionNet(n_actions=self.n_actions, n_options=self.K, hidden=hp.hidden,
                             conv_channels=hp.conv_channels, vec_hidden=hp.vec_hidden, head_gain=hp.head_gain,
                             term_bias_init=hp.term_bias_init)
        self.tx = make_optimizer(hp)
        self._step = _jit_step(self.net, self.H)
        self._update_jit = _jit_update(self.net, hp) if self.trains else None
        self._param_count = None
        self._all = jnp.ones((self.K,), bool)

    # ---------------------------------------------------------------- state
    def init_params(self):
        k = jax.random.PRNGKey(self.seed)
        g = jnp.zeros((1, 1) + tuple(self.obs_shapes["grid"]), F32)
        v = jnp.zeros((1, 1) + tuple(self.obs_shapes["vec"]), F32)
        return _jit_init(self.net)(k, jnp.zeros((1, self.H), F32), g, v, jnp.zeros((1, 1), bool))

    def init(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt_state": self.tx.init(params), "hidden": self.initial_hidden(self.n_actors),
                "rng": jax.random.fold_in(jax.random.PRNGKey(self.seed), 1), "n_updates": jnp.zeros((), jnp.int32)}

    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates")

    def initial_hidden(self, n: int):
        """GRU state zeros and omega_{t-1} = -1 (no option) per actor."""
        return jnp.concatenate([jnp.zeros((n, self.H), F32), -jnp.ones((n, 1), F32)], axis=-1)

    def policy_params(self, ls):
        return ls["params"]

    # ---------------------------------------------------------------- acting
    def apply(self, params, hidden, obs, first):
        """Network forward for one step on flat obs [N, ...] (FLOP accounting): -> h', hi, term, intra, value."""
        out = self.net.apply(params, hidden[:, :self.H], obs["grid"][None], obs["vec"][None], first[None])
        return (out[0],) + tuple(x[0] for x in out[1:])

    def policy_step(self, params, hidden, obs, first, key):
        return self._step(params, hidden, obs, first, key, self._all)

    def policy_value(self, params, hidden, obs, first):
        return _jit_value(self.net, self.H)(params, hidden, obs, first)

    def act(self, ls, obs, key, first=None):
        """learn.base act with the evaluator's optional option mask (ls["option_mask"], never saved)."""
        from ..learn.base import flatten_obs
        flat, lead = flatten_obs(obs, self.obs_shapes)
        n = flat["grid"].shape[0]
        hidden = ls["hidden"]
        if hidden.shape[0] != n:
            hidden = self.initial_hidden(n)
        f = jnp.zeros((n,), bool) if first is None else jnp.reshape(jnp.asarray(first, bool), (n,))
        mask = ls.get("option_mask")
        mask = self._all if mask is None else jnp.asarray(mask, bool)
        hidden, action, rec, value = self._step(self.policy_params(ls), hidden, flat, f, key, mask)
        ls = dict(ls, hidden=hidden, last_logp=rec, last_value=value)
        return jnp.reshape(action, lead), ls

    # ---------------------------------------------------------------- learning
    def update_pure(self, params, opt_state, batch, rng, axis_name=None):
        return option_update(params, opt_state, batch, rng, apply_fn=self.net.apply, tx=self.tx, hp=self.hp,
                             H=self.H, axis_name=axis_name)

    def update(self, ls, batch):
        params, opt_state, rng, metrics = self._update_jit(ls["params"], ls["opt_state"], batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    def save(self, ls) -> bytes:
        return super().save({k: ls[k] for k in self.STATE_KEYS})

    # ---------------------------------------------------------------- declarations
    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = tree_param_count(self.init_params())
        return self._param_count

    def hparams(self) -> dict:
        return self.hp.to_dict()

    def architecture(self) -> dict:
        hp = self.hp
        return {"encoder_grid": f"2 x Conv(3x3, {hp.conv_channels}, SAME, relu) -> Dense({hp.hidden}, relu)",
                "encoder_vec": f"Dense({hp.vec_hidden}, relu)", "merge": f"Dense({hp.hidden}, relu)",
                "core": f"GRUCell({hp.hidden}), reset to zeros at episode start",
                "option_heads": f"torso Dense({hp.hidden}, relu) -> high-level Dense({self.K}), termination "
                                f"Dense({self.K}) (bias {hp.term_bias_init}), intra-option Dense({self.K} x "
                                f"{self.n_actions})",
                "critic": f"Dense({hp.hidden}, relu) -> Dense({self.K + 1}) = V(h, previous option | none)",
                "init": f"orthogonal: sqrt(2) hidden, {hp.head_gain} policy heads, 1.0 value head; zero biases except "
                        f"termination {hp.term_bias_init}; PRNGKey(learner seed)",
                "param_count": self.param_count()}

    def declared_priors(self) -> dict:
        hp = self.hp
        return dict(TRACK_A_COMMON, learner=self.name, updates_weights=self.trains, architecture=self.architecture(),
                    algorithm=("call-and-return options (K learned intra-option policies, learned termination and "
                               "high-level policy) trained end-to-end with PPO on the joint (termination, option, "
                               "action) likelihood, GAE on the declared reward minus a deliberation cost per voluntary "
                               "termination, Adam"),
                    options={"n_options": self.K, "deliberation_cost": hp.deliberation_cost,
                             "opt_ent_scale": hp.opt_ent_scale, "term_bias_init": hp.term_bias_init,
                             "hand_coded_skill_content": None},
                    hyperparameters=self.hparams(),
                    references=["Sutton, Precup & Singh 1999 (options)", "Bacon, Harb & Precup 2017 (option-critic)",
                                "Klissarov et al. 2017 (PPOC)", "Harb et al. 2018 (deliberation cost)",
                                "Zhang & Whiteson 2019 (DAC)", "purejaxrl ppo_rnn.py (Lu et al. 2022)"])


class FrozenOptionCore(OptionPPOCore):
    """Option-PPO's network at its random initialisation (exactly OptionPPOCore(cfg, s)'s initial weights for the same
    seed and hyperparameters), never updated: the matched untrained control (criterion (vi) of docs/SKILLS.md)."""

    name = "option_ppo_frozen"
    trains = False
    STATE_KEYS = ("params", "hidden", "n_updates")

    def init(self) -> dict:
        return {"params": self.init_params(), "hidden": self.initial_hidden(self.n_actors),
                "n_updates": jnp.zeros((), jnp.int32)}

    def update(self, ls, batch):
        return ls, {}

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        d.update(learner=self.name, updates_weights=False,
                 algorithm="none: Option-PPO's network at its random initialisation, never updated (matched control)")
        return d


# ------------------------------------------------------------------------------------------------ v5 adapters
class _OptionAdapter(CoreAdapter):
    """Evaluator accessors and the discover_skill capability shared by the trained learner and its control."""

    def skill_levels(self) -> int:
        return 1

    def skill_count(self) -> int:
        return int(self.core.K)

    def _last(self, col: int):
        rec = None if self.state is None else self.state.get("last_logp")
        if rec is None:
            return None
        return np.asarray(jax.device_get(rec))[:, col]

    def skill_index(self):
        """The option omega_t each actor executes at its last act ([N] int; None before the first act)."""
        x = self._last(1)
        return None if x is None else np.rint(x).astype(np.int64)

    def skill_terminated(self):
        """b_t of each actor at its last act (True where a new option was chosen, incl. episode starts)."""
        x = self._last(2)
        return None if x is None else x > 0.5

    def skill_started(self):
        """Evaluator accessor: True where the actor began a new option execution at its last act (= b_t; a re-chosen
        option starts a new execution)."""
        return self.skill_terminated()

    def set_skill_mask(self, mask=None) -> None:
        """Evaluator selection suppression: the high-level policy may choose only options with mask True (None: all).
        Episode-level control, outside knowledge_state and checkpoints."""
        m = None if mask is None else np.asarray(mask, bool).reshape(-1)
        if m is not None and (m.shape != (self.core.K,) or not m.any()):
            raise ValueError(f"mask must be {self.core.K} booleans with at least one True")
        self.state = dict(self.state, option_mask=None if m is None else jnp.asarray(m))

    def capabilities(self) -> frozenset:
        return frozenset({"discover_skill"})

    def discover_skill(self, trajectories=None) -> dict:
        """The learner's own repertoire (directive 12's LearnedSkill, functional equivalents): per option its index,
        a digest of its learned parameters (intra-option head, its termination and high-level logits), the learned
        initiation (pi_Omega) and termination (beta) mechanisms, predicted consequences UNAVAILABLE (model-free: no
        consequence model), confidence UNAVAILABLE, and, when `trajectories` holds {"option": int [T, N],
        "valid": bool [T, N]} recorded from skill_index(), its execution history (segments, mean extent, share).
        Read-only: nothing in the learner changes."""
        params = jax.device_get(self.state["params"])["params"]
        K, A = self.core.K, self.core.n_actions
        out = []
        for k in range(K):
            h = hashlib.sha256()
            for arr in (np.asarray(params["intra"]["kernel"]).reshape(-1, K, A)[:, k],
                        np.asarray(params["intra"]["bias"]).reshape(K, A)[k],
                        np.asarray(params["term"]["kernel"])[:, k], np.asarray(params["term"]["bias"])[k],
                        np.asarray(params["hi"]["kernel"])[:, k], np.asarray(params["hi"]["bias"])[k]):
                h.update(np.ascontiguousarray(arr, np.float32).tobytes())
            out.append({"skill_id": f"option-{k}", "index": k, "level": 0,
                        "learned_representation": {"kind": "intra-option policy head over the shared GRU state",
                                                   "params_sha256": h.hexdigest()},
                        "initiation_conditions": "learned: chosen by pi_Omega(. | h) when the running option terminates",
                        "termination_conditions": "learned: beta_k(h) = sigmoid(termination logit k)",
                        "predicted_consequences": "UNAVAILABLE (model-free learner: no consequence model)",
                        "confidence": "UNAVAILABLE", "execution_history": None})
        if trajectories is not None:
            try:
                opt = np.asarray(trajectories["option"], np.int64)
                valid = np.asarray(trajectories.get("valid", np.ones(opt.shape, bool)), bool)
            except Exception as e:  # noqa: BLE001
                raise CapabilityFailed(f"trajectories need option [T, N] and valid [T, N]: {e}") from e
            for k in range(K):
                on = (opt == k) & valid
                starts = on & ~np.concatenate([np.zeros((1,) + on.shape[1:], bool), on[:-1]], axis=0)
                n = int(starts.sum())
                out[k]["execution_history"] = {"segments": n, "steps": int(on.sum()),
                                               "mean_extent": float(on.sum() / n) if n else None,
                                               "share_of_steps": float(on.sum() / max(int(valid.sum()), 1))}
        return {"learner": self.name, "n_skills": K, "levels": 1, "skills": out,
                "note": "explicit option indices of the learner; a skill in docs/SKILLS.md's sense needs the "
                        "instrument's functional evidence (crucible6.skills); this list is a candidate list"}

    def describe_architecture(self) -> dict:
        d = super().describe_architecture()
        d["skill_interface"] = {"levels": 1, "n_skills": int(self.core.K), "accessor": "skill_index()",
                                "selection_mask": "set_skill_mask(mask)", "forcing": "UNAVAILABLE"}
        return d

    def _recurrent_state(self) -> dict:
        return {"per_actor_shape": [self.core.H + 1], "reset": "GRU zeros and previous option = none at episode start"}

    def load_checkpoint(self, checkpoint: bytes) -> None:
        """CoreAdapter.load_checkpoint, adopting the checkpoint's learner seed (the core header records it), so that
        save -> load -> save is byte-identical whatever seed this instance was constructed with."""
        import json

        from flax import serialization
        payload = serialization.msgpack_restore(checkpoint)
        seed = int(json.loads(serialization.msgpack_restore(payload["core"])["header"])["seed"])
        if seed != self.seed:
            self.seed = seed
            self.core = self.make_core(self.config, seed)
        super().load_checkpoint(checkpoint)


class OptionPPO(_OptionAdapter):
    name = "option_ppo"
    training_mechanisms = ("PPO clipped surrogate objective on the joint (termination, option, action) likelihood",
                           "clipped value loss on V(h, previous option)",
                           "entropy bonus (action entropy of the running option + high-level entropy when choosing)",
                           "GAE(lambda) cut at episode ends, on the declared reward minus a deliberation cost per "
                           "voluntary option termination",
                           "Adam with global-norm gradient clipping",
                           "backpropagation through time over each rollout (GRU re-run from the rollout's initial "
                           "hidden state)", "update_epochs passes over minibatches of whole actor sequences")

    def make_core(self, config, seed):
        return OptionPPOCore(config, seed, hp=self._core_kw.get("hp") or OptionHParams())


class FrozenOptionLearner(_OptionAdapter):
    """Option-PPO at its random initialisation, never updated (matched control)."""
    name = "option_ppo_frozen"

    def make_core(self, config, seed):
        return FrozenOptionCore(config, seed, hp=self._core_kw.get("hp") or OptionHParams())
