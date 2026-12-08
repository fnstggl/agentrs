"""Recurrent PPO + Intrinsic Curiosity Module (Track A; the intrinsic reward is computed by the LEARNER).

After Pathak, Agrawal, Efros, Darrell, "Curiosity-driven exploration by self-supervised prediction" (ICML 2017) and
Burda et al., "Large-scale study of curiosity-driven learning" (ICLR 2019). Written for this code base; the PPO part
and the extrinsic / intrinsic bookkeeping mirror `learn.rnd` (PPO-RNN + RND) so the two curiosity learners differ
only in the novelty signal:

* feature encoder phi: MLP over the learner's own observation (flattened egocentric grid + internal vector,
  normalised by running mean/std over the observations it received, clipped to [-5, 5]);
* inverse model g(phi(o_t), phi(o_{t+1})) -> logits of a_t (cross-entropy); phi is trained ONLY by this loss, so
  the feature space keeps what the agent's own actions control (Pathak et al.);
* forward model f(phi(o_t), a_t) -> phi(o_{t+1}) (squared error, features stop-gradient);
* intrinsic reward of transition t = 0.5 * mean_j (f(phi_t, a_t) - phi_{t+1})_j^2, 0 when o_{t+1} starts a new
  episode or the agent was dead; divided by a running std of the discounted intrinsic return (Burda's filter);
* two value heads; extrinsic GAE on the environment signal exactly as plain PPO, episodic intrinsic GAE with
  int_gamma; advantage A = A_ext + int_coef * A_int; ICM loss (1 - beta) L_inv + beta L_fwd trained on the PPO
  minibatches with the same optimizer.

The environment signal in the batch is never modified; logs keep `reward_mean` (environment, from the trainer) apart
from `reward_int_raw`, `reward_int`, `icm_inv_loss`, `icm_fwd_loss`, `icm_inv_acc`.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from .. import nets
from ..base import tree_param_count
from ..ppo_rnn import F32, PPOHParams, PPORNN, compute_gae, make_optimizer
from ..rnd import _jit_policy_step2, _jit_value2, _rms_update, rnd_input


@dataclass(frozen=True)
class ICMHParams:
    int_coef: float = 1.0          # weight of the intrinsic advantage (as RND in L1-B)
    int_gamma: float = 0.99
    feat: int = 64                 # phi size
    hidden: int = 256
    beta: float = 0.2              # forward-loss weight (Pathak et al.)
    icm_loss_coef: float = 1.0
    obs_clip: float = 5.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _dense(n, gain=np.sqrt(2)):
    return nn.Dense(n, kernel_init=orthogonal(gain), bias_init=constant(0.0))


class ICM(nn.Module):
    n_actions: int
    hidden: int
    feat: int

    def setup(self):
        self.enc1, self.enc2 = _dense(self.hidden), _dense(self.feat)
        self.inv1, self.inv2 = _dense(self.hidden), _dense(self.n_actions, 0.01)
        self.fwd1, self.fwd2 = _dense(self.hidden), _dense(self.feat, 1.0)

    def phi(self, x):
        return self.enc2(nn.relu(self.enc1(x)))

    def inverse(self, f0, f1):
        return self.inv2(nn.relu(self.inv1(jnp.concatenate([f0, f1], -1))))

    def forward_model(self, f0, a1):
        return self.fwd2(nn.relu(self.fwd1(jnp.concatenate([f0, a1], -1))))

    def __call__(self, x0, x1, a1):
        f0, f1 = self.phi(x0), self.phi(x1)
        return self.inverse(f0, f1), self.forward_model(f0, a1)


@dataclass(frozen=True)
class _Core:
    net: nn.Module
    icm: ICM
    hp: PPOHParams
    ihp: ICMHParams
    n_actions: int


def _icm_terms(core: _Core, p_icm, x0, x1, a):
    """Normalised observations x0, x1 [..., D], actions [...] -> inverse logits, forward error per row (features
    stop-gradient in the forward model), phi(x1)."""
    a1 = jax.nn.one_hot(a, core.n_actions, dtype=F32)
    f0 = core.icm.apply(p_icm, x0, method=ICM.phi)
    f1 = core.icm.apply(p_icm, x1, method=ICM.phi)
    logits = core.icm.apply(p_icm, f0, f1, method=ICM.inverse)
    pred = core.icm.apply(p_icm, jax.lax.stop_gradient(f0), a1, method=ICM.forward_model)
    fwd_err = 0.5 * jnp.mean(jnp.square(pred - jax.lax.stop_gradient(f1)), -1)
    return logits, fwd_err


def _normalised_pairs(core: _Core, extra, batch, axis_name=None):
    nxt_g = jnp.concatenate([batch["grid"][1:], batch["last_grid"][None]], 0)
    nxt_v = jnp.concatenate([batch["vec"][1:], batch["last_vec"][None]], 0)
    x0 = rnd_input(batch["grid"], batch["vec"])
    x1 = rnd_input(nxt_g, nxt_v)
    mask = (batch["valid"] & ~batch["done"]).astype(F32)      # o_{t+1} is the same agent-episode's next observation
    T, N = mask.shape
    obs_rms = _rms_update(extra["obs_rms"], x1.reshape(T * N, -1), mask.reshape(-1), axis_name)
    norm = lambda x: jnp.clip((x - obs_rms["mean"]) / jnp.sqrt(obs_rms["var"] + 1e-8),  # noqa: E731
                              -core.ihp.obs_clip, core.ihp.obs_clip)
    return norm(x0), norm(x1), mask, obs_rms


def _intrinsic(core: _Core, params, extra, batch, axis_name=None):
    ihp = core.ihp
    x0, x1, mask, obs_rms = _normalised_pairs(core, extra, batch, axis_name)
    _, err = _icm_terms(core, params["icm"], x0, x1, batch["action"])
    raw = jax.lax.stop_gradient(err) * mask
    T, N = mask.shape

    def filt(ret, xs):
        r, d = xs
        ret = ret * ihp.int_gamma + r
        return jnp.where(d, 0.0, ret), ret

    ret0 = extra["ret"] if extra["ret"].shape[0] == N else jnp.zeros((N,), F32)
    ret_last, rets = jax.lax.scan(filt, ret0, (raw, batch["done"] | ~batch["valid"]))
    ret_rms = _rms_update(extra["ret_rms"], rets.reshape(-1), batch["valid"].astype(F32).reshape(-1), axis_name)
    r_int = raw / jnp.sqrt(ret_rms["var"] + 1e-8)
    return raw, r_int, x0, x1, mask, dict(extra, obs_rms=obs_rms, ret_rms=ret_rms, ret=ret_last)


def _update_ex(core: _Core, params, opt_state, extra, batch, rng, axis_name=None):
    hp, ihp = core.hp, core.ihp
    tx = make_optimizer(hp)
    raw, r_int, x0, x1, nmask, extra = _intrinsic(core, params, extra, batch, axis_name)
    ve, vi = batch["value"][..., 0], batch["value"][..., 1]
    adv_e, tgt_e = compute_gae(batch["reward"].astype(F32), ve, batch["done"], batch["last_value"][..., 0],
                               hp.gamma, hp.gae_lambda)
    adv_i, tgt_i = compute_gae(r_int, vi, batch["done"], batch["last_value"][..., 1], ihp.int_gamma, hp.gae_lambda)
    adv = adv_e + ihp.int_coef * adv_i
    N = batch["first"].shape[1]
    nmb = hp.n_minibatches
    seq = {k: batch[k] for k in ("grid", "vec", "first", "action", "logp", "valid")}
    seq.update(ve=ve, vi=vi, x0=x0, x1=x1, nmask=nmask, adv=adv, tgt_e=tgt_e, tgt_i=tgt_i)

    def loss_fn(p, h0, mb):
        _, logits, value = core.net.apply(p["ac"], h0, mb["grid"], mb["vec"], mb["first"])
        m = mb["valid"].astype(F32)
        msum = jnp.maximum(jnp.sum(m), 1.0)
        mean = lambda z: jnp.sum(z * m) / msum  # noqa: E731
        logp = nets.categorical_logp(logits, mb["action"])
        vl = 0.0
        for j, (old, tgt) in enumerate(((mb["ve"], mb["tgt_e"]), (mb["vi"], mb["tgt_i"]))):
            v = value[..., j]
            vc = old + jnp.clip(v - old, -hp.clip_eps, hp.clip_eps)
            vl = vl + 0.5 * mean(jnp.maximum(jnp.square(v - tgt), jnp.square(vc - tgt)))
        a_mean = mean(mb["adv"])
        advn = (mb["adv"] - a_mean) / (jnp.sqrt(mean(jnp.square(mb["adv"] - a_mean))) + 1e-8)
        log_ratio = logp - mb["logp"]
        ratio = jnp.exp(log_ratio)
        pg = mean(-jnp.minimum(ratio * advn, jnp.clip(ratio, 1 - hp.clip_eps, 1 + hp.clip_eps) * advn))
        ent = mean(nets.categorical_entropy(logits))
        nm = mb["nmask"]
        nms = jnp.maximum(jnp.sum(nm), 1.0)
        inv_logits, fwd_err = _icm_terms(core, p["icm"], mb["x0"], mb["x1"], mb["action"])
        inv_l = jnp.sum(-nets.categorical_logp(inv_logits, mb["action"]) * nm) / nms
        fwd_l = jnp.sum(fwd_err * nm) / nms
        icm_l = (1.0 - ihp.beta) * inv_l + ihp.beta * fwd_l
        total = pg + hp.vf_coef * vl - hp.ent_coef * ent + ihp.icm_loss_coef * icm_l
        return total, {"loss": total, "pg_loss": pg, "v_loss": vl, "entropy": ent, "icm_inv_loss": inv_l,
                       "icm_fwd_loss": fwd_l,
                       "icm_inv_acc": jnp.sum((jnp.argmax(inv_logits, -1) == mb["action"]) * nm) / nms,
                       "approx_kl": mean((ratio - 1.0) - log_ratio),
                       "clip_frac": mean((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(F32))}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def epoch(carry, _):
        p, o, r = carry
        r, k = jax.random.split(r)
        perm = jax.random.permutation(k, N)

        def split(x, axis):
            x = jnp.take(x, perm, axis=axis)
            x = jnp.reshape(x, x.shape[:axis] + (nmb, N // nmb) + x.shape[axis + 1:])
            return jnp.moveaxis(x, axis, 0)

        mbs = (split(batch["init_hidden"], 0), jax.tree_util.tree_map(lambda z: split(z, 1), seq))

        def minibatch(c, xs):
            p, o = c
            h0, mb = xs
            (_, aux), g = grad_fn(p, h0, mb)
            if axis_name is not None:
                g = jax.lax.pmean(g, axis_name)
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), aux

        (p, o), aux = jax.lax.scan(minibatch, (p, o), mbs)
        return (p, o, r), aux

    (params, opt_state, rng), aux = jax.lax.scan(epoch, (params, opt_state, rng), None, hp.update_epochs)
    metrics = {k: jnp.mean(v) for k, v in aux.items()}
    vm = batch["valid"].astype(F32)
    vs = jnp.maximum(jnp.sum(vm), 1.0)
    nms = jnp.maximum(jnp.sum(nmask), 1.0)
    metrics.update(reward_int_raw=jnp.sum(raw) / nms, reward_int=jnp.sum(r_int * nmask) / nms,
                   adv_ext_std=jnp.sqrt(jnp.sum(jnp.square(adv_e - jnp.sum(adv_e * vm) / vs) * vm) / vs),
                   adv_int_std=jnp.sqrt(jnp.sum(jnp.square(adv_i - jnp.sum(adv_i * vm) / vs) * vm) / vs),
                   value_ext_mean=jnp.sum(ve * vm) / vs, value_int_mean=jnp.sum(vi * vm) / vs,
                   int_ret_std=jnp.sqrt(extra["ret_rms"]["var"]),
                   explained_var=1.0 - (jnp.sum(jnp.square(tgt_e - ve) * vm) / vs) /
                   jnp.maximum(jnp.sum(jnp.square(tgt_e - jnp.sum(tgt_e * vm) / vs) * vm) / vs, 1e-8))
    if axis_name is not None:
        metrics = jax.lax.pmean(metrics, axis_name)
    return params, opt_state, extra, rng, metrics


_intrinsic_jit = jax.jit(_intrinsic, static_argnums=0, static_argnames=("axis_name",))
_update_ex_jit = jax.jit(_update_ex, static_argnums=0, static_argnames=("axis_name",))


@functools.partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _init_all(core: _Core, seed, d_in, grid_shape, vec_shape):
    k = jax.random.PRNGKey(seed)
    g = jnp.zeros((1, 1) + tuple(grid_shape), F32)
    v = jnp.zeros((1, 1) + tuple(vec_shape), F32)
    ac = core.net.init(k, jnp.zeros((1, core.hp.hidden), F32), g, v, jnp.zeros((1, 1), bool))
    x = jnp.zeros((1, d_in), F32)
    icm = core.icm.init(jax.random.fold_in(k, 13), x, x, jnp.zeros((1, core.n_actions), F32))
    return {"ac": ac, "icm": icm}


@functools.lru_cache(maxsize=None)
def _jit_policy_step_full(net):
    """Policy step on the FULL parameter tree (actor-critic under "ac"), so LearnerBase.act works unchanged."""
    step = _jit_policy_step2(net)
    return jax.jit(lambda params, hidden, obs, first, key: step(params["ac"], hidden, obs, first, key))


class PPOICM(PPORNN):
    """`learn.wm.icm`: PPORNN with an ICM curiosity bonus computed by the learner (two value heads, as PPORND)."""

    name = "ppo_icm"
    trains = True
    STATE_KEYS = ("params", "opt_state", "hidden", "rng", "n_updates", "extra")

    def __init__(self, cfg, seed: int, hp: PPOHParams | None = None, icm: ICMHParams | None = None,
                 n_actors: int | None = None):
        self.ihp = icm or ICMHParams()
        super().__init__(cfg, seed, hp=hp, n_actors=n_actors)
        self.net = nets.ActorCriticGRU(n_actions=self.n_actions, hidden=self.hp.hidden,
                                       conv_channels=self.hp.conv_channels, vec_hidden=self.hp.vec_hidden,
                                       head_gain=self.hp.head_gain, n_values=2)
        self.icm = ICM(self.n_actions, self.ihp.hidden, self.ihp.feat)
        self.d_in = int(np.prod(self.obs_shapes["grid"])) + int(self.obs_shapes["vec"][0])
        self._psj = _jit_policy_step_full(self.net)
        self._value_jit = _jit_value2(self.net)
        self.core = _Core(self.net, self.icm, self.hp, self.ihp, self.n_actions)

    def init_params(self):
        return _init_all(self.core, self.seed, self.d_in, tuple(self.obs_shapes["grid"]), tuple(self.obs_shapes["vec"]))

    def init(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt_state": self.tx.init(params), "hidden": self.initial_hidden(self.n_actors),
                "rng": jax.random.fold_in(jax.random.PRNGKey(self.seed), 1), "n_updates": jnp.zeros((), jnp.int32),
                "extra": self.init_extra(None, self.n_actors)}

    def init_extra(self, ls, n_actors: int):
        if ls is not None and "extra" in ls and ls["extra"]["ret"].shape[0] == n_actors:
            return ls["extra"]
        return {"obs_rms": {"mean": jnp.zeros((self.d_in,), F32), "var": jnp.ones((self.d_in,), F32),
                            "count": jnp.asarray(1e-4, F32)},
                "ret_rms": {"mean": jnp.zeros((), F32), "var": jnp.ones((), F32), "count": jnp.asarray(1e-4, F32)},
                "ret": jnp.zeros((n_actors,), F32)}

    def store_extra(self, ls, extra):
        return dict(ls, extra=extra)

    def policy_step(self, params, hidden, obs, first, key):
        return self._psj(params, hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        return self._value_jit(params["ac"], hidden, obs, first)

    def intrinsic_jit(self, params, extra, batch):
        return _intrinsic_jit(self.core, params, extra, batch)

    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        return _update_ex(self.core, params, opt_state, extra, batch, rng, axis_name)

    def update(self, ls, batch):
        extra = self.init_extra(ls, batch["first"].shape[1])
        params, opt_state, extra, rng, metrics = _update_ex_jit(self.core, ls["params"], ls["opt_state"], extra,
                                                                batch, ls["rng"])
        ls = dict(ls, params=params, opt_state=opt_state, extra=extra, rng=rng, n_updates=ls["n_updates"] + 1)
        return ls, {k: float(v) for k, v in metrics.items()}

    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = tree_param_count(self.init_params())
        return self._param_count

    def hparams(self) -> dict:
        return dict(self.hp.to_dict(), icm=self.ihp.to_dict())

    def declared_priors(self) -> dict:
        d = super().declared_priors()
        p = self.init_params()
        arch = self.architecture()
        arch.update(value_heads="2 (extrinsic, intrinsic)",
                    icm=(f"phi MLP {self.d_in}->{self.ihp.hidden}->{self.ihp.feat} (trained by the inverse loss only); "
                         f"inverse MLP 2x{self.ihp.feat}->{self.ihp.hidden}->{self.n_actions}; forward MLP "
                         f"{self.ihp.feat}+{self.n_actions}->{self.ihp.hidden}->{self.ihp.feat}"),
                    param_counts={"actor_critic": tree_param_count(p["ac"]), "icm": tree_param_count(p["icm"])},
                    param_count=self.param_count())
        d.update(learner=self.name, architecture=arch, hyperparameters=self.hparams(),
                 rewards=("environment signal declared by the experiment (extrinsic) + an ICM forward-prediction-"
                          "error bonus computed by the learner from its own consecutive observations and actions "
                          "(intrinsic, never seen by the environment); advantage = A_ext + "
                          f"{self.ihp.int_coef} * A_int"),
                 algorithm="PPO-RNN + intrinsic curiosity module (Pathak et al. 2017)",
                 references=d["references"] + ["Pathak et al. 2017, Curiosity-driven exploration by self-supervised "
                                               "prediction", "Burda et al. 2019, Large-scale study of curiosity-driven "
                                               "learning"])
        return d


def ppo_icm(cfg, seed: int, **kw) -> PPOICM:
    return PPOICM(cfg, seed, **kw)
