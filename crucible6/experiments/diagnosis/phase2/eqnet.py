"""WS-DIAG learner-side diagnostic (DEVELOPMENT ONLY): a species-equivariant recurrent actor-critic for PPO.

Hypothesis under test (DIAGNOSIS_PHASE2 section 4): the pilot's PPO network must learn six SEPARATE associations
"matter_k in front -> GRASP(k)" (and remember which k paid), each rewarded only in the worlds where k happens to be
the fuel; it memorises training layouts instead. A network whose species-indexed inputs and actions share weights
(equivariance under any permutation of species ids), with a small recurrent memory PER SPECIES, should learn the
world-invariant rule from the same signal.

Declared architectural prior (Track A): species ids are interchangeable labels. Nothing hidden is used: the network
reads only the v5 observation (matter_k channels, carry_k, the last-action one-hot) and the declared signal through
PPO, exactly like the pilot's PPO.

    EqActorCriticGRU(n_actions, K, grid_names, vec_names, ...)
    * invariant trunk: grid channels without species identity (terrain, heat, blocked, agent, out-of-bounds, signals,
      plus sum and max over species of the matter channels) and the species-free vec entries -> 2 x conv3x3 ->
      dense; concatenated with the mean / max over species of the per-species memories -> dense -> GRU (H);
    * per-species stream (weights shared over k): matter_k and the sum of the other species' matter (+ terrain,
      blocked, agent, out-of-bounds) -> conv3x3 -> dense, with carry_k, last GRASP(k) / RELEASE(k) and the global
      context (denergy, last_ok, energy) -> a GRU cell per species (Hs), so "k was just REACTed and energy rose" can
      be remembered for k;
    * logits: GRASP(k) / RELEASE(k) from a shared head on [trunk, memory_k]; the 10 species-free actions from the
      trunk and the pooled memories; value from the same.
"""
from __future__ import annotations

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

from crucible6.learn.nets import PatchConv3x3

G2 = orthogonal(np.sqrt(2))


class EqCore(nn.Module):
    """One time step (scanned): carry = (h [N,H], m [N,K,Hs])."""
    K: int
    hidden: int
    s_hidden: int

    @nn.compact
    def __call__(self, carry, x):
        h, m = carry
        tz, sz, first = x                       # tz [N, Ht] trunk input; sz [N, K, Fs] species inputs; first [N]
        h = jnp.where(first[:, None], jnp.zeros_like(h), h)
        m = jnp.where(first[:, None, None], jnp.zeros_like(m), m)
        N = h.shape[0]
        m2, _ = nn.GRUCell(features=self.s_hidden, name="species_gru")(m.reshape(N * self.K, -1),
                                                                          sz.reshape(N * self.K, -1))
        m2 = m2.reshape(N, self.K, self.s_hidden)
        pooled = jnp.concatenate([m2.mean(1), m2.max(1)], -1)
        tin = nn.relu(nn.Dense(self.hidden, kernel_init=G2, bias_init=constant(0.0), name="merge")(
            jnp.concatenate([tz, pooled], -1)))
        h2, y = nn.GRUCell(features=self.hidden, name="trunk_gru")(h, tin)
        return (h2, m2), (y, m2)


class EqActorCriticGRU(nn.Module):
    n_actions: int
    K: int
    gi: tuple            # grid channel indices: matter (K), other matter-free channels
    vi: tuple            # vec indices
    hidden: int = 128
    s_hidden: int = 32
    conv_channels: int = 16
    head_gain: float = 0.01

    @nn.compact
    def __call__(self, hc, grid, vec, first):
        T, N = first.shape
        K, H, Hs = self.K, self.hidden, self.s_hidden
        mi, oi, ti = (jnp.asarray(x) for x in self.gi)        # matter idx [K], invariant idx, terrain-like idx
        ci, gk, rk, ctx, vinv = (jnp.asarray(x) for x in self.vi)
        g = grid.reshape((T * N,) + grid.shape[2:]).astype(jnp.float32)
        v = vec.reshape((T * N,) + vec.shape[2:]).astype(jnp.float32)
        mat = g[..., mi]                                                       # [TN, V, V, K]
        tot = mat.sum(-1, keepdims=True)
        ginv = jnp.concatenate([g[..., oi], tot, mat.max(-1, keepdims=True)], -1)
        x = nn.relu(PatchConv3x3(self.conv_channels, name="inv_conv1")(ginv))
        x = nn.relu(PatchConv3x3(self.conv_channels, name="inv_conv2")(x))
        x = nn.relu(nn.Dense(H, kernel_init=G2, bias_init=constant(0.0), name="inv_dense")(x.reshape((T * N, -1))))
        vin = jnp.concatenate([v[:, vinv], v[:, gk].sum(-1, keepdims=True), v[:, rk].sum(-1, keepdims=True)], -1)
        vv = nn.relu(nn.Dense(64, kernel_init=G2, bias_init=constant(0.0), name="inv_vec")(vin))
        tz = jnp.concatenate([x, vv], -1).reshape(T, N, -1)
        # per-species stream, weights shared over k: [TN*K, V, V, Cs]
        V = g.shape[1]
        own = jnp.moveaxis(mat, -1, 1)[..., None]                               # [TN, K, V, V, 1]
        oth = (tot[:, None] - own)                                              # other species' matter (sum)
        terr = jnp.broadcast_to(g[:, None][..., ti], (T * N, K, V, V, len(self.gi[2])))
        sg = jnp.concatenate([own, oth, terr], -1).reshape((T * N * K, V, V, -1))
        sx = nn.relu(PatchConv3x3(8, name="sp_conv")(sg)).reshape((T * N * K, -1))
        sx = nn.relu(nn.Dense(32, kernel_init=G2, bias_init=constant(0.0), name="sp_dense")(sx)).reshape(T * N, K, 32)
        svec = jnp.stack([v[:, ci], v[:, gk], v[:, rk]], -1)                    # [TN, K, 3]
        cvec = jnp.broadcast_to(v[:, ctx][:, None, :], (T * N, K, len(self.vi[3])))
        sz = jnp.concatenate([sx, svec, cvec], -1).reshape(T, N, K, -1)
        h0, m0 = hc[:, :H], hc[:, H:].reshape(N, K, Hs)
        scan = nn.scan(EqCore, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
        (h1, m1), (y, mseq) = scan(K, H, Hs, name="core")((h0, m0), (tz, sz, first))
        pooled = jnp.concatenate([mseq.mean(2), mseq.max(2)], -1)              # [T, N, 2Hs]
        a = nn.relu(nn.Dense(H, kernel_init=G2, bias_init=constant(0.0), name="pi_trunk")(
            jnp.concatenate([y, pooled], -1)))
        base = nn.Dense(self.n_actions - 2 * K, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0),
                        name="pi_base")(a)                                     # [T, N, 10]
        sp_in = jnp.concatenate([jnp.broadcast_to(y[:, :, None, :], (T, N, K, H)), mseq], -1)
        sp = nn.relu(nn.Dense(64, kernel_init=G2, bias_init=constant(0.0), name="pi_sp_hidden")(sp_in))
        sp = nn.Dense(2, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0), name="pi_sp")(sp)
        # action order: WAIT MOVE TURN_L TURN_R | GRASP(0..K-1) | RELEASE(0..K-1) | REACT APPLY_HEAT EMIT(...)
        logits = jnp.concatenate([base[..., :4], sp[..., 0], sp[..., 1], base[..., 4:]], -1)
        c = nn.relu(nn.Dense(H, kernel_init=G2, bias_init=constant(0.0), name="v_trunk")(
            jnp.concatenate([y, pooled], -1)))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(c)[..., 0]
        return jnp.concatenate([h1, m1.reshape(N, K * Hs)], -1), logits, value


def layout_indices(cfg):
    from crucible6 import schema
    g = list(schema.obs_grid_channels(cfg))
    v = list(schema.obs_vec_fields(cfg))
    K = cfg.chemistry.n_species
    mi = tuple(g.index(f"matter_{k}") for k in range(K))
    oi = tuple(i for i, n in enumerate(g) if not n.startswith("matter_"))
    ti = tuple(g.index(n) for n in g if n.startswith("terrain_") or n in ("blocked", "agent", "out_of_bounds"))
    ci = tuple(v.index(f"carry_{k}") for k in range(K))
    gk = tuple(v.index(f"last_action_{schema.a_grasp(cfg, k)}") for k in range(K))
    rk = tuple(v.index(f"last_action_{schema.a_release(cfg, k)}") for k in range(K))
    ctx = tuple(v.index(n) for n in ("energy", "denergy", "last_ok"))
    species = set(ci) | set(gk) | set(rk)
    vinv = tuple(i for i in range(len(v)) if i not in species)
    assert schema.a_grasp(cfg, 0) == 4 and schema.a_release(cfg, 0) == 4 + K and schema.a_react(cfg) == 4 + 2 * K
    return (mi, oi, ti), (ci, gk, rk, ctx, vinv)


def make_eq_classes():
    import importlib
    ppo_rnn = importlib.import_module("crucible6.learn.ppo_rnn")     # (crucible6.learn exports a function ppo_rnn)
    from crucible6.learners.ppo_adapter import RecurrentPPO

    class EqPPO(ppo_rnn.PPORNN):
        name = "ppo_rnn_species_eq"
        S_HIDDEN = 32

        def __init__(self, cfg, seed, hp=None, n_actors=None):
            super().__init__(cfg, seed, hp=hp, n_actors=n_actors)
            gi, vi = layout_indices(cfg)
            self.K = cfg.chemistry.n_species
            self.net = EqActorCriticGRU(n_actions=self.n_actions, K=self.K, gi=gi, vi=vi, hidden=self.hp.hidden,
                                        s_hidden=self.S_HIDDEN, conv_channels=self.hp.conv_channels,
                                        head_gain=self.hp.head_gain)
            self._update_jit = ppo_rnn._jit_update(self.net, self.hp)
            self._psj = ppo_rnn._jit_policy_step(self.net)

        def initial_hidden(self, n: int):
            return jnp.zeros((n, self.hp.hidden + self.K * self.S_HIDDEN), jnp.float32)

        def architecture(self) -> dict:
            return {"net": "EqActorCriticGRU (species-equivariant, per-species GRU memory)",
                    "hidden": self.hp.hidden, "species_hidden": self.S_HIDDEN, "param_count": self.param_count()}

        def declared_priors(self) -> dict:
            d = super().declared_priors()
            d.update(learner=self.name, architecture=self.architecture(),
                     inductive_bias="species ids are interchangeable labels: species-indexed inputs and actions "
                                    "share weights (permutation equivariance); per-species recurrent memory")
            return d

    class EqRecurrentPPO(RecurrentPPO):
        name = "recurrent_ppo_species_eq"

        def make_core(self, config, seed):
            return EqPPO(config, seed, hp=self._core_kw.get("hp") or ppo_rnn.PPOHParams())

    return EqPPO, EqRecurrentPPO
