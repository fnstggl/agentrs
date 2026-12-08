"""Held-out evaluation of a Dreamer-style learner's OWN world model (learn.wm.dreamer), learner side only.

    m = heldout_metrics(L, ls, seq, key)     # seq: learner-side arrays [T, N, ...] of real transitions

`seq` holds only what a learner may receive (contract v5 section 4.2): grid, vec (o_t), action, reward, done, valid,
first, and the next observation of the last row (last_grid, last_vec). The model filters each actor's own observation
stream with its posterior (as when acting) and, at every step t, predicts from its state s_t and the action actually
taken a_t, WITHOUT seeing o_{t+1}:

* the next observation o_{t+1} (prior sample -> decoder, mean over `n_samples` latent samples, in observation units);
* the reward r_t and the continuation 1 - done_t of that transition.

Scored on rows that are a real transition whose next observation belongs to the same agent-episode (valid & ~done):
mean squared error of the predicted next observation against
* the persistence baseline (o_{t+1} predicted as o_t) and
* the per-dimension mean baseline (the dataset mean of o_{t+1}),
overall (grid, vec) and on the entries that CHANGED (o_{t+1} != o_t, where persistence is wrong by construction),
per internal-vector dimension; reward error on transitions with a non-zero signal; continuation accuracy. Nothing
here trains the model or touches its state.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from . import common as C
from .dreamer import _model_step, _onehot, _pack, _posterior, _untargets
from .model import WorldModel

F32 = jnp.float32


def _one_step(core, params, rms, carry, grid, vec, first, action, key, n_samples):
    """Filter o_t, then predict (o_{t+1}, r_t, c_t) from (s_t, a_t) without o_{t+1}. Shapes: [N, ...]."""
    k1, k2 = jax.random.split(key)
    h, z = _posterior(core, params["wm"], carry, grid, vec, first, k1)
    a1 = _onehot(action, core.n_actions)
    N = h.shape[0]
    hs, zs, as_ = (jnp.repeat(x, n_samples, 0) for x in (h, z, a1))
    r, c, h2, z2, _ = _model_step(core, params, hs, zs, as_, k2)
    gp, vp = core.wm.apply(params["wm"], jnp.concatenate([h2, z2], -1), method=WorldModel.decode)
    gp, vp = _untargets(core, rms, gp, vp)
    sh = lambda x: x.reshape((N, n_samples) + x.shape[1:]).mean(1)  # noqa: E731
    return _pack(h, z, a1), sh(gp), sh(vp), sh(r), sh(c)


@functools.lru_cache(maxsize=None)
def _jit_scan(core, n_samples):
    def run(params, rms, seq, key):
        N = seq["action"].shape[1]

        def step(carry, x):
            g, v, f, a, k = x
            carry, gp, vp, r, c = _one_step(core, params, rms, carry, g, v, f, a, k, n_samples)
            return carry, (gp, vp, r, c)

        T = seq["action"].shape[0]
        carry0 = jnp.zeros((N, core.carry_dim), F32)
        _, out = jax.lax.scan(step, carry0, (seq["grid"].astype(F32), seq["vec"].astype(F32), seq["first"],
                                             seq["action"], jax.random.split(key, T)))
        return out
    return jax.jit(run)


def predict_sequence(L, ls, seq, key, n_samples: int = 4, chunk: int = 256):
    """One-step predictions for every row of seq [T, N, ...] (actors processed in chunks of `chunk`) ->
    (grid_pred [T, N, V, V, C], vec_pred [T, N, D], reward_pred [T, N], cont_pred [T, N]) as numpy."""
    core = L.core
    T, N = seq["action"].shape
    outs = []
    for i in range(0, N, chunk):
        sub = {k: jnp.asarray(np.asarray(seq[k])[:, i:i + chunk]) for k in ("grid", "vec", "first", "action")}
        outs.append(jax.device_get(_jit_scan(core, int(n_samples))(ls["params"], ls["extra"]["obs_rms"], sub,
                                                                   jax.random.fold_in(key, i))))
    return tuple(np.concatenate([o[j] for o in outs], axis=1) for j in range(4))


def heldout_metrics(L, ls, seq, key=None, n_samples: int = 4, vec_names=None) -> dict:
    """Scores of the learner's own one-step predictions on held-out real transitions (see module docstring)."""
    key = jax.random.PRNGKey(0) if key is None else key
    gp, vp, rp, cp = predict_sequence(L, ls, seq, key, n_samples)
    g = np.asarray(seq["grid"], np.float32)
    v = np.asarray(seq["vec"], np.float32)
    g1 = np.concatenate([g[1:], np.asarray(seq["last_grid"], np.float32)[None]], 0)
    v1 = np.concatenate([v[1:], np.asarray(seq["last_vec"], np.float32)[None]], 0)
    valid = np.asarray(seq["valid"], bool)
    done = np.asarray(seq["done"], bool)
    m = valid & ~done                                                  # o_{t+1} is the same agent-episode's next obs
    r = np.asarray(seq["reward"], np.float32)
    out = {"rows_scored": int(m.sum()), "n_samples": int(n_samples)}

    def mse(pred, tgt, mask):
        d = np.square(pred - tgt)
        return float(d[mask].mean()) if mask.any() else None

    for name, x0, x1, xp in (("grid", g, g1, gp), ("vec", v, v1, vp)):
        tail = x0.shape[2:]
        mm = np.broadcast_to(m.reshape(m.shape + (1,) * len(tail)), x0.shape)
        changed = mm & (x1 != x0)
        mean = x1[m].mean(0)
        out[name] = {"model_mse": mse(xp, x1, mm), "persistence_mse": mse(x0, x1, mm),
                     "mean_baseline_mse": mse(np.broadcast_to(mean, x1.shape), x1, mm),
                     "changed_fraction": float(changed.sum() / max(mm.sum(), 1)),
                     "changed_model_mse": mse(xp, x1, changed), "changed_persistence_mse": mse(x0, x1, changed)}
        if name == "vec":
            per = {}
            for j in range(x0.shape[-1]):
                cj = m & (x1[..., j] != x0[..., j])
                nm = vec_names[j] if vec_names is not None else str(j)
                per[nm] = {"model_mse": mse(xp[..., j], x1[..., j], m), "persistence_mse": mse(x0[..., j], x1[..., j], m),
                           "changed_rows": int(cj.sum()), "changed_model_mse": mse(xp[..., j], x1[..., j], cj),
                           "changed_persistence_mse": mse(x0[..., j], x1[..., j], cj)}
            out["vec_per_dim"] = per
    nz = valid & (r != 0)
    out["reward"] = {"mse_all": mse(rp, r, valid), "zero_predictor_mse_all": mse(np.zeros_like(r), r, valid),
                     "nonzero_rows": int(nz.sum()), "mse_nonzero": mse(rp, r, nz),
                     "zero_predictor_mse_nonzero": mse(np.zeros_like(r), r, nz),
                     "mean_pred_nonzero_pos": float(rp[nz & (r > 0)].mean()) if (nz & (r > 0)).any() else None,
                     "mean_true_nonzero_pos": float(r[nz & (r > 0)].mean()) if (nz & (r > 0)).any() else None,
                     "mean_pred_nonzero_neg": float(rp[nz & (r < 0)].mean()) if (nz & (r < 0)).any() else None,
                     "mean_true_nonzero_neg": float(r[nz & (r < 0)].mean()) if (nz & (r < 0)).any() else None,
                     "corr_nonzero": (float(np.corrcoef(rp[nz], r[nz])[0, 1]) if nz.sum() > 2 and r[nz].std() > 0
                                      and rp[nz].std() > 0 else None)}
    cont_t = ~done
    out["continuation"] = {"accuracy": float(((cp > 0.5) == cont_t)[valid].mean()) if valid.any() else None,
                           "done_rows": int((valid & done).sum()),
                           "recall_done": float((cp[valid & done] < 0.5).mean()) if (valid & done).any() else None}
    return out


def counters_summary(ls) -> dict:
    return C.read_counters(ls["extra"]["counters"])


# ---------------------------------------------------------------------------------------------- offline model fitting
def fit_world_model_offline(L, ls, seq, n_steps: int, batch: int, key, log_every: int = 0, log=None):
    """Diagnostic: train ONLY the world model (encoder, dynamics, decoders, reward / continuation heads; the learner's
    own loss `_wm_loss`) on fixed learner-side sequences seq [T, N, ...] (each actor's stream starting at an episode
    start, zero initial carry), `batch` whole actor streams per step. Returns (ls with updated params["wm"],
    opt_state["wm"] and observation statistics, list of loss rows). Actor, critic and counters are untouched: this is
    a model-capacity probe on fixed behaviour data, never a training regime of the learner."""
    from .dreamer import _rms_update, _wm_loss
    core = L.core
    tx = core.tx("wm")
    data = {k: jnp.asarray(seq[k]) for k in ("grid", "vec", "action", "reward", "done", "valid", "first")}
    N = data["action"].shape[1]
    rms = _rms_update(ls["extra"]["obs_rms"], {"grid": data["grid"], "vec": data["vec"], "valid": data["valid"]})

    @jax.jit
    def step(pwm, opt, k):
        k1, k2 = jax.random.split(k)
        idx = jax.random.choice(k1, N, (batch,), replace=False)
        sub = {kk: jnp.take(v, idx, axis=1) for kk, v in data.items()}
        sub["grid"], sub["vec"] = sub["grid"].astype(F32), sub["vec"].astype(F32)
        carry0 = jnp.zeros((batch, core.carry_dim), F32)
        (_, (aux, _, _)), g = jax.value_and_grad(_wm_loss, argnums=1, has_aux=True)(core, pwm, sub, carry0, k2, rms)
        u, opt = tx.update(g, opt, pwm)
        return optax_apply(pwm, u), opt, aux

    pwm, opt = ls["params"]["wm"], ls["opt_state"]["wm"]
    rows = []
    for i in range(int(n_steps)):
        key, k = jax.random.split(key)
        pwm, opt, aux = step(pwm, opt, k)
        if log_every and (i + 1) % log_every == 0:
            row = dict({kk: float(v) for kk, v in jax.device_get(aux).items()}, step=i + 1)
            rows.append(row)
            if log:
                log(row)
    params = dict(ls["params"], wm=pwm)
    opt_state = dict(ls["opt_state"], wm=opt)
    return dict(ls, params=params, opt_state=opt_state, extra=dict(ls["extra"], obs_rms=rms)), rows


def optax_apply(p, u):
    import optax
    return optax.apply_updates(p, u)
