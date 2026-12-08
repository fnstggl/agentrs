"""Compute accounting (contract v5 section 6; directive Part III section 11, Part IV 26.1).

    meter = ComputeMeter()                     # starts the clocks
    meter.snapshot() -> {"cpu_seconds", "cpu_seconds_children", "gpu_seconds", "gpu_note", "wall_clock_seconds",
                         "peak_rss_bytes"}
    est = estimate_flops(core, ls, n_actors, n_steps)   # FlopEstimate (per actor-step inference, per update training)

* cpu_seconds: user + system time of this process (all threads; getrusage RUSAGE_SELF) since the meter started;
  cpu_seconds_children: the same for reaped child processes (e.g. world-pool generation workers).
* gpu_seconds: 0.0 when the process has no GPU device (the Crucible rule: JAX_PLATFORMS=cpu); otherwise None (not
  measured here). CPU-hours and GPU-hours are never combined.
* peak_rss_bytes: the process's maximum resident set size (ru_maxrss, kB on Linux) - a lifetime peak of the process,
  not of the run alone (recorded as such).
* FLOPs: XLA's own cost analysis of the compiled, loop-free per-step functions (`compiled.cost_analysis()["flops"]`)
  gives inference FLOPs per actor step (the policy step) and forward FLOPs per sample (the network forward). Training
  FLOPs of a PPO update are estimated as 3 x forward FLOPs per sample x samples processed (update_epochs x n_steps x
  actors; the 3x forward+backward rule of Kaplan et al. 2020). Loops are not multiplied by XLA's cost analysis, so
  whole-update analysis is not used. A learner that does not train has training FLOPs 0; a learner without planning
  has planning FLOPs 0. Anything not estimable is None.
"""
from __future__ import annotations

import os
import resource
import time
from typing import NamedTuple


def gpu_devices() -> list:
    try:
        import jax
        return [d for d in jax.devices() if d.platform not in ("cpu",)]
    except Exception:  # noqa: BLE001
        return []


class ComputeMeter:
    def __init__(self):
        self._wall0 = time.monotonic()
        self._self0 = resource.getrusage(resource.RUSAGE_SELF)
        self._child0 = resource.getrusage(resource.RUSAGE_CHILDREN)

    def snapshot(self) -> dict:
        s = resource.getrusage(resource.RUSAGE_SELF)
        c = resource.getrusage(resource.RUSAGE_CHILDREN)
        gpus = gpu_devices()
        return {"cpu_seconds": (s.ru_utime - self._self0.ru_utime) + (s.ru_stime - self._self0.ru_stime),
                "cpu_seconds_children": (c.ru_utime - self._child0.ru_utime) + (c.ru_stime - self._child0.ru_stime),
                "gpu_seconds": 0.0 if not gpus else None,
                "gpu_note": "no GPU device in this process" if not gpus else "GPU present; time not measured here",
                "wall_clock_seconds": time.monotonic() - self._wall0,
                "peak_rss_bytes": int(s.ru_maxrss) * 1024,
                "peak_rss_scope": "process lifetime (ru_maxrss)",
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


class FlopEstimate(NamedTuple):
    inference_per_actor_step: float | None      # one policy step for one actor slot
    forward_per_sample: float | None            # one network forward for one sample (training estimate base)
    training_per_update: float | None           # one update on a rollout of n_steps x n_actors
    planning_per_actor_step: float | None
    method: str


def xla_flops(fn, *args) -> float | None:
    """FLOPs of fn(*args) from XLA's cost analysis of the compiled computation (None if unavailable)."""
    import jax
    try:
        ca = jax.jit(fn).lower(*args).compile().cost_analysis()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(ca, (list, tuple)):
        ca = ca[0] if ca else None
    if not ca or "flops" not in ca:
        return None
    return float(ca["flops"])


def _dummy_obs(core, n):
    import jax.numpy as jnp
    return {k: jnp.zeros((n,) + tuple(core.obs_shapes[k]), jnp.float32) for k in ("grid", "vec")}


def estimate_flops(core, ls, n_actors: int, n_steps: int) -> FlopEstimate:
    """Inference FLOPs per actor step of a learn.base core and, for PPO-family cores (hp.update_epochs), training
    FLOPs per update."""
    import jax
    import jax.numpy as jnp
    n = int(n_actors)
    obs = _dummy_obs(core, n)
    first = jnp.zeros((n,), bool)
    params = core.policy_params(ls)
    hidden = core.initial_hidden(n)
    step = xla_flops(lambda p, h, o, f, k: core.policy_step(p, h, o, f, k), params, hidden, obs, first,
                     jax.random.PRNGKey(0))
    inf = None if step is None else step / n
    fwd = None
    if hasattr(core, "apply"):
        f = xla_flops(lambda p, h, o, f_: core.apply(p, h, o, f_), params, hidden, obs, first)
        fwd = None if f is None else f / n
    trains = bool(getattr(core, "trains", False))
    if not trains:
        train = 0.0
        method = "XLA cost_analysis of the compiled policy step; no training"
    elif fwd is not None and hasattr(getattr(core, "hp", None), "update_epochs"):
        train = 3.0 * fwd * core.hp.update_epochs * int(n_steps) * n
        method = ("inference: XLA cost_analysis of the compiled policy step; training: 3 x XLA forward FLOPs per "
                  "sample x update_epochs x n_steps x actors (Kaplan et al. 2020 rule)")
    else:
        train = None
        method = "XLA cost_analysis of the compiled policy step; training FLOPs not estimable for this core"
    return FlopEstimate(inf, fwd, train, 0.0, method)
