"""Experience interface (INTERFACE_CONTRACTS section 5): observations, environment-provided signals, episode API.

    obs = observe(xp, cfg, params_public, state, solid=None)   # {"grid": f32[A,V,V,C], "vec": f32[A,D]}
    r   = signal(xp, cfg, mode, state_prev, state_next)        # f32[A]
    E   = VecEnv(cfg, backend="jax"|"ref", n_worlds=B, mode=..., world_seeds=..., horizon=...)
"""
from .observe import observe, window_coords  # noqa: F401
from .observe import grid_channels as obs_grid_channels, vec_fields as obs_vec_fields, shapes as obs_shapes  # noqa
from .public import assay_map, cell_solid, public_params, sensing_v3, sensing_v3_jax  # noqa: F401
from .signals import MODES, signal  # noqa: F401


def __getattr__(name):  # VecEnv pulls in the world backends lazily (gen/ref/jaxb)
    if name in ("VecEnv", "FunctionalEnv"):
        from . import vecenv
        return getattr(vecenv, name)
    raise AttributeError(name)
