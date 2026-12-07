"""World-side helpers at the boundary between the simulator and the experience interface.

* `public_params(params)` removes every schema.HIDDEN_PARAMS key, the jaxb layout masks and the run's MEASURE-noise
  key (WITHHELD; what may be handed to `observe`).
* `cell_solid(xp, cfg, params, state)` computes the physical solidity map (terrain == ROCK or matter mass >=
  solid_mass) on the WORLD side, with the full params (species_mass is hidden). The resulting boolean map is a
  perceivable property of cells (contract 5 lists the `blocked` channel) and is what `observe(..., solid=...)` reads.
  Contract issue EL-C1 (docs/status/EL.json): the contract lists `blocked (solid)` as an observation channel while
  `species_mass` is hidden, so observe cannot compute it from params_public alone.
"""
from __future__ import annotations

from .. import schema
from ..config import WorldConfig


# jaxb layout masks: rx_valid reveals the number of reactions (a property of the hidden law set), src_valid the
# number of sources. Not in schema.HIDDEN_PARAMS (they are backend layout, not schema params) but withheld the same
# way (contract issue EL-C2).
LAYOUT_HIDDEN = ("rx_valid", "src_valid")
# C6-ISO-15: the run's MEASURE-noise key rides in the jaxb params layout (jaxb.m4spec.NOISE_KEY) of worlds with
# measure_noise > 0. It is a run secret, never an observation input (spelled out here: importing crucible6.jaxb would
# switch JAX to x64 as a side effect).
RUN_SECRETS = ("noise_key",)
WITHHELD = tuple(schema.HIDDEN_PARAMS) + LAYOUT_HIDDEN + RUN_SECRETS


def public_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in WITHHELD}


def cell_solid(xp, cfg: WorldConfig, params: dict, state: dict):
    """bool [H, W] for one world (vmap for batches): ROCK, or matter . species_mass >= solid_mass."""
    # Clipping each species count at solid_mass keeps the int32 product exact and overflow-free: species masses are >= 1, so
    # the clipped sum reaches solid_mass exactly when the unclipped one does.
    m = xp.minimum(state["cell_matter"], cfg.solid_mass).astype(xp.int32)
    mass = xp.sum(m * xp.asarray(params["species_mass"]).astype(xp.int32), axis=-1)
    return (state["cell_terrain"] == schema.TERRAIN_ROCK) | (mass >= cfg.solid_mass)


# ------------------------------------------------------------------------------------------------- v3 sensing input
def assay_map(xp, cfg: WorldConfig, params: dict, state: dict):
    """int32 [H, W]: contract v3 4.3, world side (reads hidden reaction params): max(0, max over valid reactions r with
    matter[c] >= rx_reactants[r] and (rx_catalyst[r] == -1 or matter[c, catalyst] >= 1) of rx_delta_e[r]). Padded
    jaxb params are restricted to rx_valid (reading R10: the 4.3 formula only)."""
    reac = xp.asarray(params["rx_reactants"]).astype(xp.int32)          # [R, K]
    R = reac.shape[0]
    matter = xp.asarray(state["cell_matter"]).astype(xp.int32)         # [H, W, K]
    if R == 0:
        return xp.zeros(matter.shape[:2], dtype=xp.int32)
    cat = xp.asarray(params["rx_catalyst"]).astype(xp.int32)           # [R]
    de = xp.asarray(params["rx_delta_e"]).astype(xp.int32)             # [R]
    valid = (xp.asarray(params["rx_valid"]) != 0) if "rx_valid" in params else xp.ones((R,), dtype=bool)
    enough = xp.all(matter[:, :, None, :] >= reac[None, None, :, :], axis=-1)            # [H, W, R]
    K = matter.shape[-1]
    cat_amt = matter[:, :, xp.clip(cat, 0, K - 1)]                                       # [H, W, R]
    cat_ok = (cat[None, None, :] == -1) | (cat_amt >= 1)
    ok = enough & cat_ok & valid[None, None, :]
    return xp.maximum(xp.max(xp.where(ok, de[None, None, :], 0), axis=-1), 0).astype(xp.int32)


def sensing_v3(cfg: WorldConfig, params: dict, state: dict, deliver_filter=None) -> dict:
    """SIMULATOR-ROLE input of the v3 observation (reading R11) for one reference-backend world (numpy):

    * inbox int32 [A(receiver), A(sender), B_obs] = ref.step3.inbox(cfg, params, state, deliver_filter) (3.6, M12,
      receiver-side delivery filter of the evaluation controls);
    * species_seen int32 [A, K] = profile_species_mask[agent_profile[a]] (hidden param; only its effect, zeroed matter
      channels, reaches the observation);
    * assay int32 [H, W] (world-side 4.3) when some profile has the assay sensor, else None;
    * solid bool [H, W] (cell_solid).
    The learner never receives this dict: it receives observe(xp, cfg, public_params(params), state, sensing=...)."""
    import numpy as np
    from ..ref import step3
    m3 = cfg.m3
    inbox = step3.inbox(cfg, params, state, deliver_filter)
    mask = np.asarray(params["profile_species_mask"]).astype(np.int32)
    prof = np.asarray(params["agent_profile"]).astype(np.int64)
    has_assay = any(bool(p.assay) for p in m3.profiles)
    return {"inbox": np.asarray(inbox, np.int32), "species_seen": mask[prof],
            "assay": assay_map(np, cfg, params, state) if has_assay else None,
            "solid": np.asarray(cell_solid(np, cfg, params, state))}


def sensing_v3_jax(cfg: WorldConfig, params: dict, state: dict, frames=None) -> dict:
    """sensing_v3 for ONE world on the jax backend (jaxb-layout params, traceable; vmap over worlds outside). The
    same four entries; reach is jaxb.core_v2.delivery (contract 3.6 + M2; equal to ref.step3.reach, tested in C9 and
    the VecEnv backend comparison). `frames` int32[A(receiver), A(sender), B_obs] (optional) is the RECEIVER-SIDE
    delivery filter in its per-receiver form (ref.step3.inbox's deliver_filter returning [A, A, B]): what each
    receiver gets from each sender instead of the sent frames, still masked by reach (who is within reach never
    changes; the world state is untouched)."""
    import jax.numpy as jnp
    from ..jaxb.core_v2 import delivery
    m3 = cfg.m3
    alive = state["agent_alive"] != 0
    reach = delivery(cfg, params, state["cell_terrain"], state["agent_pos"].astype(jnp.int32), alive)  # [recv, send]
    if schema.utter_bandwidth(cfg) == 0:
        sent = state["agent_signal"].astype(jnp.int32)[:, None]
    else:
        sent = state["agent_utter"].astype(jnp.int32)
    shown = jnp.broadcast_to(sent[None, :, :], (sent.shape[0],) + sent.shape) if frames is None else frames
    inbox = jnp.where(reach[:, :, None], shown, 0).astype(jnp.int32)
    mask = jnp.asarray(params["profile_species_mask"]).astype(jnp.int32)
    has_assay = any(bool(p.assay) for p in m3.profiles)
    return {"inbox": inbox, "species_seen": mask[params["agent_profile"]],
            "assay": assay_map(jnp, cfg, params, state) if has_assay else None,
            "solid": cell_solid(jnp, cfg, params, state)}
