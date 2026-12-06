"""World-side helpers at the boundary between the simulator and the experience interface.

* `public_params(params)` removes every schema.HIDDEN_PARAMS key (what may be handed to `observe`).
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
WITHHELD = tuple(schema.HIDDEN_PARAMS) + LAYOUT_HIDDEN


def public_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in WITHHELD}


def cell_solid(xp, cfg: WorldConfig, params: dict, state: dict):
    """bool [H, W] for one world (vmap for batches): ROCK, or matter . species_mass >= solid_mass."""
    # Clipping each species count at solid_mass keeps the int32 product exact and overflow-free: species masses are >= 1, so
    # the clipped sum reaches solid_mass exactly when the unclipped one does.
    m = xp.minimum(state["cell_matter"], cfg.solid_mass).astype(xp.int32)
    mass = xp.sum(m * xp.asarray(params["species_mass"]).astype(xp.int32), axis=-1)
    return (state["cell_terrain"] == schema.TERRAIN_ROCK) | (mass >= cfg.solid_mass)
