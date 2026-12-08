"""Shared fixtures of the Mode B universe tests (tests/test_universe_*.py). Tiny worlds and networks: software
evidence only."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from crucible6.config import M3Config
from crucible6.universe import UniverseSpec, default_world_config, generated_world

TINY_PPO = {"hidden": 16, "conv_channels": 4, "vec_hidden": 16}


def tiny_cfg(**kw):
    """12 x 12 v4 world, 3 agents, short lives (energy 80) and fast respawn (8 ticks): many deaths and births."""
    base = dict(height=12, width=12, n_agents=3, agent_energy_init=80,
                m3=M3Config(respawn=True, respawn_delay=8))
    base.update(kw)
    return default_world_config(**base)


def tiny_spec(cfg=None, seed: int = 3, slots=("ppo", "ppo", "random"), **kw) -> UniverseSpec:
    base = dict(rollout=16, epoch_ticks=32, checkpoint_every=64, chunk_ticks=32, ppo=dict(TINY_PPO))
    base.update(kw)
    return UniverseSpec(world=generated_world(cfg or tiny_cfg(), seed), slots=tuple(slots), **base)


def tree_digest(root, exclude=("branches",)) -> dict:
    """{relative path: sha256} of every regular file under root (excluding the named top-level directories)."""
    root = Path(root)
    out = {}
    for dp, dn, fn in os.walk(root):
        rel = Path(dp).relative_to(root)
        if rel.parts and rel.parts[0] in exclude:
            dn[:] = []
            continue
        for f in fn:
            p = Path(dp) / f
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out
