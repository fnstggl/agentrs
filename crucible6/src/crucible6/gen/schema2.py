"""DEPRECATED re-export shim. The contract v2 configuration and schema now live in ``crucible6.config`` (M2Config,
WorldConfig.m2) and ``crucible6.schema`` (v2 fields, action ids, action_factors, event_fields, hidden params).
This module only keeps branches that imported the staging names working; new code imports config/schema.
"""
from __future__ import annotations

from ..config import SCHEMA_VERSION_V2, ChemistryBudget, M2Config, WorldConfig  # noqa: F401
from ..schema import (ACTION_TYPES, EX_FIRE_COST, V2_SCALAR_PARAMS, V2_SPECIES_PARAMS, VM_STATUS,  # noqa: F401
                      a_activate, a_attach, a_detach, a_exec, a_mark, a_push, action_cost, action_cost_table,
                      action_factors, event_fields, n_actions, param_fields, state_fields, v1_n_actions)
from ..schema import HIDDEN_PARAMS as HIDDEN_PARAMS_V2  # noqa: F401
from ..schema import decode_action as decode  # noqa: F401

WorldConfigV2 = WorldConfig
"""Alias: WorldConfig has the ``m2`` field now."""


def v2_config(m2: M2Config | None = None, chemistry: ChemistryBudget | None = None, **kw) -> WorldConfig:
    """A v2 world config (default M2Config unless given)."""
    if chemistry is not None:
        kw["chemistry"] = chemistry
    return WorldConfig(m2=m2 if m2 is not None else M2Config(), **kw)


def m2_of(cfg) -> M2Config | None:
    return getattr(cfg, "m2", None)


def hidden_params(cfg) -> tuple[str, ...]:
    return HIDDEN_PARAMS_V2
