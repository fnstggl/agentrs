"""Contract v4 (INTERFACE_CONTRACTS_v4.md + lead rulings N1-N15) as jaxb reads it: config, action ids, fields.

Source of truth: `crucible6.config` (M4Config, SensorProfile.instruments, WorldConfig.m4) and `crucible6.schema`
(v4-aware since the schema4 patch ef76a632e: state / event fields, action ids, costs and observation names include
the v4 additions on a v4 config). jaxb reads every v4 name through this module.

Readings shared with ref v4 (CD, docs/status/CD.json "contract_issues_v4", adopted by N15):
  V4-3 VERIFY is charged `verify_step_cost` and fails; formal_bridge = True is refused (N10; jaxb raises like L11);
  V4-4 MEASURE succeeds on any in-bounds front cell (ROCK included) for every q, read at the agent's turn;
  V4-5 noise: value + u - n, u = rng.uniform_int(noise_key, tick, STREAM_ENV, NOISE_INDEX + slot, 2n + 1), where
       noise_key (C6-ISO-15) is the run's uint32 MEASURE-noise key carried in the jaxb params layout as NOISE_KEY
       (``layout.params_to_jax(..., noise_key=k)`` / ``to_jax`` / ``with_noise_key``), never the world seed; a world
       with measure_noise > 0 refuses to trace without it, and with measure_noise 0 it is ignored;
  V4-6 the FIFO packs frames from position 0, oldest first, appends the frame actually sent, zeroes agents dead at
       step 3 and is not updated with records off;
  V4-7 INSCRIBE writes the start-of-tick buffer (blank erases, ok 1, 0 symbols); per-symbol part unaffordable ->
       fails with the base cost kept; READ of a blank record fails; INSCRIBE needs no profile flag, READ needs marks.
"""
from __future__ import annotations

import dataclasses

from .. import schema as _schema
from ..config import M4Config, SensorProfile, WorldConfig  # noqa: F401

v3_n_actions = _schema.v3_n_actions          # d: the v4 ids follow the v1 / v2 / v3 ids
n_quantities = _schema.n_quantities          # Q = K + 4 (heat, matter_k, excite, deg, mass)
record_len = _schema.record_len              # L_rec
speech_bandwidth = _schema.speech_bandwidth  # B_s: the v3 bandwidth, 1 in emit mode
a_measure, a_inscribe, a_read, a_verify = _schema.a_measure, _schema.a_inscribe, _schema.a_read, _schema.a_verify
state_fields = _schema.state_fields          # v4 fields appended after the v3 ones (v4 adds no params)
event_fields = _schema.event_fields
check_config = _schema.check_v4_config       # m2 and m3 required; records need marks; formal_bridge refused (N10)
NOISE_INDEX = 1 << 30                        # V4-5: the rng index range of MEASURE noise (respawn never uses it)
NOISE_KEY = "noise_key"                      # C6-ISO-15: params-layout entry of the run's MEASURE-noise key (uint32)


def check_noise_key(noise_key):
    """The run's MEASURE-noise key as a uint32 numpy array (a scalar for one world, [B] for a batch); every entry
    must be an integer in [0, 2**32)."""
    import numpy as np
    a = np.asarray(noise_key)
    if a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"noise_key must be an integer (array), got dtype {a.dtype}")
    if a.size and (int(a.min()) < 0 or int(a.max()) >= 1 << 32):
        raise ValueError("noise_key must be in [0, 2**32)")
    return a.astype(np.uint32)


def m4_of(cfg):
    return getattr(cfg, "m4", None)


def is_v4(cfg) -> bool:
    return m4_of(cfg) is not None


def speech_frames(cfg) -> int:
    """Frames held in agent_speech: L_rec // B_s (the remaining L_rec - B_s * frames positions stay 0)."""
    return record_len(cfg) // speech_bandwidth(cfg)


def profile_instruments(profile) -> bool:
    return bool(getattr(profile, "instruments", True))


def v3_cfg(cfg) -> WorldConfig:
    """The v3 config of a world (m4 dropped): its schema fields / ids are the v3 prefix of the v4 ones."""
    return dataclasses.replace(cfg, m4=None) if m4_of(cfg) is not None else cfg


def make_cfg(m2=None, m3=None, m4=None, **kw) -> WorldConfig:
    return WorldConfig(m2=m2, m3=m3, m4=m4, **kw)
