"""The transition store: training-pool experience in the learner's own observation space, for the evaluator-side
memory baselines (episodic k-NN, marginal). WS-EL produces it from training; `StoreBuilder` also builds one from any
trajectories (e.g. evaluator rollouts on TRAINING-pool worlds, for development).

Format ``crucible6/l2-transition-store/v1``: one .npz file with

    header_json   uint8 [n]                 UTF-8 JSON header (below)
    key_bins      uint8 [N, n_key, C]       bins (learn.nets.obs_bins) of the agent's own observation at tick t, at
                                            the header's key_cells (window frame), every grid channel
    actions       int16 [N, h_max]          the agent's own actions a_t .. a_{t + h_max - 1}; -1 after its episode ends
    future_bins   uint8 [N, n_h, n_tgt, C]  bins of its own observation at t + h (h in header horizons) at the
                                            target_cells; 255 when t + h is past the episode's end
    world         int32 [N]                 index into header pool.world_seeds (training pool)
    tick          int32 [N]                 t within the episode
    slot          int16 [N]                 agent slot

Header: {"format", "cfg_sha256" (sha256 of cfg.to_json() without mech_split), "n_bins", "horizons", "h_max",
"key_cells", "target_cells", "channel_names", "pool": {"tag", "world_seeds"} (the seeds actually used of the TRAINING
pool worlds the transitions come from), "source" (free text: the producing run), "n"}.

Nothing in a store is evaluator-side: observations, own actions and training-pool seeds only. The scorer refuses a
store whose pool seeds meet the sealed evaluation seeds (`assert_training_only`).
"""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np

from ... import schema
from .spec import DEFAULT_SPEC, QuerySpec, obs_bins_np, registered_cells

FORMAT = "crucible6/l2-transition-store/v1"
MISSING = 255


def default_key_cells(cfg, spec: QuerySpec = DEFAULT_SPEC) -> list:
    return [tuple(c) for c in registered_cells(cfg, spec)]


def cfg_sha256(cfg) -> str:
    """sha256 of the world configuration WITHOUT its mechanism-split constraints (cfg.m4.mech_split): a store from
    the training pool serves the SAME and NOVEL-PARAM test configurations of the same family (contract 4.2)."""
    import dataclasses
    m4 = getattr(cfg, "m4", None)
    if m4 is not None and getattr(m4, "mech_split", ()):
        cfg = dataclasses.replace(cfg, m4=dataclasses.replace(m4, mech_split=()))
    return hashlib.sha256(cfg.to_json().encode()).hexdigest()


class TransitionStore:
    def __init__(self, header: dict, key_bins, actions, future_bins, world, tick, slot):
        self.header = dict(header)
        self.key_bins = np.asarray(key_bins, np.uint8)
        self.actions = np.asarray(actions, np.int16)
        self.future_bins = np.asarray(future_bins, np.uint8)
        self.world = np.asarray(world, np.int32)
        self.tick = np.asarray(tick, np.int32)
        self.slot = np.asarray(slot, np.int16)
        self.validate()

    def __len__(self):
        return int(self.key_bins.shape[0])

    @property
    def horizons(self) -> list:
        return [int(h) for h in self.header["horizons"]]

    @property
    def key_cells(self) -> list:
        return [tuple(int(v) for v in c) for c in self.header["key_cells"]]

    @property
    def target_cells(self) -> list:
        return [tuple(int(v) for v in c) for c in self.header["target_cells"]]

    def validate(self) -> None:
        h = self.header
        if h.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} store")
        N = len(self)
        nk, nt, C = len(h["key_cells"]), len(h["target_cells"]), len(h["channel_names"])
        shapes = {"key_bins": (N, nk, C), "actions": (N, int(h["h_max"])),
                  "future_bins": (N, len(h["horizons"]), nt, C), "world": (N,), "tick": (N,), "slot": (N,)}
        for k, want in shapes.items():
            if tuple(getattr(self, k).shape) != want:
                raise ValueError(f"store field {k} has shape {getattr(self, k).shape}, expected {want}")
        nb = int(h["n_bins"])
        if N and (self.key_bins.max() >= nb or ((self.future_bins >= nb) & (self.future_bins != MISSING)).any()):
            raise ValueError("store bins out of range")
        if int(h["n"]) != N:
            raise ValueError("store header n differs from its arrays")
        if N and (self.world.min() < 0 or self.world.max() >= len(h["pool"]["world_seeds"])):
            raise ValueError("store world index outside its pool")

    def check_cfg(self, cfg) -> None:
        if self.header["cfg_sha256"] != cfg_sha256(cfg):
            raise ValueError("store was built for another world configuration")
        if list(self.header["channel_names"]) != list(schema.obs_grid_channels(cfg)):
            raise ValueError("store channel layout differs from the configuration's observation")

    # ------------------------------------------------------------------ io
    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, header_json=np.frombuffer(json.dumps(self.header, sort_keys=True).encode(), np.uint8),
                            key_bins=self.key_bins, actions=self.actions, future_bins=self.future_bins,
                            world=self.world, tick=self.tick, slot=self.slot)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "TransitionStore":
        z = np.load(io.BytesIO(data), allow_pickle=False)
        header = json.loads(bytes(z["header_json"]).decode())
        return cls(header, z["key_bins"], z["actions"], z["future_bins"], z["world"], z["tick"], z["slot"])

    def save(self, path) -> None:
        with open(path, "wb") as fh:
            fh.write(self.to_bytes())

    @classmethod
    def load(cls, path) -> "TransitionStore":
        with open(path, "rb") as fh:
            return cls.from_bytes(fh.read())


def assert_training_only(store: TransitionStore, sealed_seeds) -> None:
    """Refuse a store built on any world whose seed is in the sealed evaluation set (requested or used seeds)."""
    sealed = {int(s) for s in sealed_seeds}
    hit = sum(1 for s in store.header["pool"]["world_seeds"] if int(s) in sealed)
    if hit:
        raise ValueError(f"transition store contains {hit} sealed-evaluation world(s); baselines are fitted on "
                         "training-pool data only")


class StoreBuilder:
    """Accumulates per-episode trajectories (learner observations and own actions) into a TransitionStore."""

    def __init__(self, cfg, pool_tag: str, world_seeds, source: str, spec: QuerySpec = DEFAULT_SPEC,
                 key_cells=None, target_cells=None):
        self.cfg, self.spec = cfg, spec
        self.horizons = [int(h) for h in spec.horizons]
        self.h_max = max(self.horizons)
        self.key_cells = [tuple(c) for c in (key_cells or default_key_cells(cfg, spec))]
        self.target_cells = [tuple(c) for c in (target_cells or registered_cells(cfg, spec))]
        self.header = {"format": FORMAT, "cfg_sha256": cfg_sha256(cfg), "n_bins": int(spec.n_bins),
                       "horizons": self.horizons, "h_max": self.h_max,
                       "key_cells": [list(c) for c in self.key_cells],
                       "target_cells": [list(c) for c in self.target_cells],
                       "channel_names": list(schema.obs_grid_channels(cfg)),
                       "pool": {"tag": str(pool_tag), "world_seeds": [int(s) for s in world_seeds]},
                       "source": str(source)}
        self.parts = {k: [] for k in ("key_bins", "actions", "future_bins", "world", "tick", "slot")}

    def add_episode(self, grid, actions, world: int, slots=None) -> None:
        """grid float [T + 1, A, V, V, C] (the episode's observations, oldest first), actions int [T, A] (each slot's
        own actions; actions[t] taken after observing grid[t])."""
        g = np.asarray(grid)
        a = np.asarray(actions)
        T1, A = g.shape[0], g.shape[1]
        if a.shape[0] != T1 - 1:
            raise ValueError("actions must have one row fewer than observations")
        nb = self.spec.n_bins
        ki = np.asarray([c[0] for c in self.key_cells])
        kj = np.asarray([c[1] for c in self.key_cells])
        ti = np.asarray([c[0] for c in self.target_cells])
        tj = np.asarray([c[1] for c in self.target_cells])
        bins_k = obs_bins_np(g[:, :, ki, kj], nb).astype(np.uint8)           # [T + 1, A, n_key, C]
        bins_t = obs_bins_np(g[:, :, ti, tj], nb).astype(np.uint8)           # [T + 1, A, n_tgt, C]
        apad = np.concatenate([a.astype(np.int16), np.full((self.h_max, A), -1, np.int16)], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(apad, self.h_max, axis=0)       # [T + 1, A, h_max]
        for slot in (range(A) if slots is None else slots):
            fut = np.full((T1, len(self.horizons)) + bins_t.shape[2:], MISSING, np.uint8)
            for hi, h in enumerate(self.horizons):
                if h < T1:
                    fut[:T1 - h, hi] = bins_t[h:, slot]
            self.parts["key_bins"].append(bins_k[:, slot])
            self.parts["actions"].append(np.ascontiguousarray(win[:T1, slot]))
            self.parts["future_bins"].append(fut)
            self.parts["world"].append(np.full(T1, int(world), np.int32))
            self.parts["tick"].append(np.arange(T1, dtype=np.int32))
            self.parts["slot"].append(np.full(T1, int(slot), np.int16))

    def build(self) -> TransitionStore:
        C = len(self.header["channel_names"])
        empty = {"key_bins": (0, len(self.key_cells), C), "actions": (0, self.h_max),
                 "future_bins": (0, len(self.horizons), len(self.target_cells), C), "world": (0,), "tick": (0,),
                 "slot": (0,)}
        arr = {k: (np.concatenate(v) if v else np.zeros(empty[k])) for k, v in self.parts.items()}
        return TransitionStore(dict(self.header, n=int(arr["key_bins"].shape[0])), **arr)
