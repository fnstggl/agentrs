"""Crucible <-> CAM (agentrs.sl) codecs: the world-adapter part of the integration (disclosed in docs/CAM_ADAPTER.md).

CAM's core never sees Crucible arrays directly. As in every world the original superlearner ran in (CAM simulators,
Vending-Bench, Melting Pot), a world adapter turns the agent's own observation into an `agentrs.sl.world.Obs` and the
action space into labelled choices; CAM's network (`agentrs.sl.model.SLCore`) is unchanged. The adapter here:

Observation (`ObsCodec`), from the packed v5 observation {"grid": [V, V, C], "vec": [D]} only:
* grid -> Obs.image. sl's image pathway takes cells of CELL_F = 12 uint8 features (Melting Pot: the 2x2 RGB average of
  an 8-pixel cell). Each window cell's C channels are split into P = ceil(C / 12) pages of 12; the V*V*P (cell, page)
  items are laid out in row-major order on the smallest square G x G >= V*V*P (G <= SLConfig.grid = 16), unused
  positions are 0. sl's image-cell position embedding is a free learned vector per index (model.py Perception.pos),
  so this fixed layout carries no spatial prior beyond item identity. Values are quantised to 8 bits:
  round(255 * clip(x, 0, 1)) (Crucible's grid channels are normalised to [0, 1]; values above 1 saturate, counted).
* vec -> Obs.numbers (named scalar readings; sl applies symlog / Fourier value features). Excluded, because sl feeds
  them to the belief itself as the previous action's label embedding (model.py SLCore.step_belief `prev_a`):
  `last_action_*` and `own_utter_*`. sl reads at most MAX_NUM = 48 numbers; further fields go, in order, into
  entities of ENT_F = 16 features named `vec_block_<j>` (none in v1 / v2 layouts).
* goal -> the empty Obs (no task description exists in Crucible); the world-family token is the constant FAMILY.

Actions (`ActionCodec`), resolved from the configuration:
* bandwidth 0 and n_physical <= MAX_CAND (24): an sl "discrete" space with one label per physical id (schema names).
* otherwise an sl "sequential" grammar: action type, then its argument (types with more than one id), then one slot
  per communication-symbol position (symbols 0..S). Every completed prefix maps to exactly one valid v5 action.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ... import schema
from ...config import WorldConfig
from .sl_import import load

FAMILY = "crucible6"
EXCLUDED_VEC_PREFIXES = ("last_action_", "own_utter_")


class UnsupportedLayout(ValueError):
    """The configuration's observation or action space does not fit sl's fixed input capacities."""


def layout_of(cfg) -> tuple[list[str], list[str], tuple, tuple]:
    """(grid channel names, vec field names, grid shape, vec shape) from the public layout of `cfg`."""
    if isinstance(cfg, WorldConfig):
        shapes = schema.obs_shapes(cfg)
        return (list(schema.obs_grid_channels(cfg)), list(schema.obs_vec_fields(cfg)), tuple(shapes["grid"]),
                tuple(shapes["vec"]))
    shapes = {k: tuple(v) for k, v in cfg.obs_shapes.items()}
    return ([f"grid_{i}" for i in range(shapes["grid"][-1])], [f"vec_{i}" for i in range(shapes["vec"][-1])],
            shapes["grid"], shapes["vec"])


class ObsCodec:
    def __init__(self, cfg, grid_side_max: int = 16):
        sl = load()
        self.sl = sl
        f = sl.featurize
        self.cell_f, self.max_num, self.ent_f, self.max_ent = f.CELL_F, f.MAX_NUM, f.ENT_F, f.MAX_ENT
        self.grid_names, self.vec_names, self.grid_shape, self.vec_shape = layout_of(cfg)
        V, V2, C = self.grid_shape
        if V != V2:
            raise UnsupportedLayout(f"non-square observation window {self.grid_shape}")
        self.V, self.C = V, C
        self.pages = max(1, math.ceil(C / self.cell_f))
        self.items = V * V * self.pages
        self.G = math.ceil(math.sqrt(self.items))
        if self.G > grid_side_max:
            raise UnsupportedLayout(f"{V}x{V} window x {self.pages} pages of {self.cell_f} channels needs a "
                                    f"{self.G}x{self.G} image; sl's image pathway holds at most "
                                    f"{grid_side_max}x{grid_side_max} cells")
        keep = [i for i, n in enumerate(self.vec_names) if not n.startswith(EXCLUDED_VEC_PREFIXES)]
        self.excluded_vec = [n for n in self.vec_names if n.startswith(EXCLUDED_VEC_PREFIXES)]
        self.num_idx = np.asarray(keep[: self.max_num], np.int64)
        self.num_names = [self.vec_names[i] for i in self.num_idx]
        rest = keep[self.max_num:]
        self.blocks = [np.asarray(rest[j:j + self.ent_f], np.int64) for j in range(0, len(rest), self.ent_f)]
        if len(self.blocks) > self.max_ent:
            raise UnsupportedLayout(f"{len(rest)} overflow vec fields exceed sl's entity capacity")
        self.clipped = 0          # grid values outside [0, 1] seen so far (saturated by the 8-bit quantisation)

    def describe(self) -> dict:
        return {"image": {"window": self.V, "channels": self.C, "pages_per_cell": self.pages, "image_side": self.G,
                          "items": self.items, "quantisation": "uint8 round(255*clip(x,0,1))",
                          "layout": "row-major (cell y, cell x, page) on a GxG grid, zero padding"},
                "numbers": list(self.num_names), "vec_blocks_as_entities": [[self.vec_names[i] for i in b]
                                                                            for b in self.blocks],
                "excluded_vec_fields_fed_as_previous_action_embedding": list(self.excluded_vec),
                "goal": "empty Obs", "family_token": FAMILY}

    def images(self, grid: np.ndarray) -> np.ndarray:
        """[N, V, V, C] float -> [N, G, G, CELL_F] uint8."""
        g = np.asarray(grid, np.float32)
        n = g.shape[0]
        self.clipped += int(np.count_nonzero((g < 0.0) | (g > 1.0)))
        q = np.rint(np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)
        pad_c = self.pages * self.cell_f - self.C
        if pad_c:
            q = np.concatenate([q, np.zeros((n, self.V, self.V, pad_c), np.uint8)], -1)
        q = q.reshape(n, self.items, self.cell_f)
        pad_i = self.G * self.G - self.items
        if pad_i:
            q = np.concatenate([q, np.zeros((n, pad_i, self.cell_f), np.uint8)], 1)
        return q.reshape(n, self.G, self.G, self.cell_f)

    def observations(self, grid: np.ndarray, vec: np.ndarray) -> list:
        """Packed [N, ...] arrays -> N `agentrs.sl.world.Obs` (numbers, image, overflow entities)."""
        Obs = self.sl.world.Obs
        imgs = self.images(grid)
        v = np.asarray(vec, np.float32)
        nums = v[:, self.num_idx]
        out = []
        for i in range(v.shape[0]):
            numbers = {name: float(x) for name, x in zip(self.num_names, nums[i])}
            ents = [(f"vec_block_{j}", v[i, b].tolist()) for j, b in enumerate(self.blocks)]
            out.append(Obs(numbers=numbers, image=imgs[i], entities=ents))
        return out

    def features(self, grid: np.ndarray, vec: np.ndarray) -> list:
        """sl's own featurize() of every actor's Obs (hashed ids and values; parameter-free)."""
        fz = self.sl.featurize.featurize
        return [fz(FAMILY, o) for o in self.observations(grid, vec)]

    def goal_features(self) -> dict:
        return self.sl.featurize.featurize(FAMILY, self.sl.world.Obs())


class ActionCodec:
    def __init__(self, cfg):
        sl = load()
        self.max_cand = sl.featurize.MAX_CAND
        if isinstance(cfg, WorldConfig):
            self.n = int(schema.n_actions(cfg))
            self.kinds = [tuple(k) for k in schema.action_factors(cfg)]
            self.bandwidth = int(schema.utter_bandwidth(cfg))
            self.n_symbols = int(cfg.n_symbols)
        else:
            self.n = int(cfg.n_actions)
            self.kinds = [(f"a{i}", 0) for i in range(self.n)]
            self.bandwidth = int(getattr(cfg, "utter_bandwidth", 0) or 0)
            self.n_symbols = int(getattr(cfg, "n_symbols", 0) or 0)
        self.names = [self._name(k) for k in self.kinds]
        self.types = list(dict.fromkeys(t for t, _ in self.kinds))
        self.args = {t: [a for (tt, a) in self.kinds if tt == t] for t in self.types}
        self.id_of = {k: i for i, k in enumerate(self.kinds)}
        if self.bandwidth == 0 and self.n <= self.max_cand:
            self.kind = "discrete"
        else:
            self.kind = "sequential"
            if len(self.types) > self.max_cand or any(len(a) > self.max_cand for a in self.args.values()):
                raise UnsupportedLayout("an action slot has more than sl's MAX_CAND = 24 choices")
            if self.bandwidth and self.n_symbols + 1 > self.max_cand:
                raise UnsupportedLayout("more than 23 communication symbols per slot")
        self.max_len = 1 if self.kind == "discrete" else 2 + self.bandwidth

    def _name(self, kind) -> str:
        t, a = kind
        same = [k for k in getattr(self, "kinds", []) if k[0] == t]
        return t if len(same) <= 1 else f"{t}({a})"

    # ------------------------------------------------------------------ sl ActionSpace
    def space(self):
        AS = load().world.ActionSpace
        if self.kind == "discrete":
            return AS(kind="discrete", labels=list(self.names))
        return AS(kind="sequential", allowed=self.allowed, max_len=self.max_len)

    def allowed(self, prefix: Sequence[str]) -> list:
        """Labels allowed after `prefix` (sl sequential grammar); ["END"] when the action is complete."""
        p = list(prefix)
        if not p:
            return list(self.types)
        t = p[0]
        need_arg = len(self.args[t]) > 1
        k = 1
        if need_arg:
            if len(p) == 1:
                return [f"{t}:{a}" for a in self.args[t]]
            k = 2
        sym_done = len(p) - k
        if sym_done < self.bandwidth:
            return [f"sym:{s}" for s in range(self.n_symbols + 1)]
        return ["END"]

    def to_action(self, labels: Sequence[str]) -> tuple[int, np.ndarray | None]:
        """A completed label sequence -> (physical id, symbols[bandwidth] or None)."""
        if self.kind == "discrete":
            return self.names.index(labels[0]), None
        t = labels[0]
        k = 1
        arg = self.args[t][0]
        if len(self.args[t]) > 1:
            arg = int(labels[1].split(":", 1)[1])
            k = 2
        syms = [int(x.split(":", 1)[1]) for x in labels[k:k + self.bandwidth]]
        if len(syms) != self.bandwidth:
            raise ValueError(f"incomplete action {labels}")
        return self.id_of[(t, arg)], (np.asarray(syms, np.int32) if self.bandwidth else None)

    def to_labels(self, physical_id: int, symbols=None) -> list:
        """The label sequence of a v5 action (inverse of to_action)."""
        if self.kind == "discrete":
            return [self.names[int(physical_id)]]
        t, a = self.kinds[int(physical_id)]
        out = [t] + ([f"{t}:{a}"] if len(self.args[t]) > 1 else [])
        if self.bandwidth:
            out += [f"sym:{int(s)}" for s in np.asarray(symbols).reshape(-1)]
        return out

    def describe(self) -> dict:
        return {"kind": self.kind, "n_physical": self.n, "communication_bandwidth": self.bandwidth,
                "labels": list(self.names) if self.kind == "discrete" else {"types": list(self.types),
                                                                           "max_len": self.max_len}}
