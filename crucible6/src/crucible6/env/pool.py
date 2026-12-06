"""Host-side pools of admitted worlds (optimistic resets; see research/EXTERNAL_IMPLEMENTATIONS.md, Craftax notes).

World generation and admission (a 2,000-tick reference run) cost seconds per world, so they never run inside a
jitted step. A `WorldPool` is built once per declared seed set: for every requested world seed s it calls
`gen.generate_admitted(cfg, s)` (deterministic seed walk on rejection; the seed actually used and the rejections
are recorded), keeps the unpadded numpy params (reference backend) and the jaxb-padded params, and the initial
state. VecEnv resets a world slot by indexing into the pool. Training and sealed-evaluation pools are built from
disjoint seed sets (checked by `assert_disjoint`).

Pools are optionally cached as .npz + .json under `cache_dir`, keyed by sha256(cfg json, requested seeds, source
hash of crucible6/{config,schema,rng}.py and gen/ ref/), so a changed generator never reuses a stale pool.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import schema
from ..config import WorldConfig

_PKG = Path(__file__).resolve().parents[1]


def generator_source_hash() -> str:
    h = hashlib.sha256()
    files = [_PKG / n for n in ("config.py", "schema.py", "rng.py")]
    files += sorted((_PKG / "gen").glob("*.py")) + sorted((_PKG / "ref").glob("*.py"))
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _cfg_from_json(js: str) -> WorldConfig:
    cfg = WorldConfig.from_json(js)         # v1 and v2 (m2 rebuilt as M2Config; V2-12)
    if cfg.to_json() != js:
        raise ValueError("world-pool config json does not round-trip through WorldConfig")
    return cfg


def _build_one(args):
    cfg_json, seed = args
    from .. import gen
    cfg = _cfg_from_json(cfg_json)
    params, state0, rep, used = gen.generate_admitted(cfg, int(seed))
    summary = {"seed_requested": int(seed), "seed_used": int(used), "tries": int(rep.get("tries", 1)),
               "rejections": rep.get("rejections", []), "n_reactions": int(params["rx_reactants"].shape[0]),
               "n_sources": int(params["src_species"].shape[0])}
    return params, state0, summary


@dataclass
class WorldPool:
    cfg: WorldConfig
    seeds: list                                   # requested world seeds (pool order)
    params: list = field(default_factory=list)    # unpadded numpy params per world (reference backend)
    states: list = field(default_factory=list)    # initial states per world
    summaries: list = field(default_factory=list)

    def __len__(self):
        return len(self.seeds)

    @property
    def seeds_used(self) -> list:
        return [s["seed_used"] for s in self.summaries]

    def padded_params(self) -> dict:
        """numpy params padded to the jaxb layout and stacked on a leading pool axis."""
        from ..jaxb.layout import pad_params
        padded = [pad_params(self.cfg, p) for p in self.params]
        return {k: np.stack([p[k] for p in padded]) for k in padded[0]}

    def stacked_states(self) -> dict:
        return {name: np.stack([s[name] for s in self.states]) for name, _, _ in schema.state_fields(self.cfg)}

    def manifest(self) -> dict:
        return {"cfg": json.loads(self.cfg.to_json()), "seeds_requested": [int(s) for s in self.seeds],
                "seeds_used": self.seeds_used, "summaries": self.summaries,
                "generator_source_hash": generator_source_hash()}

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, cfg: WorldConfig, seeds, workers: int = 8, cache_dir: str | os.PathLike | None = None,
              log=None) -> "WorldPool":
        seeds = [int(s) for s in seeds]
        if len(set(seeds)) != len(seeds):
            raise ValueError("world seeds in a pool must be distinct")
        key = None
        if cache_dir is not None:
            h = hashlib.sha256()
            h.update(cfg.to_json().encode())
            h.update(json.dumps(seeds).encode())
            h.update(generator_source_hash().encode())
            key = h.hexdigest()[:24]
            hit = cls._load(cfg, Path(cache_dir), key)
            if hit is not None:
                if log:
                    log(f"pool cache hit {key} ({len(seeds)} worlds)")
                return hit
        jobs = [(cfg.to_json(), s) for s in seeds]
        if workers > 1 and len(seeds) > 1:
            ctx = mp.get_context("spawn")             # never fork a process that may hold JAX threads
            with ctx.Pool(min(workers, len(seeds))) as p:
                out = p.map(_build_one, jobs, chunksize=1)
        else:
            out = [_build_one(j) for j in jobs]
        pool = cls(cfg, seeds, [o[0] for o in out], [o[1] for o in out], [o[2] for o in out])
        if key is not None:
            pool._save(Path(cache_dir), key)
        return pool

    @classmethod
    def build_selected(cls, cfg: WorldConfig, candidate_seeds, n: int, level: int, workers: int = 8,
                       cache_dir: str | os.PathLike | None = None, log=None) -> "WorldPool":
        """Pool of the first n candidate seeds (in order) whose generated world matches ladder `level` and is
        admitted (crucible6.env.ladder). Rejection counts are recorded in summaries[0]["selection"]."""
        from . import ladder
        cands = [int(s) for s in candidate_seeds]
        key = None
        if cache_dir is not None:
            h = hashlib.sha256()
            h.update(cfg.to_json().encode())
            h.update(json.dumps([cands[0], len(cands), n]).encode())
            h.update(ladder.level_json(level).encode())
            h.update((_PKG / "env" / "ladder.py").read_bytes())
            h.update(generator_source_hash().encode())
            key = "L" + h.hexdigest()[:23]
            hit = cls._load(cfg, Path(cache_dir), key)
            if hit is not None:
                if log:
                    log(f"ladder pool cache hit {key} (level {level}, {n} worlds)")
                return hit
        got, reasons, i, chunk = [], {}, 0, max(4 * workers, 32)
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            while len(got) < n and i < len(cands):
                batch = cands[i:i + chunk]
                i += len(batch)
                for res in pool.map(ladder.select_one, [(cfg.to_json(), s, level) for s in batch], chunksize=1):
                    if res[0] is None:
                        r = res[2].split(":")[0]
                        reasons[r] = reasons.get(r, 0) + 1
                    else:
                        got.append(res)
                if log:
                    log(f"level {level}: {len(got)}/{n} worlds after {i} candidates {reasons}")
        if len(got) < n:
            raise RuntimeError(f"level {level}: only {len(got)} of {n} worlds in {len(cands)} candidates")
        got = got[:n]
        summaries = [g[2] for g in got]
        summaries[0] = dict(summaries[0], selection={"candidates_tried": i, "rejections": reasons})
        out = cls(cfg, [s["seed_requested"] for s in summaries], [g[0] for g in got], [g[1] for g in got], summaries)
        if key is not None:
            out._save(Path(cache_dir), key)
        return out

    def _save(self, d: Path, key: str) -> None:
        d.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, (p, s) in enumerate(zip(self.params, self.states)):
            arrays.update({f"p{i}/{k}": v for k, v in p.items()})
            arrays.update({f"s{i}/{k}": v for k, v in s.items()})
        tmp = d / f"pool-{key}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, d / f"pool-{key}.npz")
        (d / f"pool-{key}.json").write_text(json.dumps(self.manifest(), indent=1))

    @classmethod
    def _load(cls, cfg: WorldConfig, d: Path, key: str):
        f, m = d / f"pool-{key}.npz", d / f"pool-{key}.json"
        if not (f.exists() and m.exists()):
            return None
        man = json.loads(m.read_text())
        z = np.load(f)
        n = len(man["seeds_requested"])
        params, states = [], []
        for i in range(n):
            p = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"p{i}/")}
            s = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{i}/")}
            R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
            params.append({name: p[name] for name, _, _ in schema.param_fields(cfg, R, S)})
            states.append({name: s[name] for name, _, _ in schema.state_fields(cfg)})
        return cls(cfg, man["seeds_requested"], params, states, man["summaries"])


def assert_disjoint(*pools_or_seed_lists) -> None:
    """Raise if any two seed sets overlap, comparing both requested seeds and seeds actually used."""
    sets = []
    for p in pools_or_seed_lists:
        if isinstance(p, WorldPool):
            sets.append(set(p.seeds) | set(p.seeds_used))
        else:
            sets.append({int(s) for s in p})
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            both = sets[i] & sets[j]
            if both:
                raise ValueError(f"seed sets {i} and {j} overlap: {sorted(both)[:10]}")
