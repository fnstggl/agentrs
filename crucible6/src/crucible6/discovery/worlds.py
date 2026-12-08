"""EVALUATOR-SIDE world sets for discovery verification (DISCOVERY_PROTOCOL section 3).

A `WorldSet` is a list of (unpadded params, initial state) pairs of one configuration with evaluator-only aliases and
a provenance record. Nothing in a WorldSet is ever a learner input: the rollout engine hands a policy only
``env.observe`` of the state (public params), exactly as VecEnv does.

* `dev_seeds(label, n)`: DEVELOPMENT world seeds from a PUBLIC salt label (top bit set; never sealed). A registered
  confirmatory verification uses a sealed set minted by an evaluator script the lead names (protocol section 3.3);
  this module never opens /root/.crucible6_sealed.
* `fresh_level_set(level, n, label)`: worlds of curriculum ladder `level` (crucible6.env.ladder; normal generator and
  admission) from `dev_seeds`, refused if any seed overlaps the given exclusion sets (training pools).
* Variants (protocol section 3.2), each a new WorldSet whose provenance names the parent set and the transform:
  * `species_relabel`: a consistent permutation of species labels over every species-indexed param and state field
    (the same world up to naming: an irrelevant variable for any learner that does not memorise channel identities);
  * `agent_redraw`: agents moved to other distinct passable, non-solid cells with new headings (initial conditions);
  * `mu_twin`: OBSERVATION-EQUIVALENT TWIN: species chemical potentials permuted and every rx_delta_e recomputed
    (mu . reactants - mu . products); terrain, matter, agents, sun, sources and reaction topology unchanged, so an
    agent's observation is identical to the original's until a reaction fires in its view or it REACTs (energy
    differs). Used only by the leak test (verifier.observation_equivalence_test).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from .. import schema
from ..config import WorldConfig

DEV_SALT_NAMESPACE = "crucible6/discovery/dev"


@dataclasses.dataclass
class WorldSet:
    cfg: WorldConfig
    params: list                     # unpadded numpy params per world
    states: list                     # initial state per world
    aliases: list                    # evaluator-only names
    seeds: list | None = None        # requested world seeds (None for transformed sets)
    provenance: dict = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.params)

    def padded(self) -> tuple[dict, dict]:
        """(params, states) padded to the jaxb layout and stacked on a leading world axis (numpy)."""
        from ..jaxb.layout import pad_params
        pp = [pad_params(self.cfg, p) for p in self.params]
        pad = {k: np.stack([p[k] for p in pp]) for k in pp[0]}
        st = {name: np.stack([np.asarray(s[name]) for s in self.states]) for name, _, _ in schema.state_fields(self.cfg)}
        return pad, st

    def content_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.cfg.to_json().encode())
        for p, s in zip(self.params, self.states):
            for d in (p, s):
                for k in sorted(d):
                    a = np.ascontiguousarray(np.asarray(d[k]))
                    h.update(k.encode())
                    h.update(str(a.dtype).encode())
                    h.update(str(a.shape).encode())
                    h.update(a.tobytes())
        return h.hexdigest()

    def subset(self, idx) -> "WorldSet":
        idx = [int(i) for i in idx]
        out = WorldSet(self.cfg, [self.params[i] for i in idx], [self.states[i] for i in idx],
                       [self.aliases[i] for i in idx], None if self.seeds is None else [self.seeds[i] for i in idx],
                       dict(self.provenance, subset_of=self.provenance.get("set_id"), subset=idx))
        out.provenance["set_id"] = out.content_sha256()[:16]
        return out

    def tile(self, n: int) -> "WorldSet":
        """n copies of the set in one batch (copy-major: world b of copy e is index e * len + b), for n independent
        episodes per world in one rollout."""
        n = int(n)
        out = WorldSet(self.cfg, self.params * n, self.states * n,
                       [f"{a}#e{e}" for e in range(n) for a in self.aliases],
                       None if self.seeds is None else self.seeds * n,
                       dict(self.provenance, tiled_from=self.provenance.get("set_id"), tiles=n))
        out.provenance["set_id"] = f"{self.provenance.get('set_id') or self.content_sha256()[:16]}x{n}"
        return out

    def describe(self) -> dict:
        return {"n_worlds": len(self), "aliases": list(self.aliases), "provenance": self.provenance,
                "content_sha256": self.content_sha256()}


def dev_seeds(label: str, n: int, start: int = 0) -> list[int]:
    """Public DEVELOPMENT seeds: sha256(namespace/label/i)[:4] little-endian | 2**31 (distinct, in order)."""
    out, i = [], int(start)
    while len(out) < n:
        h = hashlib.sha256(f"{DEV_SALT_NAMESPACE}/{label}/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in out:
            out.append(s)
        i += 1
    return out


def fresh_level_set(level: int, n: int, label: str, workers: int = 4, cache_dir=None, exclude=(), log=None,
                    candidates_factor: int = 6) -> WorldSet:
    """n admitted worlds of ladder `level` from dev_seeds(label); `exclude`: seed collections (e.g. training pools)
    that must be disjoint from every requested and used seed."""
    from ..env import ladder
    from ..env.pool import WorldPool, assert_disjoint, generator_source_hash
    cfg = ladder.level_cfg(level)
    cands = dev_seeds(label, n * int(candidates_factor))
    pool = WorldPool.build_selected(cfg, cands, n, level, workers=workers, cache_dir=cache_dir, log=log)
    for ex in exclude:
        assert_disjoint(pool, list(ex))
    prov = {"kind": "fresh-development", "salt": "PUBLIC development label (never sealed)",
            "label": label, "namespace": DEV_SALT_NAMESPACE, "level": int(level),
            "generator_source_hash": generator_source_hash(), "selection": pool.summaries[0].get("selection"),
            "excluded_sets": len(exclude)}
    ws = WorldSet(cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                  [f"{label}/{i}" for i in range(n)], [int(s) for s in pool.seeds], prov)
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def from_worlds(cfg, params, states, label: str, provenance: dict | None = None) -> WorldSet:
    ws = WorldSet(cfg, [dict(p) for p in params], [dict(s) for s in states], [f"{label}/{i}" for i in range(len(params))],
                  None, dict(provenance or {}, kind=(provenance or {}).get("kind", "given"), label=label))
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


# ------------------------------------------------------------------------------------------------ transforms
def _copy(d: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in d.items()}


def relabel_species(cfg: WorldConfig, p: dict, s: dict, perm) -> tuple[dict, dict]:
    """Species k of the original becomes species perm[k] of the result (params and state)."""
    perm = np.asarray(perm, np.int64)
    K = cfg.chemistry.n_species
    if sorted(perm.tolist()) != list(range(K)):
        raise ValueError("perm must be a permutation of the species")
    inv = np.argsort(perm)                           # new index j holds old species inv[j]
    p2, s2 = _copy(p), _copy(s)
    for name in ("species_comp", "species_mu", "species_mass", "species_cond", "species_mobility"):
        p2[name] = np.asarray(p[name])[inv]
    for name in ("rx_reactants", "rx_products"):
        p2[name] = np.asarray(p[name])[:, inv]
    cat = np.asarray(p["rx_catalyst"]).astype(np.int64)
    p2["rx_catalyst"] = np.where(cat >= 0, perm[np.clip(cat, 0, K - 1)], -1).astype(np.asarray(p["rx_catalyst"]).dtype)
    p2["src_species"] = perm[np.asarray(p["src_species"]).astype(np.int64)].astype(np.asarray(p["src_species"]).dtype)
    s2["cell_matter"] = np.asarray(s["cell_matter"])[..., inv]
    s2["agent_carry"] = np.asarray(s["agent_carry"])[..., inv]
    return p2, s2


def redraw_agents(cfg: WorldConfig, p: dict, s: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """Move every agent to a distinct passable, non-solid cell not holding another agent; new headings."""
    from ..env.public import cell_solid
    s2 = _copy(s)
    solid = np.asarray(cell_solid(np, cfg, p, s))
    free = np.argwhere((np.asarray(s["cell_terrain"]) != schema.TERRAIN_ROCK) & ~solid)
    pick = rng.choice(len(free), size=cfg.n_agents, replace=False)
    s2["agent_pos"] = free[pick].astype(np.asarray(s["agent_pos"]).dtype)
    s2["agent_dir"] = rng.integers(0, 4, cfg.n_agents).astype(np.asarray(s["agent_dir"]).dtype)
    return p, s2


def mu_twin(cfg: WorldConfig, p: dict, s: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """Observation-equivalent twin: species_mu permuted (a non-identity permutation when the mu values differ),
    rx_delta_e recomputed; everything observable at t = 0 unchanged."""
    mu = np.asarray(p["species_mu"]).astype(np.int64)
    K = mu.shape[0]
    for _ in range(64):
        perm = rng.permutation(K)
        if not np.array_equal(mu[perm], mu):
            break
    p2 = _copy(p)
    mu2 = mu[perm]
    p2["species_mu"] = mu2.astype(np.asarray(p["species_mu"]).dtype)
    de = (np.asarray(p["rx_reactants"]).astype(np.int64) @ mu2 - np.asarray(p["rx_products"]).astype(np.int64) @ mu2)
    p2["rx_delta_e"] = de.astype(np.asarray(p["rx_delta_e"]).dtype)
    return p2, _copy(s)


VARIANTS = ("species_relabel", "agent_redraw", "mu_twin")


def _variant_seed(set_id: str, kind: str, rep: int) -> int:
    return int.from_bytes(hashlib.sha256(f"crucible6/discovery/variant/{set_id}/{kind}/{rep}".encode()).digest()[:8],
                          "little")


def variant_set(ws: WorldSet, kind: str, rep: int = 0) -> WorldSet:
    """A transformed copy of `ws` (see the module docstring); deterministic in (set content, kind, rep)."""
    if kind not in VARIANTS:
        raise ValueError(f"unknown variant {kind!r}; declared: {VARIANTS}")
    sid = ws.provenance.get("set_id") or ws.content_sha256()[:16]
    rng = np.random.default_rng(_variant_seed(sid, kind, rep))
    P, S = [], []
    K = ws.cfg.chemistry.n_species
    for p, s in zip(ws.params, ws.states):
        if kind == "species_relabel":
            perm = rng.permutation(K)
            while K > 1 and np.array_equal(perm, np.arange(K)):
                perm = rng.permutation(K)
            p2, s2 = relabel_species(ws.cfg, p, s, perm)
        elif kind == "agent_redraw":
            p2, s2 = redraw_agents(ws.cfg, p, s, rng)
        else:
            p2, s2 = mu_twin(ws.cfg, p, s, rng)
        P.append(p2)
        S.append(s2)
    out = WorldSet(ws.cfg, P, S, [f"{a}~{kind}{rep}" for a in ws.aliases], None,
                   {"kind": f"variant/{kind}", "parent_set_id": sid, "rep": int(rep),
                    "parent_provenance": {k: v for k, v in ws.provenance.items() if k != "parent_provenance"}})
    out.provenance["set_id"] = out.content_sha256()[:16]
    return out


def seeds_of_pool_record(path) -> set:
    """Requested and used seeds of a pool JSON record (e.g. a training run's pools/train_pool.json)."""
    d = json.loads(open(path).read())
    return {int(x) for x in d.get("seeds_requested", [])} | {int(x) for x in d.get("seeds_used", [])}
