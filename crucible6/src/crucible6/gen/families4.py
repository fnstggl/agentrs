"""M4 mechanism families (INTERFACE_CONTRACTS_v4 4.2, 4.3) as GENERATOR CONFIGURATIONS on the v2.1 law language:
each family is a v4 WorldConfig (chemistry budget, LawBudget, M2/M3 toggles, layout knobs) whose worlds are drawn
per seed by ``gen.generate_admitted`` with the N13 identifiability gate on (k = 4). Registered structural splits are
applied with ``gen.mechsplit.split_pair(family_config(name), split_type, salt_ids)``. No family contains a task, a
script or a hypothesis list: what differs between families is which local quantities the hidden conditions read.

    cfg = family_config("M4-regulatory")
    params, state0, report, seed_used = gen.generate_admitted(cfg, seed)
"""
from __future__ import annotations

from ..config import ChemistryBudget, M2Config, M3Config
from ..law import LawBudget
from .schema4 import M4Config, WorldConfigV4

FAMILIES4 = ("M4-thermal", "M4-regulatory", "M4-mixed")
_WEIGHTS = {"M4-thermal": (1, 0, 0, 0),         # conditions read heat (own cell and neighbour sums)
            "M4-regulatory": (1, 0, 0, 3),      # mostly matter reads: regulator species the reaction does not consume
            "M4-mixed": (1, 1, 1, 1)}           # heat, excitation, bonds and matter (the v2.1 default)


def family_config(name: str, ident_k: int = 4, **overrides) -> WorldConfigV4:
    """The world configuration of an M4 mechanism family; ``overrides`` replace WorldConfig fields."""
    if name not in _WEIGHTS:
        raise ValueError(f"unknown family {name!r}; known: {FAMILIES4}")
    # the thermal and regulatory families keep only the layers their mechanisms use (bonds, push, marks for records);
    # the mixed family has every v2 layer (its conditions also read excitation and bonds)
    layers = {} if name == "M4-mixed" else dict(excitation=False, ex_chem=False)
    m2 = M2Config(law=LawBudget(family_weights=_WEIGHTS[name]), **layers)
    base = dict(height=12, width=12, n_agents=2, n_sources=2, chemistry=ChemistryBudget(n_reactions=4),
                m2=m2, m3=M3Config(push_pool=False), m4=M4Config(ident_k=ident_k))
    base.update(overrides)
    return WorldConfigV4(**base)


def dev_seeds(name: str, n: int, tag: str = "gate-dev/v2") -> list[int]:
    """Development seeds of a family (gate / admission measurements; never sealed): sha256('crucible6/m4/<tag>/<family>
    /<i>')[:4] LE with the top bit clear."""
    import hashlib
    out, seen, i = [], set(), 0
    while len(out) < n:
        s = int.from_bytes(hashlib.sha256(f"crucible6/m4/{tag}/{name}/{i}".encode()).digest()[:4], "little") & 0x7FFFFFFF
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out
