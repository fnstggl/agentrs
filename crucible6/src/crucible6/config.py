"""World configuration (schema v1). Every field is part of the world's identity: the canonical JSON of a WorldConfig
(sorted keys) is hashed into the world's spec hash, so two worlds with equal configs and seeds are the same world.

All quantities are integers so that both backends compute bit-identical transitions and conservation is exact.
See crucible6/docs/INTERFACE_CONTRACTS.md section 3 for the transition semantics these constants parameterise.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ChemistryBudget:
    """Bounds of the generated artificial chemistry. Larger budgets give structurally richer chemistries
    (more atom types, longer species, more reactions, catalysis); generation outside the training range is how
    out-of-distribution law structures are produced (acceptance E6)."""
    n_atoms: int = 3                 # atom types (conserved exactly; never observable directly)
    n_species: int = 6               # species K (observable material kinds; their properties are hidden)
    max_atoms_per_species: int = 3   # composition size bound
    n_reactions: int = 8             # reactions R drawn from the atom-conserving candidate set
    max_coeff: int = 2               # stoichiometric coefficient bound
    p_catalysed: float = 0.25        # fraction of reactions that need a catalyst species present (not consumed)
    activation_max: int = 64         # activation thresholds drawn in [0, activation_max] (heat units)
    bond_energy_max: int = 40        # per-species bond energy drawn in [-bond_energy_max, bond_energy_max]
    atom_energy_max: int = 30        # per-atom base energy drawn in [1, atom_energy_max]


@dataclass(frozen=True)
class WorldConfig:
    height: int = 32
    width: int = 32
    chunk: int = 16                  # sparse-chunk edge (cells); M1 keeps every chunk active
    n_agents: int = 4
    view: int = 7                    # egocentric observation window (odd)
    n_symbols: int = 4               # signal alphabet size (symbols carry no supplied meaning)
    chemistry: ChemistryBudget = field(default_factory=ChemistryBudget)
    # terrain and resources
    rock_fraction: float = 0.12
    deposit_fraction: float = 0.10   # cells seeded with nonrenewable matter
    deposit_max: int = 12            # units per species in a deposit cell
    n_sources: int = 6               # renewable matter sources (explicit world processes)
    source_period_range: tuple = (4, 24)
    sun_max: int = 3                 # external heat input per cell per tick (explicit source)
    sun_fraction: float = 0.35       # fraction of cells receiving sunlight
    # physics constants
    solid_mass: int = 400            # a cell whose matter mass reaches this is solid (blocks movement)
    rad_shift: int = 6               # radiative loss heat >> rad_shift per tick (explicit sink)
    cond_shift: int = 7              # edge flow = sign(d) * ((|d| * g) >> cond_shift), g in [0, 16]
    mobility_shift: int = 5          # mobile-species flow shift
    # agent constants
    agent_energy_init: int = 300
    agent_energy_cap: int = 2000
    basal_cost: int = 1
    carry_cap: int = 24              # total carried units
    grasp_units: int = 1
    heat_units: int = 8              # energy moved by APPLY_HEAT
    move_cost: int = 2
    turn_cost: int = 1
    grasp_cost: int = 1
    release_cost: int = 1
    react_cost: int = 1
    emit_cost: int = 1
    heat_cost: int = 1
    horizon: int = 512               # default episode horizon for micro-world training (worlds may run longer)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "WorldConfig":
        """Inverse of to_json (contract v1.1, B5): unknown keys are an error; tuples are restored."""
        d = json.loads(text)
        chem = ChemistryBudget(**d.pop("chemistry"))
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown WorldConfig fields: {sorted(unknown)}")
        for f in dataclasses.fields(cls):
            if f.name in d and isinstance(d[f.name], list):
                d[f.name] = tuple(d[f.name])
        return cls(chemistry=chem, **d)

    def spec_hash(self, seed: int) -> str:
        h = hashlib.sha256()
        h.update(f"crucible6/world/v{SCHEMA_VERSION}/".encode())
        h.update(self.to_json().encode())
        h.update(f"/seed={int(seed) & 0xFFFFFFFF}".encode())
        return h.hexdigest()

    @property
    def n_actions(self) -> int:
        from .schema import n_actions
        return n_actions(self)
