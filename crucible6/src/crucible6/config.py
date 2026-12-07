"""World configuration (schema v1, and v2 with ``m2`` set). Every field is part of the world's identity: the canonical
JSON of a WorldConfig (sorted keys) is hashed into the world's spec hash, so two worlds with equal configs and seeds
are the same world.

All quantities are integers so that both backends compute bit-identical transitions and conservation is exact.
See crucible6/docs/INTERFACE_CONTRACTS.md section 3 for the transition semantics these constants parameterise, and
INTERFACE_CONTRACTS_v2.md (rulings L1-L16) for v2 worlds: ``WorldConfig.m2 = None`` is a v1 world (JSON omits the
field, spec hash prefix ``crucible6/world/v1/``, schema / actions / transition exactly v1.1); ``m2 = M2Config(...)``
is a v2 world (SCHEMA_VERSION_V2 in its spec hash and canonical serialisation). INTERFACE_CONTRACTS_v3.md (rulings
M1-M11): ``m3 = M3Config(...)`` is a v3 world over a v1 (m2 None) or v2 base (SCHEMA_VERSION_V3, prefix
``crucible6/world/v3/``); ``m3 = None`` (JSON omits the field) keeps every v1 / v2 world, JSON and hash unchanged.
INTERFACE_CONTRACTS_v4.md (rulings N1-N14): ``m4 = M4Config(...)`` is a v4 world over a v3 world with m2 set
(SCHEMA_VERSION_V4, prefix ``crucible6/world/v4/``); ``m4 = None`` keeps every v1 / v2 / v3 world, JSON and hash
unchanged (the v4 profile flag ``SensorProfile.instruments`` is omitted from the JSON when True).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

from .law.budget import LawBudget        # dependency-free module (contract amendment v2.1 section 5)

SCHEMA_VERSION = 1           # v1 worlds (m2 is None)
SCHEMA_VERSION_V2 = 2        # v2 worlds (contract v2 section 0)
SCHEMA_VERSION_V3 = 3        # v3 worlds (m3 set; contract v3 section 0)
SCHEMA_VERSION_V4 = 4        # v4 worlds (m4 set; contract v4 section 0)
MECH_LEVELS = ("skeleton", "ops", "shape", "exact", "network")   # MechSplit levels (contract v4 4.2)
CLAIM_SCHEMAS = ("none", "c6claim/1")                              # M4Config.claim_schema (contract v4 section 2)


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
class M2Config:
    """Contract v2 section 2 with rulings L1 (contact conduction on by default), L3, L6 (composition-dependent
    thresholds: ex_threshold_base_range, p_excitability, excitability_range), L11, L12. All fields are part of the
    world's identity. Layer toggles are static; a disabled layer keeps its action ids (charged, fails)."""
    # layer toggles
    bonds: bool = True
    push: bool = True
    excitation: bool = True
    ex_chem: bool = True
    marks: bool = True
    contact_conduction: bool = True        # L1: core, on by default
    vm: bool = False                       # L11: optional, reference backend only
    # constants
    bond_max: int = 4
    bond_energy: int = 4
    push_max_cells: int = 8                # L3
    push_force: int = 800
    push_mass_shift: int = 5
    n_marks: int = 4                       # VM worlds need >= 16
    spark_energy: int = 4
    act_stim: int = 8
    attach_cost: int = 1
    detach_cost: int = 1
    push_cost: int = 1
    activate_cost: int = 1
    mark_cost: int = 1
    exec_cost: int = 1
    # generator (section 4; L6/L16)
    bond_aff_max: int = 3
    p_bondable: float = 0.5
    p_excitable: float = 0.5
    p_inhibitor: float = 0.34
    p_econd: float = 0.25
    p_ex_sensitive: float = 0.5
    p_excitability: float = 0.5
    excitability_range: tuple = (-1, 1)
    bond_threshold_range: tuple = (2, 6)
    bond_melt_range: tuple = (192, 384)
    ex_min_range: tuple = (2, 6)
    ih_min_range: tuple = (2, 6)
    econd_min_range: tuple = (2, 6)
    ex_threshold_base_range: tuple = (2, 3)
    ex_refractory_range: tuple = (1, 3)
    ex_energy_range: tuple = (1, 4)
    ex_fire_heat_range: tuple = (128, 320)
    # VM (section 7)
    vm_max_len: int = 32
    vm_stack: int = 8
    vm_max_steps: int = 64
    vm_instr_cost: int = 1
    vm_call_depth: int = 2
    vm_bootstrap: str = "genesis"          # or "material"
    # generated reaction conditions (ruling L15, contract amendment v2.1 sections 1.1 and 5)
    law_conditions: bool = True            # False: every condition is the empty program (always true)
    law: LawBudget = field(default_factory=LawBudget)

    @staticmethod
    def all_off(**kw) -> "M2Config":
        """Every layer toggle off, including law_conditions (the section 0 / v2.1 1.1 reduction configuration)."""
        base = dict(bonds=False, push=False, excitation=False, ex_chem=False, marks=False, contact_conduction=False,
                    vm=False, law_conditions=False)
        base.update(kw)
        return M2Config(**base)

    @classmethod
    def from_dict(cls, d: dict) -> "M2Config":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown M2Config fields: {sorted(unknown)}")
        d = dict(d)
        if isinstance(d.get("law"), dict):
            d["law"] = LawBudget(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["law"].items()})
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


@dataclass(frozen=True)
class SensorProfile:
    """What a body senses (contract v3 4.1). radius <= view // 2 (None = view // 2); species_visible None (all), a
    tuple of species indices, or "draw" (the generator draws round(M3Config.profile_species_frac * K) species per
    world into the hidden param profile_species_mask)."""
    radius: int | None = None
    species_visible: object = None
    heat: bool = True
    excitation: bool = True
    bonds: bool = True
    marks: bool = True
    agents: bool = True
    messages: bool = True
    compass: bool = False
    assay: bool = False                # M5: an optional, declared body capability
    instruments: bool = True           # v4 section 2: MEASURE needs it (omitted from the JSON when True)


@dataclass(frozen=True)
class M3Config:
    """Contract v3 section 2 with rulings M1-M11 (communication, asymmetry, transfer, joint action, populations)."""
    channel: str = "parallel"          # M1: "parallel" (default) or "emit" (control; reproduces the base world)
    bandwidth: int = 2                 # B symbols per tick per agent (parallel; 1..4)
    comm_range: int = 3                # Chebyshev radius; -1 = unlimited
    utter_cost: int = 1                # energy per non-silent symbol (heat at the speaker's cell)
    line_of_sight: bool = True         # M2: rock on the Bresenham line between sender and receiver blocks
    voice_id: bool = False             # M3: no fixed voice id by default (observation side; declared experiments)
    hear_far: str = "auto"
    profiles: tuple = (SensorProfile(),)
    agent_profile: tuple | None = None  # profile index per slot (None = all 0)
    obs_profile_id: bool = True
    transfer: bool = True
    transfer_energy: int = 16
    transfer_cost: int = 1
    push_pool: bool = True             # M6: pooled PUSH (worlds with m2.push only)
    teams: tuple | None = None         # team id per slot (signal / evaluation only; never observed)
    respawn: bool = False              # [OPT] population turnover (3.9)
    respawn_delay: int = 32
    respawn_energy: int | None = None  # None = agent_energy_init; M7: booked in ledger_energy_in
    placement: str = "random"          # "random" or "split" (profiles start in disjoint vertical bands)
    boulder_fraction: float = 0.0      # [OPT] generator: loose heavy matter needing pooled force
    boulder_mass_range: tuple = (900, 1500)
    profile_species_frac: float = 1.0
    shared_alphabet: bool = True       # M8: marks and speech share one alphabet

    @staticmethod
    def emit_control(**kw) -> "M3Config":
        """The section 0 reduction configuration: emit channel, B = 1, no pooled push, no respawn."""
        base = dict(channel="emit", bandwidth=1, push_pool=False, respawn=False)
        base.update(kw)
        return M3Config(**base)

    @classmethod
    def from_dict(cls, d: dict) -> "M3Config":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown M3Config fields: {sorted(unknown)}")
        d = dict(d)
        if "profiles" in d:
            d["profiles"] = tuple(SensorProfile(**{k: tuple(v) if isinstance(v, list) else v for k, v in q.items()})
                                  for q in d["profiles"])
        return cls(**{k: tuple(v) if isinstance(v, list) and k != "profiles" else v for k, v in d.items()})


@dataclass(frozen=True)
class MechSplit:
    """Contract v4 4.2: a condition is in part "A" or "B" by ``sha256(salt || canonical_form_level(condition))[0] &
    1`` (level "network": the world's law.network_fingerprint). ``salt_id`` names a salt held by the evaluator (ids
    starting with "public:" have a published derived salt); the salt itself never enters a config or params."""
    salt_id: str
    part: str = "A"
    level: str = "skeleton"

    def __post_init__(self):
        if self.part not in ("A", "B"):
            raise ValueError("MechSplit.part must be 'A' or 'B'")
        if self.level not in MECH_LEVELS:
            raise ValueError(f"MechSplit.level must be one of {MECH_LEVELS}")


@dataclass(frozen=True)
class M4Config:
    """Contract v4 section 2 with rulings N1-N3 and N10, plus the generator knobs of sections 4.2 / 4.3."""
    instruments: bool = True          # MEASURE(q) available (bodies also need SensorProfile.instruments)
    records: bool = True              # INSCRIBE / READ, record storage and the speech FIFO
    record_len: int = 16              # L_rec (N3: int32 [H, W, L_rec])
    measure_cost: int = 1
    inscribe_cost: int = 1            # base cost; INSCRIBE also pays inscribe_cost per non-blank symbol written
    read_cost: int = 1
    formal_bridge: bool = False       # [OPT] VERIFY (5.8); dropped from M4 by N10 (VERIFY is charged and fails)
    verify_step_cost: int = 1         # [OPT] energy per kernel step; also VERIFY's action cost
    verify_budget: int = 4096
    thm_max: int = 256
    claim_schema: str = "none"        # "none" (strict Track A) or "c6claim/1" (Track B, declared)
    measure_noise: int = 0            # N1 [OPT]: MEASURE adds a uniform integer in [-n, n]; 0 = exact (default).
    #                                   n > 0: keyed by the run's noise key (step noise_key=...), never the world
    #                                   seed; the key is a run secret, not world identity (C6-ISO-15)
    mech_split: tuple = ()            # 4.2: MechSplit constraints every generated condition (or network) must meet
    ident_k: int = 0                  # 4.3 / N13 identifiability gate: alternatives per target (0 = gate off)
    ident_ticks: int = 192            # T_id: total experiment ticks per target
    ident_energy: int = 1200          # E_id: total energy the experimenter may spend per target
    ident_targets: int = 1            # targets per world (hash-ordered reactions with a condition); 0 = all

    def __post_init__(self):
        if self.claim_schema not in CLAIM_SCHEMAS:
            raise ValueError(f"claim_schema must be one of {CLAIM_SCHEMAS}")
        if not 1 <= int(self.record_len) <= 64:
            raise ValueError("record_len must be in [1, 64]")
        if int(self.measure_noise) < 0:
            raise ValueError("measure_noise must be >= 0")
        object.__setattr__(self, "mech_split", tuple(
            s if isinstance(s, MechSplit) else MechSplit(**s) for s in self.mech_split))

    @staticmethod
    def all_off(**kw) -> "M4Config":
        """The section 0 reduction configuration: instruments = records = formal_bridge = False."""
        base = dict(instruments=False, records=False, formal_bridge=False)
        base.update(kw)
        return M4Config(**base)

    @classmethod
    def from_dict(cls, d: dict) -> "M4Config":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown M4Config fields: {sorted(unknown)}")
        d = dict(d)
        d["mech_split"] = tuple(MechSplit(**s) for s in d.get("mech_split", ()))
        return cls(**d)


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
    m2: M2Config | None = None       # None = v1 world; set = v2 world (contract v2)
    m3: M3Config | None = None       # None = v1 / v2 world; set = v3 world over that base (contract v3)
    m4: M4Config | None = None       # None = v1 / v2 / v3 world; set = v4 world (contract v4; needs m2 and m3)

    @property
    def schema_version(self) -> int:
        if self.m4 is not None:
            return SCHEMA_VERSION_V4
        if self.m3 is not None:
            return SCHEMA_VERSION_V3
        return SCHEMA_VERSION if self.m2 is None else SCHEMA_VERSION_V2

    def to_json(self) -> str:
        """Canonical JSON (sorted keys); ``m2`` / ``m3`` / ``m4`` are omitted when None and a profile's
        ``instruments`` when True, so v1 / v2 / v3 worlds keep their JSON and hashes."""
        d = dataclasses.asdict(self)
        for k in ("m2", "m3", "m4"):
            if d.get(k) is None:
                d.pop(k, None)
        for p in (d.get("m3") or {}).get("profiles", ()):
            if p.get("instruments", True) is True:
                p.pop("instruments", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "WorldConfig":
        """Inverse of to_json (contract v1.1, B5): unknown keys are an error; tuples are restored; ``m2`` (if present)
        is rebuilt as an M2Config, ``m3`` (if present) as an M3Config, ``m4`` (if present) as an M4Config."""
        d = json.loads(text)
        m2 = d.pop("m2", None)
        if m2 is not None:
            d["m2"] = M2Config.from_dict(m2)
        m3 = d.pop("m3", None)
        if m3 is not None:
            d["m3"] = M3Config.from_dict(m3)
        m4 = d.pop("m4", None)
        if m4 is not None:
            d["m4"] = M4Config.from_dict(m4)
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
        h.update(f"crucible6/world/v{self.schema_version}/".encode())
        h.update(self.to_json().encode())
        h.update(f"/seed={int(seed) & 0xFFFFFFFF}".encode())
        return h.hexdigest()

    @property
    def n_actions(self) -> int:
        from .schema import n_actions
        return n_actions(self)


def schema_version(cfg: WorldConfig) -> int:
    """1 / 2 / 3 / 4 for v1 / v2 / v3 / v4 worlds (spec hash prefix and canonical serialisation header)."""
    if getattr(cfg, "m4", None) is not None:
        return SCHEMA_VERSION_V4
    if getattr(cfg, "m3", None) is not None:
        return SCHEMA_VERSION_V3
    return SCHEMA_VERSION if getattr(cfg, "m2", None) is None else SCHEMA_VERSION_V2
