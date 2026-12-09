"""Stream specifications (docs/CONTINUAL_PROTOCOL.md sections 1-2). EVALUATOR SIDE: capability ids, family names and
world blocks never reach a learner (the harness gives it only an environment over a world pool).

    caps = [capability("A-intake"), capability("A-ignition"), capability("A-mixing")]
    orders = williams_orders([c.id for c in caps])          # counterbalanced phase orders
    specs = make_streams("c6-cl-demo-1", ["A-intake", "A-ignition", "A-mixing"], n_replicates=2, budget=100_000)
    s = specs[0]; s.order, s.stream_id, s.targets(), s.seeds("A-intake", "acq")
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

from ..benchmarks.step_accounting import LOG_BUDGETS, budget_schedule

TAG = "cl/v1"                                  # this workstream's gen.disc development-seed tag (others use dev/v1)
FAMILY_A = ("A-intake", "A-thermal", "A-ignition", "A-mixing", "A-catalysis")
FAMILY_C = ("C-fuel-front", "C-fuel", "C-heat", "C-mixheat", "C-catmixheat")
ROLES = {"train": "train", "acq": "val", "ret": "test-same", "novel": "test-novel"}   # role -> gen.disc split
SIGNAL_DEFAULT = "intake"

# Evaluator-side annotation (protocol 2.2; WS-EXP PROTOCOL section 3): is the capability's primary manifestation
# rewarded by the declared signal? Never given to a learner.
REWARD_ALIGNED = {
    "intake": {"A-intake": True, "A-thermal": False, "A-ignition": False, "A-mixing": False, "A-catalysis": False,
               **{c: True for c in FAMILY_C}},
}
REWARD_NOTES = {
    "A-ignition": "secondary manifestation (REACT of carried X, credited delta_e >= 4) is rewarded under intake; the "
                  "primary (cell firing) is not",
    "A-thermal": "REACT of carried X is credited delta_e <= 0 under intake (neutral or punished)",
    "A-mixing": "REACT carrying X and Y credits delta_e >= 0 (rewarded only when > 0); the primary is not rewarded",
    "A-catalysis": "REACT carrying X and C credits delta_e >= 0; the primary is not rewarded",
}


@dataclasses.dataclass(frozen=True)
class Capability:
    """One capability = competence at one mechanism type of one gen.disc family on fresh worlds (protocol 1)."""
    id: str                       # == the gen.disc family name, e.g. "A-intake", "C-heat"
    letter: str                   # family letter
    mtype: str                    # mechanism type / rung
    metric: str                   # "caused" (Family A, attributed_detector) | "chain_success" (Family C)
    d3_applicable: bool           # WS-DX D3 exists for it (Family A)

    def reward_aligned(self, signal: str) -> bool | None:
        return REWARD_ALIGNED.get(signal, {}).get(self.id)

    def describe(self, signal: str = SIGNAL_DEFAULT) -> dict:
        return dict(dataclasses.asdict(self), reward_aligned=self.reward_aligned(signal),
                    reward_note=REWARD_NOTES.get(self.id), difficulty=difficulty(self.id))


def capability(cid: str) -> Capability:
    if cid in FAMILY_A:
        return Capability(cid, "A", cid.split("-", 1)[1], "caused", True)
    if cid in FAMILY_C:
        return Capability(cid, "C", cid.split("-", 1)[1], "chain_success", False)
    raise ValueError(f"unknown or unsupported capability {cid!r}; built: {FAMILY_A + FAMILY_C} (D-F: WS-FAM pending)")


def difficulty(cid: str) -> dict | None:
    """WS-FAM's measured random-play rates (LEARNABILITY 6.1 / 6.3) as an evaluator-side covariate; None if absent."""
    import json as _json
    from pathlib import Path
    f = Path(__file__).resolve().parents[3] / "experiments" / "discovery" / "families" / "results" / f"{cid}.json"
    if not f.exists():
        return None
    try:
        d = _json.loads(f.read_text())
        out = {"source": f"experiments/discovery/families/results/{cid}.json", "policy": "uniform",
               "meaning": "random-play null reference (LEARNABILITY 6.1 / 6.3), not a learner result"}
        if "discoverability" in d:                       # Family A: the primary manifestation (trigger)
            s = d["discoverability"]["uniform"]["summary"]
            out["q_per_world_episode"] = s.get("q_trigger")
            out["expected_transitions_to_first_event"] = s.get("expected_transitions_to_first_trigger")
        elif "direct" in d:                              # Family C: positive credited intake through the chain
            u = d["direct"]["uniform"]
            q = u["credit"]["q"]
            out["q_per_world_episode"] = q
            out["expected_transitions_to_first_event"] = (u["mean_transitions_per_episode"] / q) if q else None
        return out
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


# ------------------------------------------------------------------------------------------------ counterbalancing
def williams_orders(items) -> list[list]:
    """Williams design: every item once per position per square; every ordered pair of distinct items adjacent
    equally often (n even: one n x n square, each ordered pair once; n odd: the square and its mirror, 2n orders,
    each ordered pair twice). Row 0 of the base square is 0, 1, n-1, 2, n-2, ...; row i adds i mod n."""
    items = list(items)
    n = len(items)
    if n == 0:
        return []
    if len(set(items)) != n:
        raise ValueError("items must be distinct")
    base, lo, hi, take_lo = [0], 1, n - 1, True
    while len(base) < n:
        if take_lo:
            base.append(lo)
            lo += 1
        else:
            base.append(hi)
            hi -= 1
        take_lo = not take_lo
    rows = [[(b + i) % n for b in base] for i in range(n)]
    if n % 2 == 1:
        rows += [list(reversed(r)) for r in rows]
    return [[items[j] for j in r] for r in rows]


# ------------------------------------------------------------------------------------------------ streams
@dataclasses.dataclass(frozen=True)
class StreamSpec:
    """One stream instance (replicate). Conditions of the same replicate share every world block, key and budget."""
    experiment_id: str
    replicate: int
    order: tuple                         # capability ids, phase 1 first
    budget: int                          # B: incremental real transitions per phase (every condition)
    n_train_worlds: int = 64
    n_acq_worlds: int = 32
    n_ret_worlds: int = 32
    n_novel_worlds: int = 0
    episodes: int = 4                    # E: independent episodes per evaluation world
    n_world_slots: int = 32              # parallel world slots of the training environment
    signal: str = SIGNAL_DEFAULT
    tag: str = TAG
    within_budgets: tuple = LOG_BUDGETS
    eval_ticks: int | None = None        # None = the configuration horizon
    chunk: int = 1
    design: str = "williams"             # how the order was chosen (recorded)
    development: bool = True
    capabilities: tuple = ()             # every capability evaluated at each checkpoint (default: the order)

    def __post_init__(self):
        if not self.order:
            raise ValueError("a stream needs at least one phase")
        if len(set(self.order)) != len(self.order):
            raise ValueError("a capability appears once per stream")
        for c in self.order + tuple(self.capabilities):
            capability(c)
        if int(self.budget) <= 0:
            raise ValueError("budget must be positive")

    @property
    def stream_id(self) -> str:
        return f"{self.experiment_id}-r{int(self.replicate)}"

    @property
    def evaluated(self) -> tuple:
        return tuple(self.capabilities) or tuple(self.order)

    def targets(self) -> list[int]:
        """Within-phase checkpoint targets (incremental): the log-spaced budgets cut to B (0 and the final state are
        added by the harness)."""
        return budget_schedule(self.budget, self.within_budgets)

    def resolution(self) -> int:
        """r0: the first positive within-phase target (the grid's resolution; FT floor)."""
        t = self.targets()
        return int(t[0]) if t else int(self.budget)

    def seed_tag(self) -> str:
        return f"{self.tag}/{self.experiment_id}/r{int(self.replicate)}"

    def n_worlds(self, role: str) -> int:
        return {"train": self.n_train_worlds, "acq": self.n_acq_worlds, "ret": self.n_ret_worlds,
                "novel": self.n_novel_worlds}[role]

    def seeds(self, cid: str, role: str) -> list[int]:
        """Requested gen.disc seeds of a capability's block for a role (protocol 2.1): dev_seeds of the family and
        the role's split under this stream's own tag."""
        from ..gen.disc.common import dev_seeds
        if role not in ROLES:
            raise ValueError(f"role must be one of {sorted(ROLES)}")
        capability(cid)
        n = self.n_worlds(role)
        return [] if n == 0 else dev_seeds(cid, n, ROLES[role], tag=self.seed_tag())

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["order"] = list(self.order)
        d["within_budgets"] = [int(b) for b in self.within_budgets]
        d["capabilities"] = list(self.capabilities)
        d["stream_id"] = self.stream_id
        d["targets"] = self.targets()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StreamSpec":
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        kw["order"] = tuple(kw["order"])
        kw["within_budgets"] = tuple(kw.get("within_budgets", LOG_BUDGETS))
        kw["capabilities"] = tuple(kw.get("capabilities", ()))
        return cls(**kw)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def make_streams(experiment_id: str, capabilities, n_replicates: int, budget: int, design: str = "williams",
                 **kw) -> list[StreamSpec]:
    """Replicate r uses order r mod len(orders) of the design ("williams"; "fixed" keeps the given order for every
    replicate, e.g. a composition stream ordered by chain length, protocol 2.4)."""
    caps = list(capabilities)
    if design == "williams":
        orders = williams_orders(caps)
    elif design == "fixed":
        orders = [caps]
    elif design == "reversed":
        orders = [list(reversed(caps))]
    else:
        raise ValueError(f"unknown design {design!r}")
    return [StreamSpec(experiment_id=experiment_id, replicate=r, order=tuple(orders[r % len(orders)]), budget=budget,
                       design=design, **kw) for r in range(int(n_replicates))]


def design_balance(orders) -> dict:
    """Counts used to check a design: per item, its count at each position; per ordered pair, adjacency count."""
    pos, adj = {}, {}
    for o in orders:
        for i, it in enumerate(o):
            pos.setdefault(it, [0] * len(o))[i] += 1
        for a, b in zip(o, o[1:]):
            adj[(a, b)] = adj.get((a, b), 0) + 1
    return {"position_counts": pos, "adjacent_pairs": adj}
