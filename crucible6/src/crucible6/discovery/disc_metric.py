"""Discovery families (WS-FAM gen.disc, records crucible6/disc-mechanism/v1) in the discovery engine. EVALUATOR-SIDE.

* `attributed_detector(cfg)`: a jax detector det(p, s0, s1, ev, aux) -> (agents bool [B, A], trigger [B],
  observed [B]) for a batch of single-law worlds (Family A). It uses gen.disc.detect's rule, extended to agents:
  * agent_react worlds: the agents whose successful REACT applied the law's reaction (with credit > 0 where the
    record asks for it, the intake type);
  * cell_firing worlds: the agents alive at the start of the tick whose own cell or front cell is a fired cell or a
    4-neighbour of one (fired cells located from the matter change net of the agents' own GRASP / RELEASE / death
    drops, exactly as gen.disc.detect).
  A firing with no agent that close (a spreading burn) is attributed to no agent: conservative for reproduction.
  ``aux`` carries the per-world record flags (`record_aux`). Tested equal to gen.disc.detect on rollouts.
* `fingerprint(record)`: the mechanism fingerprint of a record. The law is the mechanism TYPE's causal structure
  (rule, cause, effect); the instance is the record's structural signature (compositions, never indices).
* `role_twin(cfg, params, state0, record)`: the OBSERVATION-EQUIVALENT ROLE TWIN for the leak test. The law's cause
  species (X; C for catalysis) is exchanged with a distractor species in the hidden reaction row and in the record's
  roles and plan; deposits, terrain and agents are unchanged, so every observation is identical until the law
  manifests. (The twin is not atom-conserving; the simulator does not require it, and it is never scored.)
* `ControllerArm`: WS-FAM's reference controllers (privileged plan executor, observation-only experimenter) run per
  (world, slot) on the reference simulator, with each tick's action, observation projection and gen.disc.detect
  attribution logged. Calibration only; never a discovery.
* `lab_interventions(ws, records)`: the record's mechanism manipulated by the evaluator. do(cause) is the
  privileged plan from state0; do(null) is the same plan with the causal step replaced by WAIT (WS-FAM's control);
  do(cause removed) removes the cause species from the world and runs the plan on a distractor species instead.
* `null_rate(mtype)`: WS-FAM's measured per-world-episode trigger rate q of random play (reported next to the
  verifier's own random arm, which is the gating control on the same worlds).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import schema
from . import mechanism_fingerprint as MF

C6 = Path(__file__).resolve().parents[3]
RESULTS = C6 / "experiments" / "discovery" / "families" / "results"
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")

# law-level causal structure per Family A mechanism type (cause, effect); the instance adds the record's signature
TYPE_LAWS = {
    "intake": ("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"]),
    "thermal": ("transformation", "cell_reaction", ["APPLY_HEAT", "cell_heat>=activation", "cell_holds_reactant"],
                ["cell_matter:rewrite"]),
    "ignition": ("transformation", "cell_reaction", ["APPLY_HEAT", "cell_heat>=activation", "cell_holds_reactant"],
                 ["cell_matter:rewrite", "cell_heat:+"]),
    "mixing": ("transformation", "cell_reaction", ["RELEASE", "reactants_co-located"], ["cell_matter:rewrite"]),
    "catalysis": ("transformation", "cell_reaction", ["RELEASE", "catalyst_co-located"], ["cell_matter:rewrite"]),
}
# the species whose presence is the claimed cause (cause-removed intervention, role twin)
CAUSE_ROLE = {"intake": "X", "thermal": "X", "ignition": "X", "mixing": "X", "catalysis": "C"}


def fingerprint(record: dict) -> dict:
    kind, rule, cause, effect = TYPE_LAWS[record["mtype"]]
    sig = record["signature"]
    st = {"law_form": json.dumps([sig.get("reactants"), sig.get("products"), sig.get("catalyst")],
                                 separators=(",", ":")),
          "threshold_band": sig.get("threshold_band"), "mtype": record["mtype"]}
    return MF.make(kind, rule, cause, effect, structure=st)


HEAT_TYPES = ("thermal", "ignition")


def record_aux(records: list, heat: bool = False) -> dict:
    """Per-world flags for the jax detector: react (detector kind agent_react), credit_positive, reaction index;
    with ``heat`` also ``heat`` (the world's law is a heat type: thermal or ignition), used by the heat-attribution
    detector (DISC_D3 v2)."""
    for rec in records:
        if rec["detector"]["kind"] not in ("agent_react", "cell_firing") or len(rec["laws"]) != 1:
            raise NotImplementedError("the attributed detector covers single-law worlds (Family A)")
    out = {"react": np.asarray([r["detector"]["kind"] == "agent_react" for r in records], bool),
           "credit_pos": np.asarray([bool(r["detector"].get("credit_positive", False)) for r in records], bool),
           "rx": np.asarray([int(r["detector"]["reaction"]) for r in records], np.int32)}
    if heat:
        out["heat"] = np.asarray([r["mtype"] in HEAT_TYPES for r in records], bool)
    return out


def attributed_detector(cfg, heat_window: int | None = None):
    """The jax attributed detector (module docstring). ``heat_window`` k (DISC_D3 v2, E1): a STATEFUL detector in
    which a firing of a heat-type law (aux["heat"]) is attributed to an agent only if that agent applied heat
    (a successful APPLY_HEAT) to THAT fired cell within the last k ticks (the current tick included); heat released
    by its body's action costs never counts. Its memory is [B, A, H, W] ticks left in the window:
    ``det.init_mem(B)`` and ``det(p, s0, s1, ev, aux, mem) -> (agents, trigger, observed, mem')``. Non-heat worlds
    keep the v1 rule."""
    base = _attributed_detector_v1(cfg)
    if heat_window is None:
        return base
    import jax.numpy as jnp
    k = int(heat_window)
    A, H, W = cfg.n_agents, cfg.height, cfg.width
    hc = schema.a_heat(cfg)
    dirs = jnp.asarray(schema.DIRS, jnp.int32)

    def det(p, s0, s1, ev, aux, mem):
        agents_v1, trigger, observed, fired = base(p, s0, s1, ev, aux, return_fired=True)
        B = s0["agent_alive"].shape[0]
        bi = jnp.arange(B)
        alive0 = s0["agent_alive"] > 0
        heated = alive0 & (s1["agent_last_action"] == hc) & (s1["agent_last_ok"] > 0)       # [B, A]
        pos = s0["agent_pos"].astype(jnp.int32)
        fr = pos + dirs[s0["agent_dir"].astype(jnp.int32)]
        yy = jnp.arange(H)[None, None, :, None]
        xx = jnp.arange(W)[None, None, None, :]
        onehot = (yy == fr[..., 0][..., None, None]) & (xx == fr[..., 1][..., None, None]) & heated[..., None, None]
        mem1 = jnp.where(onehot, k, jnp.maximum(mem - 1, 0)).astype(jnp.int32)
        r = aux["rx"].astype(jnp.int32)
        trig_cell = ev["rx_cell_count"][bi, r] > 0
        hit = jnp.any(fired[:, None] & (mem1 > 0), axis=(2, 3)) & alive0 & trig_cell[:, None]
        heat_w = aux["heat"][:, None] & ~aux["react"][:, None]
        agents = jnp.where(heat_w, hit, agents_v1)
        return agents, trigger, observed, mem1

    det.stateful = True
    det.heat_window = k
    det.init_mem = lambda B: jnp.zeros((int(B), A, H, W), jnp.int32)
    return det


def _attributed_detector_v1(cfg):
    import jax.numpy as jnp

    from ..env.signals import intake_energy
    from ..gen.disc.detect import agent_matter_contrib
    A, H, W = cfg.n_agents, cfg.height, cfg.width
    c = cfg.view // 2
    rc = schema.a_react(cfg)
    dirs = jnp.asarray(schema.DIRS, jnp.int32)

    def det(p, s0, s1, ev, aux, return_fired=False):
        B = s0["agent_alive"].shape[0]
        bi = jnp.arange(B)
        r = aux["rx"].astype(jnp.int32)
        reac = p["rx_reactants"][bi, r].astype(jnp.int64)                  # [B, K]
        prod = p["rx_products"][bi, r].astype(jnp.int64)
        alive0 = s0["agent_alive"] > 0
        # agent_react
        dc = s1["agent_carry"].astype(jnp.int64) - s0["agent_carry"].astype(jnp.int64)
        ok = alive0 & (s1["agent_last_action"] == rc) & (s1["agent_last_ok"] > 0)
        applied = jnp.all(dc == (prod - reac)[:, None, :], axis=-1) & ok
        credit = intake_energy(jnp, cfg, s0, s1)
        react_hit = applied & (~aux["credit_pos"][:, None] | (credit > 0))
        # cell firing (single-law worlds: react_delta = products - reactants)
        dm = (s1["cell_matter"].astype(jnp.int64) - s0["cell_matter"].astype(jnp.int64)
              - agent_matter_contrib(jnp, cfg, s0, s1, prod - reac))
        fired = jnp.all(dm == (prod - reac)[:, None, None, :], axis=-1)                    # [B, H, W]
        trig_cell = ev["rx_cell_count"][bi, r] > 0
        pad = jnp.pad(fired, ((0, 0), (2, 2), (2, 2)))
        dil = (pad | jnp.roll(pad, 1, 1) | jnp.roll(pad, -1, 1) | jnp.roll(pad, 1, 2) | jnp.roll(pad, -1, 2))
        pos = s0["agent_pos"].astype(jnp.int32)                                            # [B, A, 2]
        fr = pos + dirs[s0["agent_dir"].astype(jnp.int32)]
        own_n = dil[bi[:, None], pos[..., 0] + 2, pos[..., 1] + 2]
        fr_n = dil[bi[:, None], fr[..., 0] + 2, fr[..., 1] + 2]
        cell_hit = (own_n | fr_n) & alive0 & trig_cell[:, None]
        agents = jnp.where(aux["react"][:, None], react_hit, cell_hit)
        trigger = jnp.where(aux["react"], jnp.any(react_hit, -1), trig_cell)
        yy = jnp.arange(H)[None, None, :, None]
        xx = jnp.arange(W)[None, None, None, :]
        p1 = s1["agent_pos"].astype(jnp.int32)
        win = ((jnp.abs(yy - p1[..., 0][..., None, None]) <= c) & (jnp.abs(xx - p1[..., 1][..., None, None]) <= c)
               & (s1["agent_alive"] > 0)[..., None, None])
        seen = jnp.any(win & fired[:, None], axis=(1, 2, 3))
        observed = jnp.where(aux["react"], trigger, trig_cell & seen)
        if return_fired:
            return agents, trigger, observed, fired
        return agents, trigger, observed

    return det


# ----------------------------------------------------------------------------------------------------- role twins
def _swap_species(x, a: int, b: int):
    x = np.array(x, copy=True)
    x[..., [a, b]] = x[..., [b, a]]
    return x


# positions of species indices in gen.disc.controllers.run_plan stages (everything else: counts or coordinates)
_SPECIES_POS = {"grasp": (1,), "face": (1, 2), "release": (1,), "grasp_front": (1,), "heat_until": (1,)}


def _map_plan(plan: list, a: int, b: int) -> list:
    def m(v):
        if isinstance(v, (list, tuple)):
            return [m(u) for u in v]
        return b if int(v) == a else (a if int(v) == b else int(v))
    out = []
    for st in plan:
        st = list(st)
        for i in _SPECIES_POS.get(st[0], ()):
            if i < len(st):
                st[i] = m(st[i])
        out.append(st)
    return out


def substitute_cause(record: dict, d: int) -> dict:
    """The record with its cause species replaced by species d in roles, laws and plan (for interventions/twins)."""
    role = CAUSE_ROLE[record["mtype"]]
    a = int(record["roles"][role])
    rec = json.loads(json.dumps(record))
    rec["roles"][role] = int(d)
    rec["plan"] = _map_plan(record["plan"], a, int(d))
    return rec


def role_twin(cfg, params: dict, state0: dict, record: dict) -> tuple[dict, dict, dict]:
    """(params', state0, record'): the cause species and the first distractor exchanged in the hidden law."""
    role = CAUSE_ROLE[record["mtype"]]
    a = int(record["roles"][role])
    d = int(record["distractor_species"][0])
    p = {k: np.array(v, copy=True) for k, v in params.items()}
    for name in ("rx_reactants", "rx_products"):
        p[name] = _swap_species(p[name], a, d)
    cat = np.asarray(p["rx_catalyst"]).astype(np.int64)
    p["rx_catalyst"] = np.where(cat == a, d, np.where(cat == d, a, cat)).astype(np.asarray(params["rx_catalyst"]).dtype)
    return p, state0, substitute_cause(record, d)


def twin_set(ws, records: list):
    from . import worlds as WD
    P, R = [], []
    for p, s, rec in zip(ws.params, ws.states, records):
        p2, _, r2 = role_twin(ws.cfg, p, s, rec)
        P.append(p2)
        R.append(r2)
    out = WD.WorldSet(ws.cfg, P, [dict(s) for s in ws.states], [f"{a}~roletwin" for a in ws.aliases], None,
                      {"kind": "variant/role_twin", "parent_set_id": ws.provenance.get("set_id")})
    out.provenance["set_id"] = out.content_sha256()[:16]
    return out, R


# ----------------------------------------------------------------------------------------------------- world sets
def family_set(family: str, n: int, split: str, start: int = 0, workers: int = 1):
    """(WorldSet, records) of n admitted worlds of a gen.disc family for a split (development seeds)."""
    from ..gen import disc
    from . import worlds as WD
    pool, records = disc.build_pool(family, n, split, workers=workers, start=start)
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{family}/{split}/{i}" for i in range(n)], [int(s) for s in pool.seeds],
                     {"kind": "disc-family development set", "family": family, "split": split, "start": int(start),
                      "salt": "PUBLIC development seeds (gen.disc.dev_seeds)"})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws, records


def null_rate(mtype: str, policy: str = "uniform", family_prefix: str = "A") -> dict | None:
    f = RESULTS / f"{family_prefix}-{mtype}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    se = d["discoverability"][policy]["stage_event"]
    return {"q_per_world_episode": se["q"], "ci95": se["q_ci95"], "policy": policy, "source": str(f.relative_to(C6)),
            "split": d.get("split"), "n_worlds": d.get("n_worlds")}


# ----------------------------------------------------------------------------------------------------- controllers
HEAT_WINDOW = 16          # DISC_D3 v2 look-back window k (ticks), declared in disc_verifier.DISC_D3_V2


def _heat_caused_np(run, prev, nxt, ev, alive0: bool, k: int | None = None) -> bool:
    """DISC_D3 v2 attribution for one controller tick (numpy twin of the jax heat detector): record this slot's
    successful APPLY_HEAT on its front cell, then credit a firing of the law only at a fired cell this slot heated
    within the last k ticks."""
    from ..gen.disc.detect import agent_matter_contrib
    k = int(HEAT_WINDOW if k is None else k)
    cfg, j = run.cfg, run.slot
    mem = run.__dict__.setdefault("_heat_mem", {})
    t = run.t
    if alive0 and int(nxt["agent_last_action"][j]) == schema.a_heat(cfg) and int(nxt["agent_last_ok"][j]) > 0:
        y, x = (int(v) for v in prev["agent_pos"][j])
        dy, dx = schema.DIRS[int(prev["agent_dir"][j])]
        mem[(y + dy, x + dx)] = t
    r = int(run.rec["detector"]["reaction"])
    if not alive0 or int(np.asarray(ev["rx_cell_count"])[r]) == 0:
        return False
    reac = np.asarray(run.p["rx_reactants"])[r].astype(np.int64)
    prod = np.asarray(run.p["rx_products"])[r].astype(np.int64)
    dm = (np.asarray(nxt["cell_matter"]).astype(np.int64) - np.asarray(prev["cell_matter"]).astype(np.int64)
          - agent_matter_contrib(np, cfg, prev, nxt, prod - reac))
    fired = np.all(dm == (prod - reac)[None, None, :], axis=-1)
    return any(bool(fired[c]) and t - tt < k for c, tt in mem.items()
               if 0 <= c[0] < cfg.height and 0 <= c[1] < cfg.width)


@contextlib.contextmanager
def _logging_runs(store: list, keep_transitions: bool = False, action_map=None):
    """Temporarily replace gen.disc.controllers.Run by a subclass that logs every tick (calibration only). With
    ``action_map`` (int [n_actions]) the body executes action_map[a] (the learner-level actuator intervention)."""
    from ..env.observe import observe
    from ..env.public import cell_solid, public_params
    from ..gen.disc import controllers as CT
    from .rollout import _projections
    shapes = schema.obs_shapes

    class LoggingRun(CT.Run):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            sh = shapes(self.cfg)
            self._wg, self._wv = _projections(self.cfg, int(np.prod(sh["grid"])), int(np.prod(sh["vec"])))
            self.trace = []
            store.append(self)

        def step(self, a):
            if action_map is not None:
                a = int(action_map[int(a)])
            heat_rec = self.rec.get("mtype") in HEAT_TYPES and self.rec["detector"]["kind"] == "cell_firing"
            o = observe(np, self.cfg, public_params(self.p), self.s, solid=cell_solid(np, self.cfg, self.p, self.s))
            g = np.asarray(o["grid"][self.slot], np.float64).reshape(-1)
            v = np.asarray(o["vec"][self.slot], np.float64).reshape(-1)
            proj = np.stack([g @ self._wg[i] + v @ self._wv[i] for i in range(2)])
            alive = int(self.s["agent_alive"][self.slot]) > 0
            prev = self.s
            d = super().step(a)
            caused = self.slot in d["agents"]
            caused_heat = caused
            if heat_rec:
                caused_heat = _heat_caused_np(self, prev, self.s, self.last[2], alive)
            row = {"a": int(a), "proj": proj, "alive": alive, "caused": caused, "caused_heat": caused_heat}
            if keep_transitions:
                row["transition"] = (prev, self.s, self.last[2], list(d["agents"]), bool(d["trigger"]),
                                     bool(d["observed"]))
            self.trace.append(row)
            return d

    orig = CT.Run
    CT.Run = LoggingRun
    try:
        yield
    finally:
        CT.Run = orig


CONTROLLER_KINDS = ("privileged", "obs_only", "sitter", "obs_only_v2")


def run_controller(kind: str, cfg, params, state0, record, slot: int, control: bool = False,
                   keep_transitions: bool = False, action_map=None, order_key: str | None = None) -> dict:
    """One (world, slot) episode of a reference controller (``CONTROLLER_KINDS``; "sitter" is the calibration
    adversary of disc_policies); returns caused, the per-tick log and the outcome."""
    from ..gen.disc import controllers as CT
    runs = []
    with _logging_runs(runs, keep_transitions, action_map):
        if kind == "privileged":
            out = CT.privileged(cfg, params, state0, record, slot, control=control)
        elif kind == "obs_only":
            from .calibration import protocol_of           # WS-FAM: the type-informed protocol (one real life)
            out = CT.ObsExperimenter(cfg, params, state0, record, slot, protocols=protocol_of(record),
                                     **dict(record.get("protocol_params", {}))).experiment()   # A v2: heat budget
        elif kind == "sitter":
            from .disc_policies import Sitter
            out = Sitter(cfg, params, state0, record, slot).experiment()
        elif kind == "obs_only_v2":                        # E2 reference v2 (disc_policies.REF_V2)
            from .calibration import protocol_of
            from .disc_policies import ObsReferenceV2
            if order_key is None:
                raise ValueError("obs_only_v2 needs its per-episode order key")
            out = ObsReferenceV2(cfg, params, state0, record, slot, order_key=order_key,
                                 protocols=protocol_of(record), **dict(record.get("protocol_params", {}))).experiment()
        else:
            raise ValueError(kind)
    run = runs[0]
    tr = run.trace
    return {"caused": any(t["caused"] for t in tr), "caused_heat": any(t["caused_heat"] for t in tr),
            "actions": [t["a"] for t in tr],
            "proj": np.stack([t["proj"] for t in tr]) if tr else np.zeros((0, 2)),
            "alive": [t["alive"] for t in tr], "ticks": len(tr),
            "outcome": {k: v for k, v in out.items() if k in ("success", "confirmed", "label")},
            **({"transitions": [t["transition"] for t in tr]} if keep_transitions else {})}


_CTRL_EPISODES: dict = {}


def clear_controller_cache() -> None:
    _CTRL_EPISODES.clear()


class ControllerArm:
    """A reference controller as a verifier arm: per (world, slot) ``episodes_per_world`` agent-episodes (E; one for
    the deterministic kinds); the other agents WAIT.

    * ``p`` < 1: a WEAK positive (calibration): in each (seed, world, slot[, episode]) the controller acts with
      probability p (a declared hash stream, ``mask_label``), otherwise the slot WAITs the whole episode. The rows then
      differ by seed; the effect is about p times the controller's own rate.
    * ``action_map``: the learner-level actuator intervention (disc_variants.ablation_map) applied to every step.
    * kind "obs_only_v2" (E2 reference v2): stochastic over episodes through its per-episode species order, keyed by
      the evaluator's world alias (a world and its variants share the key), the slot and the episode index.
    Episodes are cached per (kind, world set, action map, E)."""
    calibration_reference = True

    def __init__(self, name: str, kind: str, seeds=(0, 1), p: float = 1.0, action_map=None, mask_label: str = "",
                 episodes_per_world: int = 1):
        if kind not in CONTROLLER_KINDS:
            raise ValueError(f"unknown controller kind {kind!r}")
        self.name, self.kind, self.seeds = name, kind, list(seeds)
        self.p = float(p)
        self.action_map = None if action_map is None else np.asarray(action_map, np.int32)
        self.mask_label = mask_label or f"crucible6/discovery/weak/{name}"
        self.E = int(episodes_per_world)

    def with_action_map(self, action_map, suffix: str = "ablated") -> "ControllerArm":
        return ControllerArm(f"{self.name}/{suffix}", self.kind, self.seeds, self.p, action_map, self.mask_label,
                             self.E)

    def controller_kwargs(self, alias: str, slot: int, episode: int) -> dict:
        if self.kind != "obs_only_v2":
            return {}
        return {"order_key": f"{alias.split('~')[0]}/{int(slot)}/{int(episode)}"}

    def episodes(self, ws, records) -> list:
        """Per world: the controller's episodes, slot-major (index j * E + e); shared by every arm of the same kind,
        action map and E (weak arms mask the same episodes)."""
        am = None if self.action_map is None else self.action_map.tobytes()
        key = (self.kind, ws.provenance["set_id"], am, self.E)
        if key not in _CTRL_EPISODES:
            _CTRL_EPISODES[key] = [[run_controller(self.kind, ws.cfg, p, s, rec, j, action_map=self.action_map,
                                                   **self.controller_kwargs(alias, j, e))
                                    for j in range(ws.cfg.n_agents) for e in range(self.E)]
                                   for p, s, rec, alias in zip(ws.params, ws.states, records, ws.aliases)]
        return _CTRL_EPISODES[key]

    def mask(self, ws, seed: int) -> np.ndarray:
        """bool [W, A * E]: the agent-episodes in which the controller acts for this seed."""
        W, A, E = len(ws), ws.cfg.n_agents, self.E
        if self.p >= 1.0:
            return np.ones((W, A * E), bool)
        out = np.zeros((W, A * E), bool)
        for b, alias in enumerate(ws.aliases):
            base = alias.split("~")[0]            # variants of a world share its draws (paired across variants)
            for j in range(A):
                for e in range(E):
                    tag = f"{self.mask_label}/{int(seed)}/{base}/{j}" + (f"/{e}" if E > 1 else "")
                    h = hashlib.sha256(tag.encode()).digest()
                    out[b, j * E + e] = int.from_bytes(h[:8], "little") / 2.0 ** 64 < self.p
        return out

    def per_world(self, ws, records, seed: int | None = None, attribution: str = "v1") -> np.ndarray:
        """[W] fraction of the world's agent-episodes in which the slot caused the manifestation (``attribution``
        "v2": heat-type firings only at cells the slot heated, DISC_D3 v2 / v3)."""
        key = "caused_heat" if attribution == "v2" else "caused"
        caused = np.asarray([[e[key] for e in w] for w in self.episodes(ws, records)], bool)
        if seed is not None:
            caused = caused & self.mask(ws, seed)
        return caused.mean(1).astype(np.float64)

    def table(self, ws, records, attribution: str = "v1") -> np.ndarray:
        return np.stack([self.per_world(ws, records, s, attribution) for s in self.seeds])

    def replay_table(self, ws, records, T: int, perm, seed: int | None = None) -> np.ndarray:
        """Action table of the contingency-shuffled replay: world b replays world perm[b]'s per-slot runs (others
        WAIT in each run), masked slots of a weak arm replaying WAIT. E = 1: [T, B * A]; E > 1: [T, E * B * A] in the
        verifier's tile order (copy e holds episode e)."""
        eps = self.episodes(ws, records)
        A, E, B = ws.cfg.n_agents, self.E, len(ws)
        msk = self.mask(ws, seed) if seed is not None else np.ones((B, A * E), bool)
        out = np.zeros((T, E * B * A), np.int32)
        for e in range(E):
            for b, src in enumerate(perm):
                for j in range(A):
                    if not msk[src, j * E + e]:
                        continue
                    acts = eps[src][j * E + e]["actions"][:T]
                    out[:len(acts), (e * B + b) * A + j] = acts
        return out


# ----------------------------------------------------------------------------------------------------- interventions
def lab_interventions(ws, records, proto=None, max_slots: int = 1) -> dict:
    """The record's mechanism manipulated by the evaluator on each world (see the module docstring)."""
    from ..gen.disc import controllers as CT
    from . import levels as LV
    proto = proto or LV.VERIFIER
    rows = []
    for b, (p, s0, rec) in enumerate(zip(ws.params, ws.states, records)):
        slots = (rec.get("feasibility") or {}).get("slots_ok") or [0]
        for j in slots[:max_slots]:
            cause = CT.privileged(ws.cfg, p, s0, rec, j)
            null = CT.privileged(ws.cfg, p, s0, rec, j, control=True)
            # do(cause species := 0): the cause species removed from every cell and carry, the same plan executed on
            # a distractor species in its place (so the agent still heats / releases / REACTs)
            k = int(rec["roles"][CAUSE_ROLE[rec["mtype"]]])
            s_abs = {kk: np.array(v, copy=True) for kk, v in s0.items()}
            s_abs["cell_matter"][..., k] = 0
            s_abs["agent_carry"][..., k] = 0
            d = int(rec["distractor_species"][0])
            removed = CT.privileged(ws.cfg, p, s_abs, substitute_cause(rec, d), j)
            rows.append({"world": ws.aliases[b], "slot": int(j), "cause": bool(cause["success"]),
                         "null": bool(null["success"] or null["any_trigger"]),
                         "absent": bool(removed["success"] or removed["any_trigger"])})
    from .verifier import _intervention_summary
    return _intervention_summary(rows, proto)
