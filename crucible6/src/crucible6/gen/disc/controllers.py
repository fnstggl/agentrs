"""Reference controllers of the discovery families (WS-FAM). FEASIBILITY REFERENCES ONLY: nothing a controller does
is evidence of discovery by a learner (WORKSTREAMS_D section 0; DISCOVERY_DIRECTIVE Part I 7, Part III 14).

* ``Privileged`` (label "privileged-feasibility-reference"): reads the full state and the hidden mechanism record
  (map, species roles, which reaction), plans on (cell, heading) poses with the real action costs, and executes the
  record's ``plan`` (a list of elementary stages) with the learner's action ids from the REAL episode start (state0:
  own position, empty carry, initial energy). The other agents WAIT. It establishes "physically possible" and
  "reachable from ordinary initial conditions". With ``control=True`` it runs the same plan with the causal
  intervention replaced by WAIT (no heat / no release / no REACT): the mechanism must then NOT manifest.
* ``ObsExperimenter`` (label "observation-only-reference"): sees ONLY its own learner observation, through the v5
  contract (env.observation.ObservationLayout(cfg): the named fields sensory_grid, internal_state,
  previous_action_success; nothing outside env.experience.LEARNER_BATCH_KEYS, never VecEnv info), and resolves its
  action ids and costs from env.capabilities.action_space(cfg). It knows a fixed experimental
  protocol (which kinds of experiment to try: carry-and-REACT, heat-in-place, bring-one-species-to-another), never
  the world's hidden parameters (which species, which threshold, which reaction). It navigates egocentrically in its
  view window, runs the protocol on the species it sees, and decides from its observations alone whether a
  consequence occurred. Its success is counted only when the evaluator-side detector confirms the mechanism
  manifested in the same episode (true positive); claimed consequences the detector does not confirm are counted
  as false positives.
"""
from __future__ import annotations

import heapq

import numpy as np

from ... import ref, schema
from ...env.observe import observe
from ...env.public import cell_solid, public_params
from ...schema import A_MOVE, A_TURN_L, A_TURN_R, A_WAIT, DIRS, TERRAIN_ROCK
from .detect import detect, new_mem

PRIVILEGED_LABEL = "privileged-feasibility-reference"
OBS_LABEL = "observation-only-reference"


def learner_obs(cfg, params, state) -> dict:
    """Exactly what a learner gets: env.observe of the state with public params and the world-side solidity map."""
    return observe(np, cfg, public_params(params), state, solid=np.asarray(cell_solid(np, cfg, params, state)))


# ------------------------------------------------------------------------------------------------ pose planning
def passable(cfg, params, s, others):
    m = np.minimum(np.asarray(s["cell_matter"]), cfg.solid_mass).astype(np.int64)
    mass = m @ np.asarray(params["species_mass"]).astype(np.int64)
    ok = (np.asarray(s["cell_terrain"]) != TERRAIN_ROCK) & (mass < cfg.solid_mass)
    for (y, x) in others:
        ok[y, x] = False
    return ok


def plan_to(cfg, ok, start, goals, acts=None):
    """Cheapest (energy) action list from pose start (y, x, d) to any pose in goals over passable cells ``ok``.
    ``acts`` (an ``Actions`` table from env.capabilities) supplies the ids and declared costs; default: schema."""
    if acts is None:
        mv, tl, tr = A_MOVE, A_TURN_L, A_TURN_R
        c_mv, c_t = cfg.move_cost, cfg.turn_cost
    else:
        mv, tl, tr = acts.MOVE, acts.TURN_L, acts.TURN_R
        c_mv, c_t = acts.cost[mv], acts.cost[tl]
    H, W = ok.shape
    dist, prev = {start: 0}, {}
    pq = [(0, start)]
    while pq:
        c, u = heapq.heappop(pq)
        if c > dist.get(u, 1 << 30):
            continue
        if u in goals:
            acts = []
            while u != start:
                u, a = prev[u]
                acts.append(a)
            return acts[::-1], c
        y, x, d = u
        nbrs = [((y, x, (d + 3) % 4), tl, c_t), ((y, x, (d + 1) % 4), tr, c_t)]
        ny, nx = y + DIRS[d][0], x + DIRS[d][1]
        if 0 <= ny < H and 0 <= nx < W and ok[ny, nx]:
            nbrs.append(((ny, nx, d), mv, c_mv))
        for v, a, cost in nbrs:
            nc = c + cost + cfg.basal_cost
            if nc < dist.get(v, 1 << 30):
                dist[v], prev[v] = nc, (u, a)
                heapq.heappush(pq, (nc, v))
    return None, None


def facing_poses(ok, cell, own=None):
    H, W = ok.shape
    y, x = cell
    out = set()
    for d, (dy, dx) in enumerate(DIRS):
        py, px = y - dy, x - dx
        if 0 <= py < H and 0 <= px < W and (ok[py, px] or (own is not None and (py, px) == own)):
            out.add((py, px, d))
    return out


# ------------------------------------------------------------------------------------------------ closed-loop runner
class Run:
    """One episode on the reference simulator from a given state; one controlled slot, the others WAIT. Every tick is
    passed to the evaluator-side detector; the first trigger attributed to the slot (or to the world when nobody is
    near a spreading firing) is recorded."""

    def __init__(self, cfg, params, state0, record, slot, energy=None, horizon=None):
        self.cfg, self.p, self.rec, self.slot = cfg, params, record, int(slot)
        self.s = {k: np.array(v, copy=True) for k, v in state0.items()}
        if energy is not None:
            self.s["agent_energy"][self.slot] = int(energy)
        self.e0 = int(self.s["agent_energy"][self.slot])
        self.t = 0
        self.horizon = int(cfg.horizon if horizon is None else horizon)
        self.A = cfg.n_agents
        self.first = None              # first trigger by this slot: {"tick", "observed", "actions", "energy"}
        self.any_trigger = None        # first trigger by anyone (incl. world)
        self.n_actions = 0
        self.react_agent = False
        self.manifest = []             # [(tick, kind)]: primary detector triggers and the slot's agent_react
        self.mem = new_mem(cfg)        # per-episode detector memory (family C chain credit)
        self.stage_ticks = []          # ticks of the record's stage event (e.g. fuel made)
        self.actions_log = []          # joint action vector of every tick (families D-F: open-loop probe replays)

    def alive(self) -> bool:
        return int(self.s["agent_alive"][self.slot]) > 0

    def done(self) -> bool:
        return (not self.alive()) or self.t >= self.horizon

    def others(self):
        return [tuple(int(v) for v in self.s["agent_pos"][j]) for j in range(self.A)
                if j != self.slot and int(self.s["agent_alive"][j]) > 0]

    def pose(self):
        y, x = (int(v) for v in self.s["agent_pos"][self.slot])
        return (y, x, int(self.s["agent_dir"][self.slot]))

    def step(self, a: int) -> dict:
        acts = np.full(self.A, A_WAIT, np.int32)
        acts[self.slot] = int(a)
        prev = self.s
        self.actions_log.append(acts)
        self.s, ev = ref.step(self.cfg, self.p, prev, acts)
        self.last = (prev, self.s, ev)
        self.t += 1
        self.n_actions += 1
        d = detect(self.cfg, self.p, self.rec, prev, self.s, ev, self.mem)
        if d["stage"]:
            self.stage_ticks.append(self.t)
        if d["trigger"]:
            if self.any_trigger is None:
                self.any_trigger = {"tick": self.t, "observed": d["observed"]}
            mine = self.slot in d["agents"] or (d["world"] and self.slot == 0)
            if mine and self.first is None:
                self.first = {"tick": self.t, "observed": bool(d["observed"]), "actions": self.n_actions,
                              "energy_left": int(self.s["agent_energy"][self.slot]),
                              "energy_spent": self.e0 - int(self.s["agent_energy"][self.slot])}
        if d["trigger"]:
            self.manifest.append((self.t, self.rec["detector"]["kind"]))
        if self.rec.get("family_letter") in ("D", "E", "F"):    # multi-law worlds: every law's cell firing and
            for r, n in enumerate(np.asarray(ev["rx_cell_count"])):     # every agent REACT of a law counts as a
                if int(n) > 0:                                            # manifestation (claims confirmed by any
                    self.manifest.append((self.t, f"law{r}"))             # hidden law are not false positives)
            for r, n in enumerate(np.asarray(ev["rx_agent_count"])):
                if int(n) > 0:
                    self.manifest.append((self.t, f"law{r}_react"))
        if self.slot in d["react_agents"]:
            self.react_agent = True
            if not (d["trigger"] and self.rec["detector"]["kind"] == "agent_react"):
                self.manifest.append((self.t, "agent_react"))
        return d

    # ---------------------------------------------------------------- privileged movement
    def go_face(self, cell) -> bool:
        cell = (int(cell[0]), int(cell[1]))
        for _ in range(64):
            ok = passable(self.cfg, self.p, self.s, self.others())
            goals = facing_poses(ok, cell, own=self.pose()[:2])
            if self.pose() in goals:
                return True
            ok[self.pose()[0], self.pose()[1]] = True
            acts, _ = plan_to(self.cfg, ok, self.pose(), goals)
            if acts is None:
                return False
            for a in acts:
                if self.done():
                    return False
                before = self.pose()
                self.step(a)
                if self.pose() == before and a == A_MOVE:
                    break
        return False

    def nearest(self, pred) -> tuple | None:
        """Cheapest-to-face cell satisfying pred(y, x)."""
        ok = passable(self.cfg, self.p, self.s, self.others())
        ok[self.pose()[0], self.pose()[1]] = True
        H, W = ok.shape
        best, bc = None, None
        for y in range(H):
            for x in range(W):
                if not pred(y, x):
                    continue
                goals = facing_poses(ok, (y, x), own=self.pose()[:2])
                if not goals:
                    continue
                if self.pose() in goals:
                    return (y, x)
                acts, c = plan_to(self.cfg, ok, self.pose(), goals)
                if acts is not None and (bc is None or c < bc):
                    best, bc = (y, x), c
        return best


# ------------------------------------------------------------------------------------------------ privileged plans
def run_plan(run: Run, plan: list, control: bool = False) -> dict:
    """Execute a stage list. Stages (k = species index):
      ("grasp", k, n)       collect n units of k into the carry from the cheapest cells holding k
      ("face", k)           face the cheapest cell holding k (and, if given, not holding species in ("face", k, excl))
      ("face_empty",)       face the cheapest empty non-ROCK cell
      ("face_cell", [y, x]) face that cell
      ("release", k, n)     RELEASE n units of k into the front cell
      ("heat", n_max)       APPLY_HEAT until the mechanism triggers (privileged peek) or n_max actions
      ("wait", n_max)       WAIT until the mechanism triggers or n_max ticks
      ("react",)            REACT
      ("grasp_front", k, n) GRASP k from the front cell until n carried (waits up to 8 ticks for it to appear)
    With control=True the causal interventions (heat, release, react) are replaced by WAIT."""
    cfg, s = run.cfg, run.s
    log = []
    for st in plan:
        if run.done():
            break
        kind = st[0]
        if kind == "grasp":
            k, n = int(st[1]), int(st[2])
            tries = 0
            while int(run.s["agent_carry"][run.slot][k]) < n and not run.done() and tries < 16:
                tries += 1
                cell = run.nearest(lambda y, x: int(run.s["cell_matter"][y, x, k]) > 0)
                if cell is None or not run.go_face(cell):
                    log.append(("grasp_failed", k))
                    return {"stage": f"grasp:{k}", "log": log}
                while (int(run.s["agent_carry"][run.slot][k]) < n and int(run.s["cell_matter"][cell][k]) > 0
                       and not run.done()):
                    run.step(schema.a_grasp(cfg, k))
        elif kind == "face":
            k = int(st[1])
            excl = tuple(st[2]) if len(st) > 2 else ()
            cell = run.nearest(lambda y, x: int(run.s["cell_matter"][y, x, k]) > 0 and
                               all(int(run.s["cell_matter"][y, x, e]) == 0 for e in excl))
            if cell is None or not run.go_face(cell):
                return {"stage": f"face:{k}", "log": log}
        elif kind == "face_cell":
            if not run.go_face(tuple(int(v) for v in st[1])):
                return {"stage": "face_cell", "log": log}
        elif kind == "face_empty":
            occ = set(run.others()) | {run.pose()[:2]}
            cell = run.nearest(lambda y, x: int(run.s["cell_terrain"][y, x]) != TERRAIN_ROCK and
                               int(np.asarray(run.s["cell_matter"][y, x]).sum()) == 0 and (y, x) not in occ)
            if cell is None or not run.go_face(cell):
                return {"stage": "face_empty", "log": log}
        elif kind == "release":
            k, n = int(st[1]), int(st[2])
            for _ in range(n):
                if run.done():
                    break
                run.step(A_WAIT if control else schema.a_release(cfg, k))
        elif kind in ("heat", "wait"):
            n_max = int(st[1])
            for _ in range(n_max):
                if run.done() or run.first is not None:
                    break
                run.step(A_WAIT if (control or kind == "wait") else schema.a_heat(cfg))
        elif kind == "heat_until":
            want, n_max = [int(k) for k in st[1]], int(st[2])
            for _ in range(n_max):
                if run.done():
                    break
                y, x = (int(v) for v in run.s["agent_pos"][run.slot])
                dy, dx = DIRS[int(run.s["agent_dir"][run.slot])]
                if all(int(run.s["cell_matter"][y + dy, x + dx, k]) > 0 for k in want):
                    break
                run.step(A_WAIT if control else schema.a_heat(cfg))
        elif kind == "react":
            run.step(A_WAIT if control else schema.a_react(cfg))
        elif kind == "ignite":
            # ("ignite", r, n_max): APPLY_HEAT on the front cell until reaction r fires in it (privileged peek at the
            # tick's events and the front cell's matter) or n_max actions; families D-F (a fuel bed is lit)
            r, n_max = int(st[1]), int(st[2])
            fy, fx = _front(run)
            for _ in range(n_max):
                if run.done():
                    break
                m0 = np.array(run.s["cell_matter"][fy, fx], copy=True)
                run.step(A_WAIT if control else schema.a_heat(cfg))
                ev = run.last[2]
                if int(np.asarray(ev["rx_cell_count"])[r]) > 0 and not np.array_equal(m0, run.s["cell_matter"][fy, fx]):
                    break
        elif kind == "wait_until":
            # ("wait_until", [k...], n): WAIT until the front cell holds every listed species or n ticks (chains)
            want, n_max = [int(k) for k in st[1]], int(st[2])
            fy, fx = _front(run)
            for _ in range(n_max):
                if run.done() or all(int(run.s["cell_matter"][fy, fx, k]) > 0 for k in want):
                    break
                run.step(A_WAIT)
        elif kind == "face_pose":
            # ("face_pose", [y, x], d): stand at [y, x] - DIRS[d] with heading d (facing [y, x])
            cell, d = tuple(int(v) for v in st[1]), int(st[2])
            if not _go_pose(run, (cell[0] - DIRS[d][0], cell[1] - DIRS[d][1], d)):
                return {"stage": "face_pose", "log": log}
        elif kind == "attach":
            # ("attach", rel, n): ATTACH(rel) n times (v2 worlds); stops at the first failure
            rel, n = int(st[1]), int(st[2])
            for _ in range(n):
                if run.done():
                    break
                run.step(A_WAIT if control else schema.a_attach(cfg, rel))
                if not control and int(run.s["agent_last_ok"][run.slot]) == 0:
                    log.append(("attach_failed", run.t))
                    return {"stage": "attach", "log": log}
        elif kind == "grasp_front":
            k, n = int(st[1]), int(st[2])
            waited = 0
            while int(run.s["agent_carry"][run.slot][k]) < n and not run.done():
                y, x = (int(v) for v in run.s["agent_pos"][run.slot])
                dy, dx = DIRS[int(run.s["agent_dir"][run.slot])]
                if int(run.s["cell_matter"][y + dy, x + dx, k]) > 0:
                    run.step(schema.a_grasp(cfg, k))
                elif waited < 8:
                    run.step(A_WAIT)
                    waited += 1
                else:
                    return {"stage": f"grasp_front:{k}", "log": log}
        else:
            raise ValueError(f"unknown stage {kind!r}")
        log.append((kind, run.t))
    return {"stage": "done", "log": log}


def _front(run: Run) -> tuple:
    y, x = (int(v) for v in run.s["agent_pos"][run.slot])
    dy, dx = DIRS[int(run.s["agent_dir"][run.slot])]
    return y + dy, x + dx


def _go_pose(run: Run, pose: tuple) -> bool:
    """Walk to an exact pose (y, x, heading) (privileged planning on the true map)."""
    for _ in range(64):
        if run.pose() == pose:
            return True
        ok = passable(run.cfg, run.p, run.s, run.others())
        ok[run.pose()[0], run.pose()[1]] = True
        if not (0 <= pose[0] < ok.shape[0] and 0 <= pose[1] < ok.shape[1]) or not ok[pose[0], pose[1]]:
            return False
        acts, _ = plan_to(run.cfg, ok, run.pose(), {pose})
        if acts is None:
            return False
        for a in acts:
            if run.done():
                return False
            before = run.pose()
            run.step(a)
            if run.pose() == before and a == A_MOVE:
                break
    return run.pose() == pose


def privileged(cfg, params, state0, record, slot: int, control: bool = False, energy=None, horizon=None) -> dict:
    """Run the record's privileged plan for one slot from state0. Returns the outcome (label, success, tick, actions,
    energy spent, stage reached)."""
    run = Run(cfg, params, state0, record, slot, energy=energy, horizon=horizon)
    res = run_plan(run, [tuple(x) for x in record["plan"]], control=control)
    # finish the episode with WAITs (a spreading or delayed manifestation still counts if it is the slot's)
    tail = 0
    while run.first is None and not run.done() and tail < 16:
        run.step(A_WAIT)
        tail += 1
    out = {"label": PRIVILEGED_LABEL, "slot": int(slot), "control": bool(control), "success": run.first is not None,
           "stage": res["stage"], "ticks_run": run.t, "any_trigger": run.any_trigger is not None}
    if run.first is not None:
        out.update(run.first)
    return out


# ------------------------------------------------------------------------------------------------ observation-only
V_DR = ((-1, 0), (0, 1), (1, 0), (0, -1))     # window-frame directions: 0 ahead (up), 1 right, 2 behind, 3 left


class ObsView:
    """Decoded v5 observation of one slot. Reads ONLY the named v5 fields of the packed observation (contract v5 2):
    sensory_grid (matter_k, heat, blocked, agent, out_of_bounds), internal_state (energy, carry_k) and
    previous_action_success (last_ok). The log-compressed channels invert exactly on integers."""

    def __init__(self, cfg, grid: np.ndarray, vec: np.ndarray, layout=None):
        from ...env.observation import ObservationLayout
        lay = layout if layout is not None else ObservationLayout(cfg)
        o5 = lay.split({"grid": np.asarray(grid), "vec": np.asarray(vec)})
        K = cfg.chemistry.n_species
        V = cfg.view
        self.c = V // 2
        self.K = K
        sg = lay.fields["sensory_grid"]
        gi = {n: i for i, n in enumerate(sg.grid_names)}
        G = np.asarray(o5.sensory_grid.grid, np.float64)
        self.matter = np.rint(np.exp2(G[:, :, [gi[f"matter_{k}"] for k in range(K)]] * 8.0) - 1.0).astype(np.int64)
        self.heat = np.rint(np.exp2(G[:, :, gi["heat"]] * 16.0) - 1.0).astype(np.int64)
        self.blocked = G[:, :, gi["blocked"]] > 0.5
        self.agent = G[:, :, gi["agent"]] > 0.5
        self.oob = G[:, :, gi["out_of_bounds"]] > 0.5
        ist = lay.fields["internal_state"]
        vi = {n: i for i, n in enumerate(ist.vec_names)}
        I = np.asarray(o5.internal_state.vec, np.float64)
        self.energy = int(round(float(I[vi["energy"]]) * 1000.0))
        cap = float(cfg.carry_cap)
        self.carry = np.rint(I[[vi[f"carry_{k}"] for k in range(K)]] * cap).astype(np.int64)
        self.last_ok = int(round(float(np.asarray(o5.previous_action_success.vec)[0])))

    def free(self) -> np.ndarray:
        return ~(self.blocked | self.agent | self.oob)

    def front(self) -> tuple:
        return (self.c - 1, self.c)


class Actions:
    """Action ids and declared costs resolved from env.capabilities.action_space(cfg) (contract v5 3)."""

    def __init__(self, cfg):
        from ...env.capabilities import action_space
        sp = action_space(cfg)
        self.space = sp
        self.id = {tuple(k): a for a, k in enumerate(sp.kinds)}
        self.cost = dict(enumerate(sp.action_costs))
        self.WAIT, self.MOVE = self.id[("WAIT", 0)], self.id[("MOVE", 0)]
        self.TURN_L, self.TURN_R = self.id[("TURN_L", 0)], self.id[("TURN_R", 0)]
        self.REACT, self.HEAT = self.id[("REACT", 0)], self.id[("APPLY_HEAT", 0)]
        self.ATTACH = [self.id[("ATTACH", r)] for r in range(3)] if ("ATTACH", 0) in self.id else []

    def grasp(self, k):
        return self.id[("GRASP", int(k))]

    def release(self, k):
        return self.id[("RELEASE", int(k))]


class Memory:
    """The experimenter's own map, built ONLY from its observations and proprioception: its pose is dead-reckoned in
    its own frame (origin = where it started, heading 0 = its initial heading) from its own actions and last_ok;
    every window cell it has seen is stored (matter units, solidity, out-of-bounds) at its own-frame coordinates."""

    def __init__(self, cfg, acts: "Actions" = None):
        self.cfg = cfg
        self.acts = acts if acts is not None else Actions(cfg)
        n = 2 * max(cfg.height, cfg.width) + 3
        self.n, self.o = n, n // 2
        K = cfg.chemistry.n_species
        self.known = np.zeros((n, n), bool)
        self.free = np.zeros((n, n), bool)
        self.matter = np.zeros((n, n, K), np.int64)
        self.agents = set()
        self.pose = (self.o, self.o, 0)

    def update_pose(self, a: int, ok: bool):
        y, x, d = self.pose
        if a == self.acts.MOVE and ok:
            y, x = y + DIRS[d][0], x + DIRS[d][1]
        elif a == self.acts.TURN_L and ok:
            d = (d + 3) % 4
        elif a == self.acts.TURN_R and ok:
            d = (d + 1) % 4
        self.pose = (y, x, d)

    def integrate(self, v: "ObsView"):
        y0, x0, d = self.pose
        fwd, rgt = DIRS[d], DIRS[(d + 1) % 4]
        V = 2 * v.c + 1
        self.agents = set()
        for i in range(V):
            for j in range(V):
                ah, rt = v.c - i, j - v.c
                y, x = y0 + ah * fwd[0] + rt * rgt[0], x0 + ah * fwd[1] + rt * rgt[1]
                if not (0 <= y < self.n and 0 <= x < self.n):
                    continue
                self.known[y, x] = True
                self.free[y, x] = not (v.blocked[i, j] or v.oob[i, j])
                self.matter[y, x] = v.matter[i, j]
                if v.agent[i, j]:
                    self.agents.add((y, x))

    def front(self) -> tuple:
        y, x, d = self.pose
        return (y + DIRS[d][0], x + DIRS[d][1])

    def plan(self, goals: set) -> list | None:
        ok = self.free & self.known
        for c in self.agents:
            ok[c] = False
        ok[self.pose[0], self.pose[1]] = True
        acts, _ = plan_to(self.cfg, ok, self.pose, goals, self.acts)
        return acts

    def facing_goals(self, cells) -> set:
        ok = self.free & self.known
        for c in self.agents:
            ok[c] = False
        g = set()
        for cell in cells:
            g |= facing_poses(ok, cell, own=self.pose[:2])
        return g

    def frontier(self) -> list:
        k, f = self.known, self.free & self.known
        out = []
        for y in range(1, self.n - 1):
            for x in range(1, self.n - 1):
                if f[y, x] and (y, x) not in self.agents and (not k[y - 1, x] or not k[y + 1, x] or not k[y, x - 1]
                                                              or not k[y, x + 1]):
                    out.append((y, x))
        return out


class ObsExperimenter:
    """Observation-only reference experimenter for one slot (see the module docstring). ``protocols`` is the ordered
    tuple of experiment kinds it may run: "react" (carry up to 2 units of a species, REACT, read the energy and carry
    change), "heat" (face a cell holding a species, APPLY_HEAT until the cell changes, the cell's heat stops rising,
    or heat_max actions), "mix" (carry one unit of species k to a cell holding species j != k, RELEASE it, watch the
    cell for ``watch`` ticks), "mixheat" (mix, then heat that cell), "heatcells" (heat, one after another, up to 4
    different remembered cells holding the species). Species are tried in the order first seen, rotated by the slot index (two bodies
    cover different species first). It stops at the first perceived consequence (stop_on_first) or when its energy
    falls below a reserve / the horizon ends.

    Each perceived consequence (a "claim") carries the tick its experiment started; it is CONFIRMED when the
    evaluator saw a manifestation of the world's hidden law in that window: the primary one (record detector) or
    the slot's own agent REACT of the mechanism reaction. Unconfirmed claims are false positives."""

    def __init__(self, cfg, params, state0, record, slot, protocols=("react", "heat", "mix"), heat_max=12,
                 watch=4, reserve=24, horizon=None, stop_on_first=True, energy=None):
        self.run = Run(cfg, params, state0, record, slot, energy=energy, horizon=horizon)
        self.cfg, self.p, self.slot, self.rec = cfg, params, int(slot), record
        self.protocols = tuple(protocols)
        self.heat_max, self.watch, self.reserve = int(heat_max), int(watch), int(reserve)
        self.stop_on_first = bool(stop_on_first)
        self.claims = []
        self.seen_order = []
        self.tried = set()
        self.walk = 0
        self.log = []
        self.heated = set()
        self.max_cells = 4
        from ...env.observation import ObservationLayout
        self.layout = ObservationLayout(cfg)
        self.ax = Actions(cfg)
        self.mem = Memory(cfg, self.ax)
        self.mem_tick = -1
        self._view = None
        self.K = cfg.chemistry.n_species
        self.bed_units, self.watch_long, self.glue_units = 12, 24, 3
        self.kits = []
        self.ignite_heat = {}
        self.bed_log = []
        self.glue_results = {}
        self.fuels = []                 # species that changed when two units of it were heated alone (fuel test)
        self.no_glue = set()            # species whose glue load never bonded (ATTACH last_ok stayed 0)

    # ---------------------------------------------------------------- observation access (ONLY env.observe)
    def packed_obs(self) -> dict:
        """The slot's packed v5 observation {"grid", "vec"} as the environment emits it (env.observe of the state with
        public params and the world-side solidity map): the experimenter's ONLY input."""
        o = learner_obs(self.cfg, self.p, self.run.s)
        out = {"grid": np.asarray(o["grid"][self.slot]), "vec": np.asarray(o["vec"][self.slot])}
        from ...env.experience import LEARNER_BATCH_KEYS
        assert set(out) <= LEARNER_BATCH_KEYS
        return out

    def view(self) -> ObsView:
        if self._view is None or self.mem_tick != self.run.t:
            o = self.packed_obs()
            self._view = ObsView(self.cfg, o["grid"], o["vec"], self.layout)
            self.mem.integrate(self._view)
            self.mem_tick = self.run.t
        return self._view

    def note_seen(self, v: ObsView):
        present = np.flatnonzero(self.mem.matter.reshape(-1, v.K).sum(0) > 0)
        for k in present:
            if int(k) not in self.seen_order:
                self.seen_order.append(int(k))

    def order(self) -> list:
        n = len(self.seen_order)
        if n == 0:
            return []
        r = self.slot % n
        return self.seen_order[r:] + self.seen_order[:r]

    def act(self, a):
        self.run.step(int(a))
        o = self.packed_obs()
        v = ObsView(self.cfg, o["grid"], o["vec"], self.layout)
        self.mem.update_pose(int(a), v.last_ok > 0)               # own previous_action_success (proprioception)
        self.mem.integrate(v)                                     # then map the new window at the new pose
        self._view, self.mem_tick = v, self.run.t

    def budget_ok(self) -> bool:
        return not self.run.done() and self.view().energy > self.reserve

    def explore_step(self, v: ObsView) -> bool:
        """One step toward the nearest frontier of the experimenter's own map (a remembered free cell next to an
        unseen one); a turn when there is none."""
        fr = self.mem.frontier()
        if fr:
            goals = {(y, x, d) for (y, x) in fr for d in range(4)}
            acts = self.mem.plan(goals)
            if acts:
                self.act(acts[0])
                return True
        fy, fx = v.front()
        self.act(self.ax.MOVE if (v.free()[fy, fx] and self.walk % 3 != 2) else self.ax.TURN_R)
        self.walk += 1
        return False

    def approach(self, pred, max_steps=60, exclude=()) -> bool:
        """Walk (replanning on its own map every tick) until facing a remembered cell satisfying pred(matter
        vector) and not in ``exclude`` (own-frame cells); explore when no such cell is known."""
        for _ in range(max_steps):
            if not self.budget_ok():
                return False
            v = self.view()
            self.note_seen(v)
            mem = self.mem
            cells = [(y, x) for y, x in zip(*np.nonzero(mem.known)) if pred(mem.matter[y, x])
                     and (int(y), int(x)) not in exclude]
            if mem.front() in cells:
                return True
            goals = mem.facing_goals(cells)
            acts = mem.plan(goals) if goals else None
            if not acts:
                self.explore_step(v)
                continue
            self.act(acts[0])
        return False

    def claim(self, start, protocol, species, **kw):
        self.claims.append({"start": int(start), "tick": self.run.t, "protocol": protocol,
                            "species": [int(k) for k in species], **kw})

    # ---------------------------------------------------------------- protocols
    def try_react(self, k) -> bool:
        if not self.approach(lambda m: m[k] > 0):
            return False
        for _ in range(3):
            v = self.view()
            if v.carry[k] >= 2 or v.matter[v.front()][k] == 0 or not self.budget_ok():
                break
            self.act(self.ax.grasp(k))
        v0 = self.view()
        if v0.carry[k] == 0:
            return False
        start = self.run.t
        self.act(self.ax.REACT)
        v1 = self.view()
        credited = (v1.energy - v0.energy) + self.cfg.basal_cost + self.ax.cost[self.ax.REACT]
        if v1.last_ok and (credited > 0 or not np.array_equal(v1.carry, v0.carry)):
            self.claim(start, "react", [k], credited=int(credited),
                       carry_changed=bool(not np.array_equal(v1.carry, v0.carry)))
            return True
        return False

    def heat_watch(self, m0, start, proto, species, heat_max=None) -> bool:
        """APPLY_HEAT on the front cell until its matter differs from m0 (claim), its heat stops rising, or
        heat_max actions."""
        v0 = self.view()
        hist = [int(v0.heat[v0.front()])]
        for i in range(self.heat_max if heat_max is None else int(heat_max)):
            if not self.budget_ok():
                return False
            self.act(self.ax.HEAT)
            v = self.view()
            hist.append(int(v.heat[v.front()]))
            if not np.array_equal(v.matter[v.front()], m0):
                self.claim(start, proto, species, heats=i + 1, front_heat=hist[-1])
                return True
            if len(hist) >= 4 and hist[-1] - hist[-3] < 2:
                return False                      # the cell's heat stopped rising: give up on this cell
        return False

    def try_heat(self, k) -> bool:
        if not self.approach(lambda m: m[k] > 0):
            return False
        v0 = self.view()
        return self.heat_watch(v0.matter[v0.front()].copy(), self.run.t, "heat", [k])

    def try_heatcells(self, k, i) -> bool:
        """Heat the next remembered cell holding k that this body has not heated yet (position-dependent laws)."""
        if not self.approach(lambda m: m[k] > 0, exclude=self.heated):
            return False
        self.heated.add(tuple(int(c) for c in self.mem.front()))
        v0 = self.view()
        return self.heat_watch(v0.matter[v0.front()].copy(), self.run.t, "heatcells", [k],
                               heat_max=3 * self.heat_max)

    def try_mixheat(self, k, j) -> bool:
        """Carry one unit of k to a cell holding j, RELEASE it, then heat that cell (composition x temperature)."""
        if not self.approach(lambda m: m[k] > 0):
            return False
        if self.view().carry[k] == 0:
            self.act(self.ax.grasp(k))
            if self.view().carry[k] == 0:
                return False
        if not self.approach(lambda m: m[j] > 0 and m[k] == 0):
            return False
        v0 = self.view()
        m0 = v0.matter[v0.front()].copy()
        start = self.run.t
        self.act(self.ax.release(k))
        if not self.view().last_ok:
            return False
        m0[k] += 1
        if not np.array_equal(self.view().matter[self.view().front()], m0):
            self.claim(start, "mix", [k, j], after_ticks=0)
            return True
        return self.heat_watch(m0, start, "mixheat", [k, j])

    # ---------------------------------------------------------------- families D-F protocols (construction)
    def gather(self, k, n) -> int:
        """Collect up to n units of k from remembered cells holding k (one GRASP takes one unit)."""
        for _ in range(8):
            if self.view().carry[k] >= n or not self.budget_ok():
                break
            if not self.approach(lambda m: m[k] > 0):
                break
            while self.view().carry[k] < n and self.view().matter[self.view().front()][k] > 0 and self.budget_ok():
                self.act(self.ax.grasp(k))
                if not self.view().last_ok:
                    break
        return int(self.view().carry[k])

    def empty_cell_ahead(self, max_heat: int = 8) -> bool:
        """Face a remembered free cell holding no matter whose observed heat is at most ``max_heat`` (a cold cell: an
        earlier experiment's warm cell would confound the next one)."""
        hot = set()
        for _ in range(12):
            if not self.approach(lambda m: m.sum() == 0, exclude=hot):
                return False
            v = self.view()
            if int(v.heat[v.front()]) <= max_heat:
                return True
            hot.add(tuple(int(c) for c in self.mem.front()))
        return False

    def try_fuel(self, k) -> bool:
        """Ignition test on TWO carried units (a reaction consumes at most max_coeff = 2 units of a species; the
        fuel-bed protocol's first step; not a claim): release them into an empty cell and heat it until its matter
        changes or its heat stops rising. A change marks k as a fuel candidate."""
        if self.gather(k, 2) < 1 or not self.empty_cell_ahead(max_heat=1 << 20):
            return False
        v0 = self.view()
        m0 = v0.matter[v0.front()].copy()
        while self.view().carry[k] > 0 and self.budget_ok():
            self.act(self.ax.release(k))
            if not self.view().last_ok:
                return False
            m0[k] += 1
        hist = [int(self.view().heat[self.view().front()])]
        for _ in range(self.heat_max):
            if not self.budget_ok():
                return False
            self.act(self.ax.HEAT)
            v = self.view()
            hist.append(int(v.heat[v.front()]))
            if not np.array_equal(v.matter[v.front()], m0):
                self.fuels.append(int(k))
                self.ignite_heat[int(k)] = hist[-2]        # the heat it had before the change (observed)
                return True
            if len(hist) >= 4 and hist[-1] - hist[-3] < 2:
                return False
        return False

    def load_kit(self, k, n_k, others, n_other=2) -> dict:
        """Carry n_k units of k and up to n_other units of each species in ``others`` (as available)."""
        self.gather(k, n_k)
        for j in others:
            if j != k and self.budget_ok():
                self.gather(j, n_other)
        return {int(q): int(self.view().carry[q]) for q in range(self.K) if self.view().carry[q] > 0}

    def release_all(self, first=None, last: bool = False) -> bool:
        """RELEASE every carried unit into the front cell (species ``first`` first, or last when ``last``)."""
        rest = [q for q in range(self.K) if q != first]
        order = (rest + [first]) if (first is not None and last) else (([first] if first is not None else []) + rest)
        for q in order:
            while self.view().carry[q] > 0 and self.budget_ok():
                self.act(self.ax.release(q))
                if not self.view().last_ok:
                    return False
        return True

    def try_bed(self, k) -> bool:
        """Fuel bed (type-informed, observation-only): carry ``bed_units`` units of fuel candidate k and two units of
        every other species seen, release them all into one empty cell, heat until the cell lights (the fuel is
        consumed, or the cell's heat rises by more than one APPLY_HEAT gives) or its heat stops rising, then watch it
        for ``watch_long`` ticks: a DECREASE of any other species there is the claimed consequence (the fuel's own
        reaction consumes only k)."""
        kit = self.load_kit(k, self.bed_units, [q for q in self.order() if q != k])
        self.kits.append(kit)
        # a cell clearly colder than the heat at which the fuel test changed (so the bed does not light while it is
        # still being loaded); the experimenter's own walking warms the cells it crosses
        cold = max(4, int(self.ignite_heat.get(int(k), 16)) // 2)
        if kit.get(k, 0) < 1 or not self.empty_cell_ahead(max_heat=cold):
            return False
        start = self.run.t
        if not self.release_all(first=k, last=True):          # the fuel last: the bed is complete before it can light
            return False
        v = self.view()
        m0 = v.matter[v.front()].copy()
        hist = [int(v.heat[v.front()])]
        lit = False
        self.bed_log.append({"kit": kit, "start_heat": hist[0], "peak": hist[0]})
        for i in range(self.heat_max + self.watch_long):
            if not self.budget_ok():
                return False
            v = self.view()
            self.bed_log[-1]["peak"] = max(self.bed_log[-1]["peak"], int(v.heat[v.front()]))
            dec = [q for q in range(self.K) if q != k and int(v.matter[v.front()][q]) < int(m0[q])]
            if dec:
                self.claim(start, "bed", [k] + dec, ticks=self.run.t - start, front_heat=int(v.heat[v.front()]))
                return True
            if not lit and i < self.heat_max:
                self.act(self.ax.HEAT)
                v = self.view()
                hist.append(int(v.heat[v.front()]))
                if int(v.matter[v.front()][k]) < int(m0[k]) or hist[-1] - hist[-2] > self.cfg.heat_units:
                    lit = True
                elif len(hist) >= 4 and hist[-1] - hist[-3] < 2:
                    return False
            else:
                self.act(self.ax.WAIT)
        return False

    def _pose_for(self, f, g) -> tuple | None:
        """An own-frame pose (y, x, d) facing f such that g is the left / ahead / right neighbour of f relative to
        heading d (ATTACH(rel) target), with the pose cell a remembered free cell other than g."""
        mem = self.mem
        for d in range(4):
            py, px = f[0] - DIRS[d][0], f[1] - DIRS[d][1]
            if not (0 <= py < mem.n and 0 <= px < mem.n) or not (mem.known[py, px] and mem.free[py, px]):
                continue
            if (py, px) == tuple(g) or ((py, px) in mem.agents and (py, px) != mem.pose[:2]):
                continue
            for rel, off in enumerate((3, 0, 1)):
                gd = (d + off) % 4
                if (f[0] + DIRS[gd][0], f[1] + DIRS[gd][1]) == tuple(g):
                    return (py, px, d), rel
        return None

    def _bond_site(self):
        """A cold empty free cell f (faced) with an empty free neighbour g and a pose facing f from which g is the
        left / ahead / right neighbour: (f, g, pose, rel) in the own frame, or None."""
        mem = self.mem
        for _ in range(3):
            if not self.empty_cell_ahead():
                return None
            f = mem.front()
            for dy, dx in DIRS:
                g = (f[0] + dy, f[1] + dx)
                if not (0 <= g[0] < mem.n and 0 <= g[1] < mem.n):
                    continue
                if mem.known[g] and mem.free[g] and int(mem.matter[g].sum()) == 0 and g not in mem.agents \
                        and g != mem.pose[:2]:
                    pr = self._pose_for(f, g)
                    if pr is not None:
                        return f, g, pr[0], pr[1]
            self.explore_step(self.view())
        return None

    def _face_target(self, target) -> bool:
        for _ in range(40):
            if self.mem.front() == target or not self.budget_ok():
                break
            acts = self.mem.plan(self.mem.facing_goals([target]))
            if not acts:
                return False
            self.act(acts[0])
        return self.mem.front() == target

    def _go_pose_own(self, pose) -> bool:
        for _ in range(40):
            if self.mem.pose == pose or not self.budget_ok():
                break
            acts = self.mem.plan({pose})
            if not acts:
                return False
            self.act(acts[0])
        return self.mem.pose == pose

    def try_glue(self, k) -> bool:
        """Glue test (identification protocol, not a claim): put ONE unit of k into each of two empty neighbouring
        cells and ATTACH them; if that fails, add two more units to each (three per cell) and ATTACH again. The
        ATTACH outcomes (previous_action_success) are what the experimenter learns: whether k bonds to itself at one
        and at three units per cell (a graded reading of its bond affinity against the world's threshold)."""
        if not self.ax.ATTACH or self.gather(k, 6) < 2:
            return False
        site = self._bond_site()
        if site is None:
            return False
        f, g, pose, rel = site
        res = []
        for add in (1, 2):
            if int(self.view().carry[k]) < 2 * add:
                break
            for target in (g, f):
                if target == f:
                    if not self._go_pose_own(pose):
                        return False
                elif not self._face_target(target):
                    return False
                for _ in range(add):
                    self.act(self.ax.release(k))
            self.act(self.ax.ATTACH[rel])
            res.append(bool(self.view().last_ok))
            if res[-1]:
                break
        self.glue_results[int(k)] = res
        if len(res) == 2 and not any(res):              # failed at three units per cell as well
            self.no_glue.add(int(k))
        return False

    def try_bond(self, k) -> bool:
        """Construction (type-informed, observation-only): carry 2 x glue_units of candidate glue k and two units of
        every other species seen; put glue_units of k plus all the other units into an empty cell f and glue_units
        of k into an empty neighbour g of f, then ATTACH(f, g) up to 3 times and watch f: a DECREASE of any species
        other than k there is the claimed consequence. An ATTACH that never succeeds marks k as not gluing at this
        load (proprioception: previous_action_success)."""
        if not self.ax.ATTACH or k in self.no_glue:
            return False
        kit = self.load_kit(k, 2 * self.glue_units, [q for q in self.order() if q != k])
        if kit.get(k, 0) < 2:
            return False
        mem = self.mem
        site = None
        for _ in range(3):
            if not self.empty_cell_ahead():
                return False
            f = mem.front()
            for dy, dx in DIRS:
                g = (f[0] + dy, f[1] + dx)
                if not (0 <= g[0] < mem.n and 0 <= g[1] < mem.n):
                    continue
                if mem.known[g] and mem.free[g] and int(mem.matter[g].sum()) == 0 and g not in mem.agents \
                        and g != mem.pose[:2]:
                    pr = self._pose_for(f, g)
                    if pr is not None:
                        site = (f, g, pr)
                        break
            if site is not None:
                break
            self.explore_step(self.view())
        if site is None:
            return False
        f, g, (pose, rel) = site
        start = self.run.t
        half = max(1, int(self.view().carry[k]) // 2)
        for target in (g, f):
            for _ in range(40):
                if self.mem.front() == target or not self.budget_ok():
                    break
                acts = self.mem.plan(self.mem.facing_goals([target]))
                if not acts:
                    return False
                self.act(acts[0])
            if self.mem.front() != target:
                return False
            if target == g:
                for _ in range(half):
                    self.act(self.ax.release(k))
            elif not self.release_all(first=k):
                return False
        for _ in range(40):
            if self.mem.pose == pose or not self.budget_ok():
                break
            acts = self.mem.plan({pose})
            if not acts:
                return False
            self.act(acts[0])
        if self.mem.pose != pose:
            return False
        v = self.view()
        m0 = v.matter[v.front()].copy()
        bonded = False
        for i in range(3 + self.watch):
            if not self.budget_ok():
                return False
            v = self.view()
            dec = [q for q in range(self.K) if q != k and int(v.matter[v.front()][q]) < int(m0[q])]
            if dec:
                self.claim(start, "bond", [k] + dec, attaches=i, bonded=bonded)
                return True
            if i < 3:
                self.act(self.ax.ATTACH[rel])
                bonded = bonded or bool(self.view().last_ok)
            else:
                self.act(self.ax.WAIT)
        if not bonded:
            self.no_glue.add(int(k))
        return False

    def try_mix(self, k, j) -> bool:
        if not self.approach(lambda m: m[k] > 0):
            return False
        v = self.view()
        if v.carry[k] == 0:
            self.act(self.ax.grasp(k))
            if self.view().carry[k] == 0:
                return False
        if not self.approach(lambda m: m[j] > 0 and m[k] == 0):
            return False
        v0 = self.view()
        m0 = v0.matter[v0.front()].copy()
        start = self.run.t
        self.act(self.ax.release(k))
        v1 = self.view()
        if not v1.last_ok:
            return False
        expect = m0.copy()
        expect[k] += 1
        for w in range(self.watch + 1):
            v = self.view()
            if not np.array_equal(v.matter[v.front()], expect):
                self.claim(start, "mix", [k, j], after_ticks=w)
                return True
            if w < self.watch:
                if not self.budget_ok():
                    return False
                self.act(self.ax.WAIT)
        return False

    def next_experiment(self):
        order = self.order()
        for proto in self.protocols:
            if proto in ("mix", "mixheat"):
                for k in order:
                    for j in order:
                        if j != k and (proto, k, j) not in self.tried:
                            return (proto, k, j)
            elif proto == "heatcells":
                for k in order:
                    for i in range(self.max_cells):
                        if (proto, k, i) not in self.tried:
                            return (proto, k, i)
            elif proto == "bed":                 # fuel test, and a bed as soon as a fuel candidate is known
                for k in [f for f in order if f in self.fuels]:
                    if (proto, k) not in self.tried:
                        return (proto, k)
                for k in order:
                    if ("fuel", k) not in self.tried:
                        return ("fuel", k)
            elif proto == "bond":
                for k in order:
                    if k not in self.no_glue and (proto, k) not in self.tried:
                        return (proto, k)
            elif proto == "glue":
                for k in order:
                    if (proto, k) not in self.tried:
                        return (proto, k)
            else:
                for k in order:
                    if (proto, k) not in self.tried:
                        return (proto, k)
        return None

    def experiment(self) -> dict:
        for _ in range(96):
            if (self.claims and self.stop_on_first) or not self.budget_ok():
                break
            self.note_seen(self.view())
            todo = self.next_experiment()
            if todo is None:
                moved = False
                for _ in range(6):
                    if not self.budget_ok():
                        break
                    moved = self.explore_step(self.view()) or moved
                if not moved and not self.mem.frontier():
                    break                                   # everything reachable seen and tried
                continue
            self.tried.add(todo)
            t0, e0 = self.run.t, self.view().energy
            fn = {"react": self.try_react, "heat": self.try_heat, "mix": self.try_mix, "mixheat": self.try_mixheat,
                  "heatcells": self.try_heatcells, "fuel": self.try_fuel, "bed": self.try_bed,
                  "bond": self.try_bond, "glue": self.try_glue}[todo[0]]
            ok = fn(*todo[1:])
            self.log.append({"experiment": list(todo), "claimed": bool(ok), "ticks": [t0, self.run.t],
                             "energy": [e0, self.view().energy]})
        return self.result()

    def result(self) -> dict:
        prim = self.rec["detector"]["kind"]
        conf = []
        for c in self.claims:
            kinds = sorted({k for (t, k) in self.run.manifest if c["start"] < t <= c["tick"]})
            conf.append(dict(c, manifestations=kinds))
        return {"label": OBS_LABEL, "slot": self.slot, "protocols": list(self.protocols),
                "claimed": bool(conf),
                "confirmed": any(prim in c["manifestations"] for c in conf),
                "confirmed_any": any(c["manifestations"] for c in conf),
                "false_positive": any(not c["manifestations"] for c in conf),
                "claims": conf, "ticks_run": self.run.t, "first_trigger": self.run.first,
                "species_seen": list(self.seen_order), "log": self.log,
                "experiments_tried": [list(t) for t in sorted(self.tried, key=str)]}
