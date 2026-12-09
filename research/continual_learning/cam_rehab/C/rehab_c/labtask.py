"""LabWorld test bed: CAM's own diagnostic world (byte-identical copy, cam_rehab/C/labworld_c8db8c48a) driven through
CAM's contracts (ActionSpec, AuthorizationDecision, LabVerifier-signed OutcomeObservations) and exposed to the
research-copy learners through REHAB-A's event API (the same public payloads as camrehab.envs).

Per episode: a fresh LabWorld with the family's mechanism (LabConfig.seed = family world seed: channel features, hidden
weights w, channel delays), a fresh SimClock and an episode noise stream (LabWorld.rng reseeded; the mechanism is
untouched). H = 10 decisions, one every 6 simulated hours; each decision chooses among 6 proposals drawn by the
evaluator from LabWorld's tool menu (lab.act(channel, effort), lab.probe, lab.unlock, lab.noise, wait). Outcomes:
adopters attributed to a lab.act within LabWorld's 2-day attribution window, arriving after exponential delays of 1 h
to 3 days, measured and SIGNED by LabVerifier (check_measurement is asserted before delivery); delivered when due
(most after the episode's last decision). Objective (LabVerifier.verify): reach `target` adopters by the deadline
(last decision + the attribution window). Mechanism change: LabWorld's own change_at_s (w -> -w) switched on for the
episodes of regime 1 (lineage-level change after the first learning blocks).

Public interface for the learner (no task ids; family label withheld): observation (4) = [adopters total / target,
new adopters since the previous decision / 10, budget remaining / budget, time remaining / horizon]; goal (6) = [1, 0,
0, 0, target / 50, 1]; proposal code (2) = a frozen, hashed 2-d code per (operation, channel, effort). The hidden
state (door unlocked, pending arrivals) is not observed: history matters.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Optional

import numpy as np

from camrehab.envs import _seed
from labworld_c8db8c48a.contracts import (ActionSpec, AuthorizationDecision, AuthVerdict, GoalStatus, Modality,
                                          OutcomeStatus, SimClock)
from labworld_c8db8c48a.diagnostics.world import DAY, LabConfig, LabVerifier, LabWorld, lab_task

H_DEC = 10
INTERVAL = 6 * 3600.0
N_CAND = 6
GAMMA = 0.9
PUBLIC_LABEL = "task"


def action_code(op: str, ch: int = 0, effort: int = 0, n_ch: int = 6) -> np.ndarray:
    c = -1.0 + 2.0 * ch / max(1, n_ch - 1)
    return np.array({"lab.act": (c, effort / 3.0), "lab.probe": (c, -1.0 / 3.0), "lab.unlock": (0.0, -2.0 / 3.0),
                     "lab.noise": (0.5, -1.0), "wait": (-0.5, -1.0)}[op], np.float32)


CODE_HASH = hashlib.sha256(b"".join(action_code(o, c, e).tobytes() for o in ("lab.act", "lab.probe", "lab.unlock",
                                                                               "lab.noise", "wait")
                                    for c in range(6) for e in (1, 2, 3))).hexdigest()[:16]


class LabTaskEvaluator:
    """Sealed evaluator on LabWorld with REHAB-A's Evaluator interface (run_block, heldout_eval, set_regime)."""
    task = "labworld"

    def __init__(self, sealed_seed: int, family_offset: int = 0, target: int = 14, n_families: int = 1):
        self.sealed = int(sealed_seed)
        self.world_seed = 1000 + int(family_offset)
        self.target = int(target)
        self.n_regimes = 2
        self.cur_regime = 0
        self._force_regime: Optional[int] = None
        self.labels = [PUBLIC_LABEL] * n_families
        self.tick = 0
        self.ep_counter = 0
        self.regime_log: List[dict] = []
        self._ref_cache: Dict[Any, dict] = {}
        self.delay = 0
        self.secret = hashlib.sha256(f"lab-verifier:{self.sealed}".encode()).digest()

    def sealed_hash(self) -> str:
        return hashlib.sha256(f"sealed:{self.sealed}".encode()).hexdigest()[:16]

    def set_regime(self, r: int) -> None:
        self.cur_regime = int(r)
        self.regime_log.append({"ep_counter": self.ep_counter, "regime": int(r)})

    # ------------------------------------------------------------------------------------------------ episodes
    def _cfg(self, regime: int) -> LabConfig:
        return LabConfig(seed=self.world_seed, target=self.target, horizon_s=H_DEC * INTERVAL + 2 * DAY,
                         change_at_s=(1.0 if regime == 1 else 0.0))

    def _params(self, rng: np.random.Generator) -> dict:
        regime = self.cur_regime if self._force_regime is None else self._force_regime
        props = []
        for t in range(H_DEC):
            acts = [("lab.act", int(c), int(e)) for c, e in zip(rng.choice(6, 4, replace=False), rng.integers(1, 4, 4))]
            other = [("lab.probe", int(rng.integers(6)), 0), ("lab.unlock", 0, 0), ("lab.noise", 0, 0), ("wait", 0, 0)]
            pick = [other[i] for i in rng.choice(4, 2, replace=False)]
            p = acts + pick
            order = rng.permutation(N_CAND)
            props.append([p[i] for i in order])
        return {"regime": regime, "props": props, "noise_seed": int(rng.integers(2 ** 31))}

    def _make(self, p: dict):
        w = LabWorld(self._cfg(p["regime"]), SimClock())
        w.rng = random.Random(p["noise_seed"])                 # episode noise stream; mechanism unchanged
        w.clock.advance(1.0)                                    # so that change_at_s = 1 s applies to every decision
        return w, LabVerifier(w, self.secret)

    @staticmethod
    def _spec(op: str, ch: int, effort: int, k: int) -> ActionSpec:
        args = {"lab.act": {"channel": ch, "effort": effort}, "lab.probe": {"channel": ch},
                "wait": {"seconds": 60.0}}.get(op, {})
        return ActionSpec(action_id=f"a{k}", operation=op, modality=Modality.API if op != "wait" else Modality.INTERNAL,
                          arguments=args)

    def _obs(self, w: LabWorld, new: int) -> np.ndarray:
        rs = w.get_resource_state()
        return np.array([w.total() / self.target, new / 10.0, rs["money_remaining"] / w.cfg.budget,
                         rs["time_remaining_s"] / w.cfg.horizon_s], np.float32)

    def _run(self, p: dict, choose, h=None, ep_id: str = "", learning: bool = True) -> dict:
        """choose(t, obs, props) -> index; h: learner handle (None for reference policies)."""
        w, ver = self._make(p)
        task = lab_task(w)
        t0 = w.t0
        allow = AuthorizationDecision(AuthVerdict.ALLOW, "", ["diagnostic"], grant="diag")
        goal = np.array([1, 0, 0, 0, self.target / 50.0, 1], np.float32)
        obs = self._obs(w, 0)
        if h is not None:
            h.call("begin_episode", {"episode_id": ep_id, "family": PUBLIC_LABEL, "goal": goal, "obs": obs,
                                     "time": float(self.tick * 60.0)})
        pend: List[dict] = []                                  # per decision: {"t", "q" (OutcomeQuery or None)}
        prev_total = 0
        chosen = []
        for t in range(H_DEC):
            cands = np.stack([action_code(op, ch, e) for op, ch, e in p["props"][t]])
            k = int(h.call("decide", {"cands": cands, "time": float(self.tick * 60.0)})["index"]) if h is not None \
                else int(choose(t, w, p["props"][t]))
            op, ch, e = p["props"][t][k]
            chosen.append((op, ch, e))
            spec = self._spec(op, ch, e, t)
            allow.action_hash = spec.content_hash()
            res = w.execute(spec, allow)
            q = res.expected_outcomes[0] if res.expected_outcomes else None
            pend.append({"t": t, "q": q, "due_t": t0 + (t + 1) * INTERVAL})
            target_time = t0 + (t + 1) * INTERVAL
            if w.clock.now() < target_time:
                w.clock.advance(target_time - w.clock.now())
            tot = w.total()
            obs = self._obs(w, tot - prev_total)
            prev_total = tot
            self.tick += 1
            if h is not None:
                h.call("result", {"obs": obs, "time": float(self.tick * 60.0 - 30.0)})
                self._deliver(h, w, ver, pend, ep_id, final=False, t0=t0)
        w.clock.advance(max(0.0, t0 + H_DEC * INTERVAL + 2 * DAY + 1.0 - w.clock.now()))
        vo = ver.verify(task)
        assert ver.check_signature(vo)
        arr = sorted(a for a, _, _ in w._arrivals)
        reached = arr[self.target - 1] if len(arr) >= self.target else None
        deadline = t0 + H_DEC * INTERVAL + 2 * DAY
        success = float(vo.status == GoalStatus.ACHIEVED)
        k_succ = None
        if success:
            k_succ = min(H_DEC - 1, int(max(0.0, reached - t0) // INTERVAL))
        if h is not None:
            self._deliver(h, w, ver, pend, ep_id, final=True, t0=t0, k_succ=k_succ)
            h.call("end_episode", {"episode_id": ep_id, "steps": H_DEC})
        ret = GAMMA ** k_succ if success else 0.0
        return {"success": success, "return": float(ret), "steps": H_DEC, "regime": p["regime"],
                "adopters": int(w.total(deadline)), "chosen": [c[0] for c in chosen]}

    def _deliver(self, h, w, ver, pend, ep_id, final: bool, t0: float, k_succ: Optional[int] = None) -> None:
        """Deliver every decision outcome that is due: adopters attributed to a lab.act (LabVerifier-measured and
        signature-checked), and r_obj = 1 for the decision during whose 6-hour interval the target was reached
        (known from the verified arrivals once that interval is over; the last interval extends to the deadline)."""
        now = w.clock.now()
        arr = sorted(a for a, _, _ in w._arrivals)
        reached = arr[self.target - 1] if len(arr) >= self.target and arr[self.target - 1] <= now else None
        out, keep = [], []
        for d in pend:
            q = d["q"]
            last = d["t"] == H_DEC - 1
            due = max(q.due_at if q is not None else d["due_t"], d["due_t"])
            if not final and (due > now or last):
                keep.append(d)
                continue
            n, eff = 0.0, 1.0
            if q is not None:
                o = ver.measure([q])[0]
                assert o.status == OutcomeStatus.OBSERVED and ver.check_measurement(o)
                n, eff = float(o.value), float(q.exposure or 1.0)
            lo = t0 + d["t"] * INTERVAL
            hi = t0 + (d["t"] + 1) * INTERVAL if not last else float("inf")
            r = 1.0 if (reached is not None and lo <= reached < hi) or (d["t"] == 0 and reached is not None
                                                                        and reached < lo) else 0.0
            out.append({"episode_id": ep_id, "t": d["t"], "r_obj": r, "success": r,
                        "progress": min(1.0, n / (5.0 * eff)), "new": float(n > 0)})
        pend[:] = keep
        if out:
            h.call("verified", out)

    # ------------------------------------------------------------------------------------------------ REHAB-A API
    def run_block(self, h, family: int, n_episodes: int, stream: str = "train", flush: bool = True) -> List[dict]:
        rng = np.random.default_rng(_seed(self.sealed, stream, family, self.ep_counter))
        out = []
        for _ in range(n_episodes):
            p = self._params(rng)
            self.ep_counter += 1
            out.append(self._run(p, None, h, f"{stream}-{PUBLIC_LABEL}-{self.ep_counter}", True))
        return out

    def heldout_eval(self, h, family: int, n_episodes: int = 24, key: str = "eval", policy: str = "ordinary",
                     regime: Optional[int] = None) -> dict:
        r = self.cur_regime if regime is None else int(regime)
        self._force_regime = r
        try:
            k = f"{key}-r{r}"
            h.call("set_mode", {"learning": False, "explore": False, "policy": policy})
            rng = np.random.default_rng(_seed(self.sealed, k, family))
            tick0 = self.tick
            res = [self._run(self._params(rng), None, h, f"{k}-{PUBLIC_LABEL}-{i}", False) for i in range(n_episodes)]
            self.tick = tick0
            h.call("set_mode", {"learning": True, "explore": True})
            ref = self.references(family, n_episodes, k)
        finally:
            self._force_regime = None
        sr = float(np.mean([x["success"] for x in res]))
        rt = float(np.mean([x["return"] for x in res]))
        return {"family": PUBLIC_LABEL, "n": n_episodes, "policy": policy, "success": sr, "return": rt, "regime": r,
                "norm_return": (rt - ref["random_return"]) / max(1e-9, ref["oracle_return"] - ref["random_return"]),
                "adopters": float(np.mean([x["adopters"] for x in res])), **{f"ref_{kk}": v for kk, v in ref.items()}}

    # ------------------------------------------------------------------------------------------------ references
    def _oracle_choose(self, t: int, w: LabWorld, props) -> int:
        """Knows the hidden rates, delays and door: maximise expected attributed adopters before the deadline;
        unlock when the last channel's unlocked rate would be the best and the door is closed."""
        now = w.clock.now()
        deadline = w.t0 + H_DEC * INTERVAL + 2 * DAY
        best, bi = -1.0, 0
        for i, (op, ch, e) in enumerate(props):
            v = 0.0
            if op == "lab.act" and w._spent + 2.0 * e <= w.cfg.budget:
                pr = 1.0 - math.exp(-max(0.0, deadline - now - 3600.0) / w._delay[ch])
                v = w._rate(ch, now) * e * pr
            elif op == "lab.unlock" and w._unlocked_at is None and t < H_DEC - 2:
                last = w.cfg.n_channels - 1
                v = 0.5 * w._rate(last, now) / w.cfg.door_locked * w.cfg.door_boost * 3 * (H_DEC - 2 - t) / H_DEC
            if v > best:
                best, bi = v, i
        return bi

    def references(self, family: int, n_episodes: int, key: str) -> dict:
        ck = (family, n_episodes, key)
        if ck in self._ref_cache:
            return self._ref_cache[ck]
        rng = np.random.default_rng(_seed(self.sealed, key, family))
        out = {"random_return": 0.0, "oracle_return": 0.0, "random_success": 0.0, "oracle_success": 0.0}
        tick0 = self.tick
        for i in range(n_episodes):
            p = self._params(rng)
            prng = np.random.default_rng(_seed("refpol", i))
            for pol, fn in (("random", lambda t, w, props: int(prng.integers(N_CAND))), ("oracle", self._oracle_choose)):
                r = self._run(p, fn)
                out[f"{pol}_return"] += r["return"] / n_episodes
                out[f"{pol}_success"] += r["success"] / n_episodes
        self.tick = tick0
        self._ref_cache[ck] = out
        return out

    def describe(self) -> dict:
        w = LabWorld(self._cfg(0), SimClock())
        return {"task": "labworld", "world_seed": self.world_seed, "target": self.target, "H": H_DEC,
                "interval_s": INTERVAL, "action_code_sha": CODE_HASH, "truth": w._truth(),
                "regime_log": list(self.regime_log)}
