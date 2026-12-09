"""Evaluator-side counterfactual branching of a Mode B universe (docs/UNIVERSE_MODE_B.md section 8).

    ev = Evaluator(universe_dir)                    # opens the main line READ-ONLY; writes only under <dir>/branches
    ev.checkpoints()                                # main-line joint checkpoints [{tick, state_sha, learner_sha}]
    rep = ev.branch(sha, "b1", horizon=128, policy="recorded" | "frozen" | "wait",
                    intervention={"kind": "removal", "mode": "unbond", "artifact_id": 7})   # or "cells": [[y, x]]
    rep = ev.compare(sha, intervention, horizon=128, policy="frozen")   # factual vs counterfactual, lockstep
    rep = ev.probe(sha, intervention, horizon=128, policy="recorded")   # artifacts.probe.probe_with_controls

Branches are new runs of a separate kernel store (<dir>/branches) whose manifests name the parent universe, run,
checkpoint sha / tick and the intervention, so every branch is itself replayable and verifiable. Nothing here writes,
locks or appends to the main line (<dir>/store, telemetry, state file), and nothing here is visible to a learner of the
main line. Branch rollouts are evaluation transitions, never experience.

Policies:
* "recorded": open loop on the main line's logged packed actions (actions and utterances) for the same ticks; a null
  branch then reproduces the main line exactly;
* "frozen": closed loop with the minds restored from the checkpoint's learner section (evaluation mode: never
  updated) acting on the branch's own observations, with the main line's per-tick acting seeds; a null branch
  reproduces the main line until the main line's next learner update;
* "wait": every agent WAITs, silent.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..artifacts.backends import ref_backend
from ..artifacts.probe import _diverged as probe_divergence     # O1-O6 observables of the removal probe (reused)
from ..artifacts.probe import probe_with_controls, removal
from ..artifacts.tracker import TrackerState, footprint
from ..env.public import public_params
from ..kernel import canon
from ..kernel.store import RunStore
from .codec import ActionCodec, make_step
from .population import Population
from .runner import MAIN, acting_seed, transition_flags, unpack_blob, world_observation
from .spec import UniverseSpec

POLICIES = ("recorded", "frozen", "wait")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,80}$")
I64 = np.int64


class FrozenPolicy:
    """A closed-loop policy of the minds restored from a checkpoint, in evaluation mode (never updated). Tracks the
    episode-start flags from consecutive states (done = died or born, as the main line). Calls: policy(state) ->
    (actions, utter) for the tick of `state`."""

    def __init__(self, spec: UniverseSpec, cfg, params, sections: dict):
        self.spec, self.cfg, self.params = spec, cfg, params
        self.pp = public_params(params)
        self.pop = Population(cfg, spec.slots, spec.learner_seed, hp=spec.ppo_hparams(), frozen=True)
        self.pop.load(sections["learner"])
        self.first = np.asarray(json.loads(sections["harness"].decode())["first"], bool)
        self.knowledge0 = self.pop.knowledge_bytes()
        self.prev = None

    def __call__(self, state):
        if self.prev is not None:
            valid = np.asarray(self.prev["agent_alive"]) > 0
            alive = np.asarray(state["agent_alive"]) > 0
            self.first = (valid & ~alive) | (~valid & alive)
        self.prev = state
        obs = world_observation(self.cfg, self.params, state, self.pp)
        a, u = self.pop.act(obs, self.first, acting_seed(self.spec.learner_seed, int(state["tick"])))
        return a, (u if u.shape[-1] else None)

    def knowledge_unchanged(self) -> bool:
        return self.pop.knowledge_bytes() == self.knowledge0


class Evaluator:
    def __init__(self, universe_dir):
        self.root = Path(universe_dir)
        doc = json.loads((self.root / "universe.json").read_text())
        self.spec = UniverseSpec.from_json(json.dumps(doc["spec"]))
        self.universe_id = f"persist-{self.spec.sha256()[:12]}"
        self.main = RunStore(self.root / "store", MAIN)          # read-only use: no write method is ever called
        self.cfg, self.params = self.main.cfg, self.main.params
        self.codec = ActionCodec(self.cfg)
        self.step_fn = make_step(self.cfg, self.spec.backend)
        self.backend = ref_backend(self.cfg, self.params)          # removal modes and probe controls
        self.branch_root = self.root / "branches"

    # ------------------------------------------------------------------ reading the main line
    def checkpoints(self) -> list[dict]:
        self.main._reset_cache()
        return self.main.lineage_checkpoints()

    def load(self, sha: str) -> dict:
        return self.main.load(sha)

    def sections(self, sha: str) -> dict | None:
        """The checkpoint's harness blob sections (learner / harness / evaluator), or None if pruned / absent."""
        rec = self.main.checkpoint_by_sha(sha)
        if not rec.get("learner_sha"):
            return None
        p = self.main.blob_path(rec["learner_sha"], ".lrn")
        if not p.exists():
            return None
        return unpack_blob(self.main.load_learner(rec["learner_sha"]))

    def tracker_state(self, sha: str) -> TrackerState | None:
        sec = self.sections(sha)
        if sec is None:
            return None
        data = sec["evaluator"]
        n = int.from_bytes(data[:8], "little")
        off = 8 + n + 8 * int(np.prod(self.load(sha)["cell_matter"].shape))
        return TrackerState.from_bytes(data[off:]) if len(data) > off else None

    def footprint(self, sha: str, intervention: dict) -> np.ndarray:
        H, W = self.cfg.height, self.cfg.width
        if "artifact_id" in intervention:
            ts = self.tracker_state(sha)
            if ts is None:
                raise ValueError("no tracker state at this checkpoint (pruned learner blob or a v1 world)")
            F = footprint(ts, int(intervention["artifact_id"]))
            if not F.any():
                raise ValueError(f"artifact {intervention['artifact_id']} does not exist at this checkpoint")
            return F
        F = np.zeros((H, W), bool)
        for y, x in intervention.get("cells", []):
            F[int(y), int(x)] = True
        return F

    def _intervene(self, sha: str, state: dict, intervention: dict | None):
        if not intervention:
            return state, None, None
        if intervention.get("kind", "removal") != "removal":
            raise ValueError("supported interventions: removal (artifacts.probe modes)")
        F = self.footprint(sha, intervention)
        s, sink = removal(self.backend, state, F, intervention.get("mode", "unbond"))
        return s, sink, F

    def _policy(self, sha: str, policy: str, t0: int, horizon: int):
        if policy == "recorded":
            seq = self.main.actions(t0, t0 + int(horizon))
            return lambda k, state: seq[k], None
        if policy == "frozen":
            sec = self.sections(sha)
            if sec is None:
                raise ValueError("the checkpoint's learner blob is pruned or absent: no frozen branch from it")
            fp = FrozenPolicy(self.spec, self.cfg, self.params, sec)

            def act(k, state):
                a, u = fp(state)
                return self.codec.encode(a, u)
            return act, fp
        if policy == "wait":
            z = np.zeros(self.cfg.n_agents, np.int32)
            return lambda k, state: z, None
        raise ValueError(f"policy must be one of {POLICIES}")

    # ------------------------------------------------------------------ branches
    def _open_branch(self, name: str, sha: str, t0: int, start_state: dict, meta: dict, trace_level: int) -> RunStore:
        if not _NAME.match(name):
            raise ValueError(f"invalid branch name {name!r}")
        st = RunStore(self.branch_root, name)
        if st.exists():
            raise FileExistsError(f"branch {name} already exists")
        man = self.main.manifest
        parent = {"universe": self.universe_id, "run": MAIN, "sha": sha, "tick": int(t0),
                  "main_history_digest_at_open": self.main.history_digest}
        st.init(self.cfg, int(man["seed"]), self.params, dict(meta, branch_of=parent), trace_level=trace_level)
        st.checkpoint(start_state)
        return st

    def branch(self, sha: str, name: str, *, horizon: int, policy: str = "recorded", intervention: dict | None = None,
               trace_level: int = 2, chunk: int = 256) -> dict:
        """One branch from checkpoint `sha` (optionally intervened), recorded as run `name` of the branch store."""
        rep = self._run_lockstep(sha, [(name, intervention)], horizon=horizon, policy=policy,
                                 trace_level=trace_level, chunk=chunk)
        return rep["branches"][name]

    def compare(self, sha: str, intervention: dict, *, horizon: int, policy: str = "recorded", name: str | None = None,
                trace_level: int = 2, chunk: int = 256) -> dict:
        """Factual (no intervention) and counterfactual branch in lockstep from `sha`; first divergence tick per
        observable group (artifacts.probe O1-O6), outcome totals and the probe sink."""
        name = name or f"cmp-t{int(self.main.checkpoint_by_sha(sha)['tick'])}"
        rep = self._run_lockstep(sha, [(f"{name}-factual", None), (f"{name}-counterfactual", intervention)],
                                 horizon=horizon, policy=policy, trace_level=trace_level, chunk=chunk)
        fa, cf = rep["branches"][f"{name}-factual"], rep["branches"][f"{name}-counterfactual"]
        effects = {k: (np.asarray(fa["totals"][k], I64) - np.asarray(cf["totals"][k], I64)).tolist()
                   for k in fa["totals"]}
        return {"policy": policy, "horizon": int(horizon), "t0": rep["t0"], "intervention": intervention,
                "first_divergence": rep["first_divergence"],
                "first_divergence_tick": {k: (None if v is None else rep["t0"] + v)
                                          for k, v in rep["first_divergence"].items()},
                "factual": fa, "counterfactual": cf, "effects_factual_minus_counterfactual": effects,
                "evaluation_transitions": fa["evaluation_transitions"] + cf["evaluation_transitions"]}

    def _run_lockstep(self, sha, branches, *, horizon, policy, trace_level, chunk) -> dict:
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if trace_level not in (0, 1, 2):
            raise ValueError("branch trace levels: 0, 1, 2")
        state0 = self.load(sha)
        t0 = int(state0["tick"])
        H = int(horizon)
        runs = []
        try:
            for name, intervention in branches:
                s, sink, F = self._intervene(sha, state0, intervention)
                act, fp = self._policy(sha, policy, t0, H)
                meta = {"policy": policy, "intervention": intervention, "probe_sink": sink, "horizon": H,
                        "evaluator_side": True}
                st = self._open_branch(name, sha, t0, s, meta, trace_level)
                R = int(np.shape(self.params["rx_reactants"])[0])
                runs.append({"name": name, "store": st, "state": s, "act": act, "frozen": fp, "F": F, "sink": sink,
                             "buf_a": [], "buf_e": [], "tick0": t0, "eval": 0,
                             "totals": {"reactions_per_law": np.zeros(R, I64),
                                        "births": np.zeros(self.cfg.n_agents, I64),
                                        "deaths": np.zeros(self.cfg.n_agents, I64),
                                        "alive_ticks": np.zeros(self.cfg.n_agents, I64)},
                             "series": {"alive": [], "agent_energy_total": []}})
            outside = np.ones((self.cfg.height, self.cfg.width), bool)
            for r in runs:
                if r["F"] is not None:
                    outside &= ~r["F"]
                for d in (r["sink"] or {}).get("dump_cells", ()):
                    outside[tuple(d)] = False
            first_div: dict = {}
            for k in range(H):
                evs = []
                for r in runs:
                    packed = np.asarray(r["act"](k, r["state"]), np.int32)
                    s1, ev = self.step_fn(self.cfg, self.params, r["state"], packed)
                    valid, _done, born, died = transition_flags(r["state"], s1, ev)
                    tt = r["totals"]
                    tt["reactions_per_law"] += np.asarray(ev["rx_cell_count"], I64) + np.asarray(ev["rx_agent_count"],
                                                                                                I64)
                    tt["births"] += born
                    tt["deaths"] += died
                    tt["alive_ticks"] += valid
                    r["eval"] += int(valid.sum())
                    r["series"]["alive"].append(int((np.asarray(s1["agent_alive"]) > 0).sum()))
                    r["series"]["agent_energy_total"].append(int(np.asarray(s1["agent_energy"]).astype(I64).sum()))
                    r["buf_a"].append(packed)
                    r["buf_e"].append(ev)
                    r["state"] = s1
                    evs.append(ev)
                    if len(r["buf_a"]) == chunk or k == H - 1:
                        r["store"].append(r["tick0"], np.stack(r["buf_a"]), r["buf_e"],
                                          end_state_hash=canon.state_hash(s1, self.cfg), trace_level=trace_level)
                        r["tick0"] += len(r["buf_a"])
                        r["buf_a"], r["buf_e"] = [], []
                if len(runs) == 2:
                    for o, flag in probe_divergence(runs[0]["state"], runs[1]["state"], evs[0], evs[1],
                                                    outside).items():
                        if flag and first_div.get(o) is None:
                            first_div[o] = k + 1
                        first_div.setdefault(o, None)
            out = {}
            for r in runs:
                sha_end = r["store"].checkpoint(r["state"])
                out[r["name"]] = {
                    "run_id": r["name"], "store": str(self.branch_root), "t0": t0, "horizon": H, "policy": policy,
                    "final_sha": sha_end, "final_tick": int(r["state"]["tick"]),
                    "evaluation_transitions": r["eval"], "probe_sink": r["sink"],
                    "frozen_knowledge_unchanged": None if r["frozen"] is None else r["frozen"].knowledge_unchanged(),
                    "totals": {k: v.tolist() for k, v in r["totals"].items()},
                    "final": {"agent_energy": np.asarray(r["state"]["agent_energy"]).astype(I64).tolist(),
                              "agent_alive": np.asarray(r["state"]["agent_alive"]).astype(int).tolist()},
                    "series": r["series"]}
        finally:
            for r in runs:
                r["store"].close()
        return {"t0": t0, "branches": out, "first_divergence": first_div}

    def verify_branch(self, name: str) -> dict:
        """Replay and verify a recorded branch (decoding its packed actions)."""
        with RunStore(self.branch_root, name) as st:
            first = st.lineage_checkpoints()[0]
            st.replay(first["state_sha"], st.head_tick, step_fn=self.step_fn)
            return dict(st.last_replay)

    # ------------------------------------------------------------------ removal probe with controls
    def probe(self, sha: str, intervention: dict, *, horizon: int, policy: str = "recorded", placebo=None) -> dict:
        """artifacts.probe.probe_with_controls at checkpoint `sha` (null and placebo controls, structured verdict) with
        the declared policy. Evaluator-side, in memory only (nothing is written)."""
        state0 = self.load(sha)
        t0 = int(state0["tick"])
        F = self.footprint(sha, intervention)
        mode = intervention.get("mode", "unbond")
        if policy == "recorded":
            seq = self.main.actions(t0, t0 + int(horizon))

            def factory():
                it = iter(range(int(horizon)))

                def pol(state):
                    a, u = self.codec.decode(seq[next(it)])
                    return a, u
                return pol
        elif policy == "frozen":
            sec = self.sections(sha)
            if sec is None:
                raise ValueError("the checkpoint's learner blob is pruned or absent")
            factory = lambda: FrozenPolicy(self.spec, self.cfg, self.params, sec)   # noqa: E731
        else:
            raise ValueError("probe policies: recorded, frozen")
        rep = probe_with_controls(self.backend, state0, F, None, int(horizon), mode, placebo=placebo,
                                  policy_factory=factory)
        rep["policy"] = policy
        rep["policy_note"] = ("'closed_loop' in the nested reports is artifacts.probe's label for any policy factory; "
                              "here the policy is " + policy)
        rep["t0"] = t0
        return rep


__all__ = ["Evaluator", "FrozenPolicy", "POLICIES"]
