"""cam_live.lcl_agent — the agent's side of LCL (``predict.lcl``): what it does at each step of the decision cycle.

* build: heads registered before any checkpoint load; provider ``lcl`` registered with the continual learner.
* ``begin_objective``: the objective joins the trajectories LCL replays; an active intention ends.
* ``choose_intention`` (in ``propose``, before the proposer's digest is built): CAM's intention head scores its
  repertoire of verified-outcome goals not yet achieved in this objective; an intention is sampled (bounded
  probing until its own evidence earns authority), held, and given to the backbone as a data line of the digest.
* ``score`` (in ``evaluate``): Q(a | O), Q(a | u) for the repertoire, the verified head - per candidate (extras).
* ``select`` (rule ``lcl``): the base rule's distribution (``calibrated_residual``) tilted by the learned utility;
  modes ordinary / probe / experiment / recovery with the exact marginal behaviour probability logged. The
  experimental policy mixes in q_div (2026-12-01): uniform over the offered operations, tilted by exploratory value,
  independent of the backbone's prior; its share and the experiment rate grow with the need to explore.
* ``offer_ranking`` (in ``propose``): once the ordinary test has given LCL authority, its learned values tilt the
  trainable policy's ranking of the candidate pool (which candidates are offered); without authority nothing changes.
* ``after_learn`` (in ``learn``): matured decisions update the policy-specific evidence; per-decision LCL steps.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .predict.lcl import (LCLConfig, LCLLoss, LCLState, attach_lcl_heads, diverse_dist, experiment_dist,
                          information_novelty, lcl_policies, plan_advantage, read_trajectory, score_candidates,
                          support_weights, tilt)

RULE_LCL = "lcl"


def action_key(a: Any) -> str:
    import json
    return f"{a.operation}:{json.dumps(a.arguments or {}, sort_keys=True, default=str)}"


class LCLController:
    def __init__(self, agent: Any, cfg: Any):
        self.a = agent
        self.c = LCLConfig.from_cfg(cfg)
        self.heads = attach_lcl_heads(agent.model, self.c, int(cfg.seed))
        self.state = LCLState(self.c, int(cfg.seed))
        self.objectives: List[str] = []
        self.provider = LCLLoss(self.heads, self.c, self._trajectories, seed=int(cfg.seed),
                                goal_fn=self._train_goal)
        self.cur: Dict[str, Any] = {}
        self.open_now: List[str] = []           # repertoire outcomes not yet achieved in this objective
        self.updates = 0

    # ------------------------------------------------------------------------------------------------ data
    #: newest records of one objective that LCL reads (a long live objective is not re-read in full every step)
    MAX_RECORDS = 600
    #: decisions awaiting their consequences (evidence); live outcomes mature after up to 24 h
    MAX_PENDING = 4096

    def _is_read(self, op: str) -> bool:
        if op == "wait" or op.startswith("internal."):
            return True
        meta = getattr(self.a, "tool_meta", None) or {}
        se = (meta.get(op) or ("", ""))[1]
        return se in ("none", "external_read")

    def _read_bias(self, p: torch.Tensor, ops: Sequence[str]) -> torch.Tensor:
        """Evaluation condition ``base_read_bias`` (an information-preferring base proposer); identity at 1."""
        b = float(getattr(self.c, "base_read_bias", 1.0) or 1.0)
        if b == 1.0 or not len(ops):
            return p
        w = torch.tensor([b if self._is_read(o) else 1.0 for o in ops], dtype=p.dtype)
        q = p * w
        s = q.sum()
        return q / s if float(s) > 0 else p

    def _goal(self) -> str:
        """The goal LCL's values and intentions are evaluated for: the objective, under CAM's current strategy when
        the multiscale strategic level is on (``ms_agent.MSController.goal``)."""
        ms = getattr(self.a, "ms", None)
        return ms.goal() if ms is not None else self.a._goal_text()

    def _sync_objective(self) -> None:
        """The current objective is always one of LCL's objectives. ``begin_objective`` runs only when the agent
        switches objectives; a lifetime continued into a new run on the same objective id (the live deployment)
        restores the task without a switch while the lifetime carry empties ``objectives`` - LCL then sampled
        nothing and matured no evidence (found in discord-100-live-20261130T185222Z)."""
        t = self.a.task
        oid = getattr(t, "objective_id", "") if t is not None else ""
        if oid and oid not in self.objectives:
            self.objectives.append(oid)
            self.objectives = self.objectives[-4 * self.c.max_objectives:]

    def _trajectories(self) -> List[Tuple[str, List[Any]]]:
        self._sync_objective()
        key = (self.a.n_decisions, len(self.objectives))
        if getattr(self, "_traj_cache", (None, None))[0] == key:
            return self._traj_cache[1]
        out = []
        for oid in self.objectives[-self.c.max_objectives:]:
            try:
                recs = [r for r in self.a.store.trajectory(oid) if r.decision is not None][-self.MAX_RECORDS:]
            except Exception:  # noqa: BLE001
                recs = []
            if recs:
                out.append((oid, recs))
        self._traj_cache = (key, out)
        return out

    def _train_goal(self, rec: Any, rng: Any) -> str:
        ms = getattr(self.a, "ms", None)
        return ms.goal_for_record(rec, rng) if ms is not None else rec.goal_text

    def _current_steps(self) -> List[Any]:
        t = self.a.task
        if t is None:
            return []
        recs = [r for r in self.a.store.trajectory(t.objective_id)
                if r.decision is not None and r.result is not None][-self.MAX_RECORDS:]
        return list(zip(recs, read_trajectory(recs)))

    def begin_objective(self, task: Any) -> None:
        oid = getattr(task, "objective_id", "")
        if oid and oid not in self.objectives:
            self.objectives.append(oid)
            self.objectives = self.objectives[-4 * self.c.max_objectives:]
        if self.state.intention:
            self.state.end_intention(0.0)
        self.a.set_digest_block("intention", None)
        self._last_explore = None                         # the exploratory focus belongs to the objective it was in

    # ------------------------------------------------------------------------------------------------ intention
    def choose_intention(self, items: Sequence[Any]) -> Optional[str]:
        c, st = self.c, self.state
        steps = self._current_steps()
        achieved = {u for _, s in steps for u in s.achieved}
        # exact actions whose verified change already happened in this objective (evidence for the support weights)
        self.done_keys = {action_key(r.decision.chosen) for r, s in steps if s.new}
        # the repertoire: verifiable outcomes CAM achieved or attempted (an attempted one is a possible intention;
        # its usefulness and how to achieve it are learned only from verified answers)
        st.add_outcomes([u for _, s in steps for u in list(s.achieved) + list(s.asked)])
        self.open_now = [u for u in st.repertoire if u not in achieved]
        it = st.intention
        n = len(steps)
        if it is not None:
            prog = sum(s.r_obj for _, s in steps[int(it.get("start", 0)):])
            done = it.get("u") in achieved
            if done or n - int(it.get("start", 0)) >= c.intent_commit:
                x = st.end_intention(prog)
                st.counts["intentions_ended"] = st.counts.get("intentions_ended", 0) + 1
                st.log.append({"intention_end": it.get("u"), "progress": prog, "achieved": done, "x": x})
                it = None
        if it is None and c.intent and self.open_now and self.a.task is not None:
            opts = list(self.open_now)
            transition, _, depth = self._components()
            last = list(getattr(self, "last_cands", []) or [])
            plan_on = transition is not None and bool(last) and c.plan_intent > 0
            with torch.no_grad():                 # imagination: the latest candidate set stands in for what is on offer
                sc = score_candidates(self.a.model, self.heads, items, self._goal(),
                                      last if plan_on else [self._null_action()], opts,
                                      transition=transition if plan_on else None, plan_depth=depth if plan_on else 0,
                                      feas=getattr(self, "last_feas", None) if plan_on else None, gamma=c.gamma)
            I = sc["intent"].mean(-1).float().cpu()                                     # [U]
            pv = None
            if "plan" in sc and "intent_first" in sc:   # prefer intentions whose pursuit opens better imagined futures
                fl = torch.tensor([bool(x) for x in (getattr(self, "last_feas", None) or [True] * len(last))])
                A = plan_advantage(sc["plan"].float().cpu(), sc["q_obj"].float().cpu().mean(-1), fl, c.gamma)
                pv = A[sc["intent_first"].cpu()]
                I = I + c.plan_intent * st.level("plan") * st.reliab * (pv - pv.mean())
            sig = max(st.sigma(), 1e-3)
            q_full = torch.softmax(c.intent_beta * (I - I.max()) / sig, -1).tolist() + [0.0]
            lam = st.intent_lambda()
            q_exec = [lam * q for q in q_full[:-1]] + [1.0 - lam]
            k = int(torch.multinomial(torch.tensor(q_exec), 1, generator=torch.Generator().manual_seed(
                st.rng.randrange(1 << 30))))
            u = opts[k] if k < len(opts) else None
            st.intention = {"u": u, "k": k, "q_full": q_full, "q_exec": q_exec, "start": n, "options": opts,
                            "values": I.tolist(), "lam": lam,
                            "plan_values": None if pv is None else [round(float(v), 4) for v in pv]}
            st.counts["intentions"] = st.counts.get("intentions", 0) + 1
            if u is not None:
                st.counts["intentions_set"] = st.counts.get("intentions_set", 0) + 1
        u = (st.intention or {}).get("u")
        if c.digest and u:
            val = (st.intention or {}).get("values", [])
            kk = (st.intention or {}).get("k", 0)
            v = val[kk] if kk < len(val) else float("nan")
            self.a.set_digest_block("intention", (
                f"CAM's current intention, chosen by its learned values: achieve the verified outcome \"{u}\" "
                f"(learned usefulness for the objective {v:.2f}; intention authority {st.level('intention'):.2f})."),
                400)
        else:
            self.a.set_digest_block("intention", None)
        return u

    def _null_action(self) -> Any:
        from .contracts import ActionSpec
        return ActionSpec(action_id="lcl-null", operation="wait", arguments={})

    # ------------------------------------------------------------------------------------------------ scoring
    def score(self, items: Sequence[Any], evals: Sequence[Any]) -> None:
        c = self.c
        cands = [e.action for e in evals]
        opts = list(self.open_now)
        feas = [bool(e.feasible) for e in evals]
        transition, policy, depth = self._components()
        sc = score_candidates(self.a.model, self.heads, items, self._goal(), cands, opts, policy=policy,
                              transition=transition, plan_depth=depth, feas=feas, gamma=c.gamma)
        self.last_cands, self.last_feas = list(cands), feas
        qo, rep, um, ver, pv, U = self._utility(sc, opts)
        u = (self.state.intention or {}).get("u")
        m = self.state.rng.randrange(um.shape[-1])
        # planning advantage: the change in what remains possible that the transition model foresees (lcl.plan_advantage)
        A_plan = plan_std = pol = None
        if "plan" in sc:
            pl = sc["plan"].float().cpu()                                               # [N, M_transition]
            A_plan = plan_advantage(pl, qo.mean(-1), torch.tensor(feas), c.gamma)
            plan_std = pl.std(-1) if pl.shape[-1] > 1 else torch.zeros(len(evals))
        if "pol" in sc:
            pol = sc["pol"].float().cpu()
        self.cur = {"U": U, "U_sample": um[:, m] + c.w_ver * pv, "info": um.std(-1), "ver": ver, "pv": pv,
                    "q_obj": qo.mean(-1), "rep": rep.mean(-1), "n": len(evals), "intention": u,
                    "A_plan": A_plan, "pol": pol, "plan_depth": depth}
        for i, e in enumerate(evals):
            e.extras["lcl_U"] = float(U[i])
            e.extras["lcl_q_obj"] = float(qo[i].mean())
            e.extras["lcl_q_rep"] = float(rep[i].mean())
            e.extras["lcl_p_verified"] = float(pv[i])
            if A_plan is not None:
                e.extras["lcl_plan_adv"] = float(A_plan[i])
                e.extras["lcl_plan_std"] = float(plan_std[i])
            if pol is not None:
                e.extras["lcl_reward_policy"] = float(pol[i])

    def _utility(self, sc: Dict[str, torch.Tensor], opts: Sequence[str]) -> Tuple[torch.Tensor, ...]:
        """(Q(a | O) [N, M], repertoire value [N, M], member utilities [N, M], verified logit [N], P_verified [N],
        U [N]) from ``score_candidates``: U = mean_m (w_obj Q(a | O) + w_rep sum_u w(u) Q(a | u)) + w_ver P_verified."""
        c = self.c
        qo = sc["q_obj"].float().cpu()                                                  # [N, M]
        qr = sc["q_rep"].float().cpu()                                                  # [U, N, M]
        ver = sc["ver"].float().cpu()
        u = (self.state.intention or {}).get("u")
        if opts:
            w = torch.full((len(opts),), 1.0 / len(opts))
            if u in opts:
                w = 0.5 * w
                w[list(opts).index(u)] += 0.5
            rep = (w.view(-1, 1, 1) * qr).sum(0)                                         # [N, M]
        else:
            rep = torch.zeros_like(qo)
        um = c.w_obj * qo + c.w_rep * rep                                                # [N, M] member utilities
        pv = torch.sigmoid(ver)
        U = um.mean(-1) + c.w_ver * pv
        return qo, rep, um, ver, pv, U

    # ------------------------------------------------------------------------------------------------ offer
    def offer_ranking(self, items: Sequence[Any], pool: Sequence[Any], probs: torch.Tensor,
                      info: Dict[str, Any]) -> torch.Tensor:
        """The ranking of the candidate pool that decides which pool candidates the offer's policy-ranked slots take
        (``CamLiveAgent._offer``): the trainable policy's probabilities, tilted by LCL's learned utility with the
        ordinary policy's evidence-scaled authority alpha (as ``tilt``; the support constraint is applied when the
        offered set is selected from). alpha = 0 (no ordinary evidence): ``probs`` unchanged and nothing computed."""
        st, c = self.state, self.c
        if pool and probs is not None and float(getattr(c, "base_read_bias", 1.0) or 1.0) != 1.0:
            p0 = probs.double().clamp_min(0.0)
            if float(p0.sum()) > 0:
                probs = self._read_bias(p0 / p0.sum(), [x.operation for x in pool]).to(probs.dtype)
        ms = getattr(self.a, "ms", None)
        if ms is not None and pool and probs is not None:   # the strategy's actions are what its policy offers
            p0 = probs.double().clamp_min(0.0)
            if float(p0.sum()) > 0:
                probs = ms.focus_actions(p0 / p0.sum(), pool).to(probs.dtype)
                info["ms_focus"] = True
        alpha = float(st.alpha())
        if alpha <= 0 or not pool or probs is None:
            return probs
        opts = list(self.open_now)
        sc = score_candidates(self.a.model, self.heads, items, self._goal(), list(pool), opts)
        U = self._utility(sc, opts)[-1].double()
        done = getattr(self, "done_keys", set())
        sup = support_weights([None] * len(pool), c.support_lo_nats, c.support_hi_nats,
                              [action_key(a) in done for a in pool])
        pb = probs.double().clamp_min(1e-12)
        p = tilt(pb / pb.sum(), U, alpha, st.sigma(), torch.ones(len(pool), dtype=torch.bool), sup)
        k = min(8, len(pool))
        info.update(rule="lcl", alpha=round(alpha, 4), n=len(pool), top_before=[int(i) for i in torch.argsort(-pb)[:k]],
                    top_after=[int(i) for i in torch.argsort(-p)[:k]])
        return p

    # ------------------------------------------------------------------------------------------------ exploration
    def _akey(self, a: Any) -> str:
        fn = getattr(self.a, "approach_key", None)
        if callable(fn):
            return fn(a)
        from .predict.candidates import approach_key
        return approach_key(a)

    def _novelty(self, evals: Sequence[Any]) -> List[float]:
        """Expected information novelty of each candidate's result (``predict.lcl.information_novelty``; the agent's
        own per-approach record when it keeps one)."""
        a = self.a
        fn = getattr(a, "approach_novelty", None)
        hist = a._approach_history() if callable(getattr(a, "_approach_history", None)) else None
        out = []
        for e in evals:
            learned = (e.extras or {}).get("hcpc_novelty")
            if callable(fn):
                out.append(float(fn(e.action, learned=learned, history=hist)))
                continue
            key = self._akey(e.action)
            vals = [float(d["new_info"]) for d in (getattr(a, "objective_ops", None) or [])
                    if d.get("approach") == key and d.get("new_info") is not None]
            out.append(information_novelty(vals, 2.0, 0.5, learned))
        return out

    def _explore_values(self, evals: Sequence[Any], feas: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Exploratory value of each candidate in [0, 1]:

            E(a) = nu(a) x (1 + eps(a)) / 2 x f(a)

        nu: the expected share of new information in its result (``_novelty``; repeated unchanged observations drive
        it to 0, a learned new-content prediction stands in for an approach not executed yet); eps: epistemic
        uncertainty, the mean over the available signals - the disagreement of LCL's value ensemble and the
        predictor's information gain (VOI ``info_gain_nats``) - each min-max scaled over the feasible candidates (0.5
        when a signal does not discriminate); f: 1, but an external write explore_write, raised to consequence level x
        reliability x its predicted verified outcome when that is larger (no preference for outward or irreversible
        actions merely for novelty). One quantity for one purpose: the prior, LCL's utility and the experiment's own
        information term are not part of it."""
        c = self.c
        st = getattr(self, "state", None)
        n = len(evals)
        cur = getattr(self, "cur", None) or {}
        cur = cur if cur.get("n") == n else {}
        fm = [bool(x) for x in feas]
        nov = self._novelty(evals)
        sigs: List[List[float]] = []
        if cur.get("info") is not None:
            sigs.append([float(x) for x in cur["info"]])
        ig = [(e.extras or {}).get("info_gain_nats") for e in evals]
        if n and all(x is not None and math.isfinite(float(x)) for x in ig):
            sigs.append([float(x) for x in ig])
        eps = [0.5] * n
        if sigs:
            parts = []
            for sg in sigs:
                f_ = [x for x, f in zip(sg, fm) if f] or sg
                lo, hi = min(f_), max(f_)
                parts.append([min(1.0, max(0.0, (x - lo) / (hi - lo))) if hi - lo > 1e-9 else 0.5 for x in sg])
            eps = [sum(p[i] for p in parts) / len(parts) for i in range(n)]
        A = (st.level("consequence") * st.reliab) if st is not None else 0.0
        pv = cur.get("pv")
        meta = getattr(self.a, "tool_meta", None) or {}
        wf = []
        for i, e in enumerate(evals):
            se = (meta.get(e.action.operation) or ("", "external_write"))[1] or "external_write"
            if se == "external_write":
                learned = A * float(pv[i]) if pv is not None and i < len(pv) else 0.0
                wf.append(max(float(c.explore_write), learned))
            else:
                wf.append(1.0)
        E = torch.tensor([nov[i] * 0.5 * (1.0 + eps[i]) * wf[i] for i in range(n)], dtype=torch.float64)
        return E, {"novelty": [round(x, 4) for x in nov], "epistemic": [round(x, 4) for x in eps],
                   "write_factor": [round(x, 4) for x in wf], "value": [round(float(x), 4) for x in E],
                   "signals": len(sigs)}

    def _diverse(self, evals: Sequence[Any], feas: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """q_div over the offered candidates (``predict.lcl.diverse_dist``: operations as approach clusters, approaches
        within them) with the exploratory values of ``_explore_values``."""
        E, info = self._explore_values(evals, feas)
        groups = [e.action.operation for e in evals]
        keys = [self._akey(e.action) for e in evals]
        q = diverse_dist(groups, keys, E, feas, self.c.diverse_beta)
        ms = getattr(self.a, "ms", None)
        if ms is not None:                                    # exploration within the current strategy
            q = ms.focus(q, evals)
        info.update(n_clusters=len({g for g, f in zip(groups, feas) if bool(f)}),
                    n_approaches=len({k for k, f in zip(keys, feas) if bool(f)}))
        self._last_explore = {"ops": groups, "keys": keys, "E": [float(x) for x in E], "nov": info["novelty"],
                              "write": info["write_factor"], "args": [getattr(e.action, "arguments", {}) or {}
                                                                      for e in evals]}
        return q, info

    def _approach_counts(self) -> Dict[str, int]:
        """approach -> executed decisions of it with a matured consequence label, over LCL's trajectories (the data
        its values are learned from; cached per decision)."""
        key = (getattr(self.a, "n_decisions", None), len(getattr(self, "objectives", []) or []))
        cache = getattr(self, "_ac_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        cnt: Dict[str, int] = {}
        try:
            for _, recs in self._trajectories():
                rr = [r for r in recs if getattr(r, "result", None) is not None]
                for r, s_ in zip(rr, read_trajectory(rr)):
                    if s_.new is not None:
                        k = self._akey(r.decision.chosen)
                        cnt[k] = cnt.get(k, 0) + 1
        except Exception:  # noqa: BLE001 - no experience support then (prior support only)
            cnt = {}
        self._ac_cache = (key, cnt)
        return cnt

    def _recovery(self, evals: Sequence[Any], feas: torch.Tensor, p_base: torch.Tensor,
                  q_div: Optional[torch.Tensor] = None) -> Tuple[float, Optional[torch.Tensor], Dict[str, Any]]:
        """Bounded recovery exploration after repeated results that told CAM nothing new (agent.redundant_streak):
        (rate, distribution, diagnostics); rate 0 when not stuck or nothing different is on offer. The distribution
        over the operations not used recently: half the base policy, half q_div (exploratory value: information
        novelty incl. the learned new-content prediction, epistemic uncertainty, writes weighted down)."""
        c, a = self.c, self.a
        streak = int(getattr(a, "redundant_streak", 0) or 0)
        reads = int(getattr(a, "internal_read_streak", 0) or 0)
        over = max(streak - int(c.recovery_after) + 1, reads - int(c.recovery_after_internal) + 1)
        if not c.recovery or over < 1:
            return 0.0, None, {}
        recent = {d.get("operation") for d in (a.objective_ops or [])[-int(c.recovery_window):] if "status" in d}
        S = [i for i, e in enumerate(evals) if bool(feas[i]) and e.action.operation not in recent]
        ms = getattr(a, "ms", None)
        strat = ms.strategy() if ms is not None else None
        if strat is not None and strat.ops:
            # one hierarchy, no competing controllers: when the repeats are the current strategy's own actions,
            # recovery explores the strategy's unused operations; if it has none, leaving the strategy is the
            # strategic level's decision (its evidence model knows that a delayed strategy repeats itself)
            from .predict.ms import affine
            rep_ops = [d.get("operation") for d in (a.objective_ops or [])[-max(1, streak):] if "status" in d]
            own = bool(rep_ops) and all(affine(str(o), strat.ops) for o in rep_ops)
            S_aff = [i for i in S if affine(evals[i].action.operation, strat.ops)]
            if own:
                if not S_aff:
                    return 0.0, None, {"streak": streak, "internal_reads": reads, "candidates": 0,
                                       "deferred_to_strategy": True}
                S = S_aff
        if not S:
            return 0.0, None, {"streak": streak, "internal_reads": reads, "candidates": 0}
        pb = p_base.double()
        mass = float(sum(float(pb[i]) for i in S))
        if q_div is None:
            q_div = self._diverse(evals, feas)[0]
        qd = q_div.double()
        qm = float(sum(float(qd[i]) for i in S))
        w = torch.zeros(len(evals), dtype=torch.float64)
        for i in S:
            w[i] = 0.5 * (float(pb[i]) / mass if mass > 1e-12 else 1.0 / len(S)) + \
                0.5 * (float(qd[i]) / qm if qm > 1e-12 else 1.0 / len(S))
        w = w / w.sum()
        rate = min(float(c.recovery_rate_max), float(c.recovery_rate_max) * over / max(1, int(c.recovery_after)))
        return rate, w, {"streak": streak, "internal_reads": reads, "candidates": len(S),
                         "recent_operations": sorted(x for x in recent if x)}

    def _components(self) -> Tuple[Any, Any, int]:
        """(transition ensemble, reward-policy head, imagined depth) as configured and available."""
        c, heads = self.c, self.a.model.heads
        transition = heads["predict_transition"] if c.plan and "predict_transition" in heads else None
        policy = heads["predict_policy"] if c.reward_residual and "predict_policy" in heads else None
        depth = 0
        if transition is not None:
            planner = getattr(self.a, "planner", None)
            allowed = planner.controller.allowed() if planner is not None else 1    # the planner's accuracy control
            depth = max(1, min(int(c.plan_depth), int(allowed)))
        return transition, policy, depth

    # ------------------------------------------------------------------------------------------------ select
    def select(self, evals: Sequence[Any], base_rule: str, objective_id: str, did: str, now: float,
               fields: Dict[str, Any]) -> Any:
        """mu = (1 - eps) [rec pi_rec + (1 - rec) (e pi_X + r pi_probe + (1 - e - r) pi_ord)] + eps uniform, exactly
        the probability the executed candidate was drawn with (given the offered set); one mode is drawn first
        (recovery, experiment, probe, ordinary), then the candidate from that mode's distribution (in an experiment
        first its component: q_div with probability lam, else LC's anchored experiment), with the floor eps."""
        a, c, st = self.a, self.c, self.state
        dm = a.decider
        p, sc = dm.probabilities(evals, base_rule)
        p_base = p.detach().double().cpu()
        p_base = self._read_bias(p_base, [e.action.operation for e in evals])
        ms = getattr(a, "ms", None)
        if ms is not None:                                    # the operational level acts through CAM's strategy
            p_base = ms.focus(p_base, evals)
        cur = self.cur if self.cur.get("n") == len(evals) else None
        feas = torch.tensor([bool(e.feasible) for e in evals]) & (p_base > 0)
        if not bool(feas.any()):
            feas = torch.ones(len(evals), dtype=torch.bool)
        diag: Dict[str, Any] = {"alpha": st.alpha(), "levels": {k: st.level(k) for k in st.tests},
                                "sigma": st.sigma()}
        q_div = pi_xa = None
        lam = 0.0
        component = None
        x_info: Dict[str, Any] = {}
        if cur is None:                                       # no learned scores (should not happen): the base rule
            mu = p_base
            mode = "base"
            pi_l = pi_x = pi_o = pi_probe = p_base
            pi_lp = pi_lr = pi_rec = None
            e_rate = r_rate = rec_rate = 0.0
        else:
            U = cur["U"].double()
            sig = st.sigma()
            raw = [(e.extras or {}).get("prior_raw") for e in evals]
            done = getattr(self, "done_keys", set())
            exp_sup = None
            if c.support_experience > 0:                      # executed approaches: learned values, not extrapolation
                cnt = self._approach_counts()
                exp_sup = [min(1.0, cnt.get(self._akey(e.action), 0) / float(c.support_experience)) for e in evals]
            sup = support_weights(raw, c.support_lo_nats, c.support_hi_nats,
                                  [action_key(e.action) in done for e in evals], experience=exp_sup)
            A = cur.get("A_plan")
            L = cur.get("pol")
            pols = lcl_policies(p_base, U, None if A is None else A.double(), None if L is None else L.double(),
                                st, sig, feas, sup)
            pi_o, pi_l, pi_lp, pi_lr, pi_probe = (pols["ordinary"], pols["learned"], pols.get("plan"),
                                                  pols.get("reward"), pols["probe"])
            pi_x = experiment_dist(p_base, cur["U_sample"].double(), cur["ver"].double(), cur["info"].double(), c,
                                   sig, feas)
            # the need to explore: no consequence evidence yet, or predictions that keep failing (reliability)
            need = 1.0 - st.level("consequence") * st.reliab
            if c.diverse:
                q_div, x_info = self._diverse(evals, feas)
                lam = c.diverse_min + (c.diverse_max - c.diverse_min) * need
                pi_xa = pi_x
                pi_x = (1.0 - lam) * pi_xa + lam * q_div
            perms = (a.task.data_permissions or {}) if a.task is not None else {}
            e_rate = c.explore_rate if perms.get("experiments", True) is not False else 0.0
            if e_rate > 0 and c.adapt and c.alpha_fixed < 0:   # uncertain or changed mechanics: more experiments
                e_rate = min(c.explore_rate_max, e_rate * (1.0 + c.explore_need * need))
            r_rate = c.probe_rate if c.alpha_fixed < 0 else 0.0
            mu = e_rate * pi_x + r_rate * pi_probe + (1.0 - e_rate - r_rate) * pi_o
            rec_rate, pi_rec, rec_info = self._recovery(evals, feas, p_base, q_div) if c.alpha_fixed < 0 \
                else (0.0, None, {})
            if pi_rec is None:
                rec_rate = 0.0
            x = st.rng.random()
            if rec_rate > 0:
                mu = (1.0 - rec_rate) * mu + rec_rate * pi_rec
            if rec_rate > 0 and x < rec_rate:
                mode = "recovery"
            else:
                x = (x - rec_rate) / max(1e-12, 1.0 - rec_rate) if rec_rate > 0 else x
                mode = "experiment" if x < e_rate else ("probe" if x < e_rate + r_rate else "ordinary")
            if mode == "experiment" and q_div is not None:    # which component of the experimental policy draws
                component = "diverse" if st.rng.random() < lam else "anchored"
            if rec_info:
                diag["recovery"] = {**rec_info, "rate": round(rec_rate, 4)}
            r4 = lambda t: None if t is None else [round(float(v), 4) for v in t]   # noqa: E731
            diag.update(support=None if sup is None else [round(float(v), 3) for v in sup],
                        support_experience=None if exp_sup is None else [round(float(v), 3) for v in exp_sup],
                        U=r4(U), pi_ordinary=r4(pi_o), pi_learned=r4(pi_l), pi_experiment=r4(pi_x),
                        pi_probe=r4(pi_probe), pi_recovery=r4(pi_rec) if rec_rate > 0 else None,
                        pi_diverse=r4(q_div), pi_experiment_anchored=r4(pi_xa),
                        p_base=r4(p_base), intention=cur.get("intention"),
                        rates={"experiment": e_rate, "probe": r_rate, "recovery": round(rec_rate, 4),
                               "diverse_share": round(lam, 4), "eps": c.eps},
                        reliability=round(st.reliab, 4),
                        beta_plan=st.beta_plan(), beta_reward=st.beta_reward(), plan_depth=cur.get("plan_depth"))
            # the exploration weight and its inputs, and the exploratory values that tilt q_div
            diag["explore"] = {"need": round(need, 4), "consequence_level": round(st.level("consequence"), 4),
                               "reliability": round(st.reliab, 4), "rate_base": c.explore_rate,
                               "rate": round(e_rate, 4), "diverse_share": round(lam, 4),
                               "diverse_rate": round(e_rate * lam, 4), "beta": c.diverse_beta,
                               "write_weight": c.explore_write, "component": component, **x_info}
            if A is not None:
                diag.update(plan_adv=[round(float(v), 4) for v in A], pi_plan=[round(float(v), 4) for v in pi_lp])
            if L is not None:                     # the deployed residual policy, exactly (reward.inner.lcl_offsets)
                pb = p_base * feas
                pb = pb / pb.sum().clamp_min(1e-12)
                sp = sup.double() if sup is not None else torch.ones_like(pb)
                w = pb * sp
                w = w / w.sum().clamp_min(1e-12)
                diag.update(log_pi_l=[round(math.log(max(float(v), 1e-13)), 6) for v in pi_l],
                            res_scale=[round(c.reward_beta_max * float(v), 6) for v in sp],
                            res_w=[round(float(v), 8) for v in w], pi_reward=[round(float(v), 4) for v in pi_lr])
        n_f = int(feas.sum())
        unif = feas.double() / max(1, n_f)
        mu = (1.0 - c.eps) * mu + c.eps * unif
        if mode == "base":
            mode_dist = mu
        elif mode == "experiment":
            mode_dist = q_div if component == "diverse" else (pi_xa if component == "anchored" else pi_x)
        else:
            mode_dist = {"probe": pi_probe, "ordinary": pi_o, "recovery": pi_rec}.get(mode)
            mode_dist = mu if mode_dist is None else mode_dist
        draw = (1.0 - c.eps) * mode_dist + c.eps * unif if mode != "base" else mu
        idx = int(torch.multinomial(draw.float(), 1, generator=a.gen))
        sel = dict(sc.get("selection") or {})
        sel["policy_centred_logp_chosen"] = float(sc["log_policy"][0, idx]) if "log_policy" in sc else 0.0
        ext = [(e.action.operation.split(".")[0] != "internal" and e.action.operation != "wait") for e in evals]
        diag.update(mode=mode, chosen=idx, propensity=float(mu[idx]),
                    # mu is P(candidate | the offered set C_t): the offer's own inclusion probabilities are logged
                    # separately (decision diagnostics proposal_probs / offer)
                    propensity_given_offer=float(mu[idx]), propensity_in_mode=float(draw[idx]),
                    mass_not_internal={"p_base": round(sum(float(p_base[i]) for i in range(len(ext)) if ext[i]), 4),
                                       "mu": round(sum(float(mu[i]) for i in range(len(ext)) if ext[i]), 4)},
                    argmax_changed=bool(int(torch.argmax(mu)) != int(torch.argmax(p_base))))
        extra = {"selection": {"rule": RULE_LCL, "base_rule": base_rule, **sel, "lcl": diag}}
        if ms is not None:                                    # the strategic record of the decision (passive journal)
            md = ms.decision_diag()
            if md:
                extra["selection"]["ms"] = md
        dec = dm._decision(evals, idx, [float(v) for v in mu], RULE_LCL, sc, objective_id=objective_id,
                           decision_id=did, ts=now, extra_diag=extra, **fields)
        la = dec.diagnostics["selection"].get("la")
        if isinstance(la, dict):                              # LA's own evidence: the exact executed propensity
            la["chosen"] = idx
            la["propensity"] = float(mu[idx])
            dm.la.note(dec.decision_id, idx, dec.probabilities, evals, la)
        info = {"a": idx, "mu": [float(v) for v in mu], "p_base": [float(v) for v in p_base], "mode": mode}
        if cur is not None:
            info.update(pi_l=[float(v) for v in pi_l], pi_x=[float(v) for v in pi_x], p_ver=float(cur["pv"][idx]))
            if pi_lp is not None:
                info["pi_lp"] = [float(v) for v in pi_lp]
            if pi_lr is not None:
                info["pi_lr"] = [float(v) for v in pi_lr]
        if component is not None:
            info["component"] = component
        st.pending[dec.decision_id] = info
        st.counts[mode] = st.counts.get(mode, 0) + 1
        if ms is not None:
            ms.on_decision(dec.decision_id)
        if component is not None:
            st.counts["experiment_" + component] = st.counts.get("experiment_" + component, 0) + 1
        self.cur = {}
        if c.explore_digest and q_div is not None:
            self._register_focus()
        return dec

    # ------------------------------------------------------------------------------------------------ focus
    #: characters of the exploratory-focus data block of the proposer's digest
    FOCUS_CHARS = 420

    def _register_focus(self) -> None:
        try:
            if "exploration" not in (getattr(self.a, "digest_blocks", None) or {}):
                self.a.set_digest_block("exploration", self.focus_text, self.FOCUS_CHARS)
        except Exception:  # noqa: BLE001 - a digest block never blocks a decision
            pass

    def focus_text(self) -> str:
        """CAM's exploratory focus as data for the proposer (no instruction): of the approaches offered at its last
        decision, the reads with the most information expected (operations with their CAM-estimated expected new
        information; writes are never listed), and the approaches whose results repeated what CAM had already seen
        (their executions in this objective and expected new information). '' when there is nothing to say."""
        le = getattr(self, "_last_explore", None)
        if not le:
            return ""
        hist = self.a._approach_history() if callable(getattr(self.a, "_approach_history", None)) else {}
        best: Dict[str, Tuple[float, int]] = {}
        for i, op in enumerate(le["ops"]):
            if le["write"][i] < 1.0 or le["nov"][i] < 0.3:      # writes never; repeats are listed below
                continue
            if op not in best or le["E"][i] > best[op][0]:
                best[op] = (le["E"][i], i)
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:3]

        def label(i: int) -> str:
            args = le["args"][i]
            txt = ", ".join(f"{k}={str(v)[:32]}" for k, v in sorted(args.items()) if isinstance(v, str))[:60]
            return le["ops"][i] + (f" ({txt})" if txt else "")
        parts = []
        if top:
            items = []
            for op, (e, i) in top:
                n_ex = len(hist.get(le["keys"][i], []))
                items.append(f"{label(i)}: {'not executed in this objective' if n_ex == 0 else f'{n_ex} executions'}"
                             f", expected new information {le['nov'][i]:.2f}")
            parts.append("most information expected among the approaches last offered: " + "; ".join(items))
        rep = sorted(((k, v) for k, v in hist.items() if len(v) >= 2), key=lambda kv: -len(kv[1]))
        stale = []
        for k, v in rep:
            m = sum(v[-3:]) / len(v[-3:])
            if m < 0.25:
                stale.append(f"{k.split(':', 1)[0]} {k.split(':', 1)[1][:48]}: {len(v)} executions, recent results "
                             f"{100 * m:.0f}% new")
            if len(stale) >= 2:
                break
        if stale:
            parts.append("approaches whose results repeated what CAM had already seen: " + "; ".join(stale))
        if not parts:
            return ""
        return "CAM's exploratory focus from its own estimates (data): " + " | ".join(parts)

    # ------------------------------------------------------------------------------------------------ learn
    def after_learn(self, budget_s: float) -> List[Any]:
        st = self.state
        self._sync_objective()
        if st.pending:
            for oid in list(dict.fromkeys(self.objectives[-3:])):
                recs = [r for r in self.a.store.trajectory(oid)
                        if r.decision is not None and r.result is not None][-max(self.MAX_RECORDS, len(st.pending)):]
                steps = read_trajectory(recs)
                for r, s in zip(recs, steps):
                    if r.decision.decision_id in st.pending:
                        st.mature(r.decision.decision_id, s)
            # decisions carried from the run this lifetime continues (credit.checkpoint.adopt_obligations): their
            # records belong to an objective of that run and are read by exp id
            carried = {v["exp_id"]: d for d, v in st.pending.items() if v.get("carried") and v.get("exp_id")}
            if carried:
                recs = [r for r in self.a.store.get_many(list(carried)) if r.result is not None]
                for r, s in zip(recs, read_trajectory(recs)):
                    st.mature(carried[r.exp_id], s)
            # decisions whose records never arrive (refused, lost) are dropped oldest first; the bound is large
            # because live outcomes mature late (a message's responses after 6 h, an invite's joins after 24 h)
            if len(st.pending) > self.MAX_PENDING:
                for k in list(st.pending)[:-self.MAX_PENDING]:
                    st.pending.pop(k, None)
        # changed mechanics: while reliability is low, LCL's replay emphasises the newest decisions
        self.provider.recency = (1.0 - st.reliab) if self.c.adapt else 0.0
        if not (self.c.learn and self.a.settings.learning) or self.c.steps_per_decision <= 0:
            return []
        ups = self.a.learner.run_providers([self.provider.name], self.c.steps_per_decision, budget_s=budget_s,
                                           trigger="lcl per-decision")
        self.updates += sum(1 for u in ups if u.param_groups)
        return ups

    def restore_pending(self, decision: Any) -> bool:
        """The pending evidence entry of a decision ``select`` made after the checkpoint the agent was restored from
        (runtime WAL replay; ``CamLiveAgent.replayed_decision``), rebuilt from the decision record: the executed
        behaviour probabilities mu (exact), chosen index and mode, the logged policies (pi_L, pi_X, p_base: rounded
        to 4 decimals in the diagnostics) and the verified head's probability (the candidate's extras)."""
        st = self.state
        sel = (decision.diagnostics or {}).get("selection")
        d = sel.get("lcl") if isinstance(sel, dict) else None
        if decision.exploration != RULE_LCL or not isinstance(d, dict) or decision.decision_id in st.pending:
            return False
        mu = [float(x) for x in decision.probabilities]
        idx = int(d.get("chosen", decision.chosen_index))
        mode = str(d.get("mode", "base"))
        info: Dict[str, Any] = {"a": idx, "mu": mu, "p_base": [float(x) for x in (d.get("p_base") or mu)],
                                "mode": mode}
        if d.get("pi_learned") is not None and d.get("pi_experiment") is not None:
            ex = decision.candidates[idx].extras if 0 <= idx < len(decision.candidates) else {}
            pv = (ex or {}).get("lcl_p_verified")
            info.update(pi_l=[float(x) for x in d["pi_learned"]], pi_x=[float(x) for x in d["pi_experiment"]],
                        p_ver=None if pv is None else float(pv))
            for key, src in (("pi_lp", "pi_plan"), ("pi_lr", "pi_reward")):   # the components' probe targets
                if d.get(src) is not None:
                    info[key] = [float(x) for x in d[src]]
        st.pending[decision.decision_id] = info
        st.counts[mode] = st.counts.get(mode, 0) + 1
        return True

    # ------------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        """Flat (``credit.checkpoint.LIFETIME_CLEAR`` empties ``pending`` / ``intention`` / ``objectives`` when a
        lifetime continues in a new run: they refer to the source run's decisions and store; ``pending`` keeps the
        decisions whose outcomes are carried)."""
        return {**self.state.state_dict(), "objectives": list(self.objectives), "updates": self.updates}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        self.state.load_state_dict(d)
        self.objectives = list(d.get("objectives") or [])
        self.updates = int(d.get("updates", 0))
