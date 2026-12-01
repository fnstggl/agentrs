"""cam_live.lcl_agent — the agent's side of LCL (``predict.lcl``): what it does at each step of the decision cycle.

* build: heads registered before any checkpoint load; provider ``lcl`` registered with the continual learner.
* ``begin_objective``: the objective joins the trajectories LCL replays; an active intention ends.
* ``choose_intention`` (in ``propose``, before the proposer's digest is built): CAM's intention head scores its
  repertoire of verified-outcome goals not yet achieved in this objective; an intention is sampled (bounded
  probing until its own evidence earns authority), held, and given to the backbone as a data line of the digest.
* ``score`` (in ``evaluate``): Q(a | O), Q(a | u) for the repertoire, the verified head - per candidate (extras).
* ``select`` (rule ``lcl``): the base rule's distribution (``calibrated_residual``) tilted by the learned utility;
  modes ordinary / probe / experiment with the exact marginal behaviour probability logged.
* ``after_learn`` (in ``learn``): matured decisions update the policy-specific evidence; per-decision LCL steps.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .predict.lcl import (LCLConfig, LCLLoss, LCLState, attach_lcl_heads, experiment_dist, lcl_policies,
                          plan_advantage, read_trajectory, score_candidates, support_weights, tilt)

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
        self.provider = LCLLoss(self.heads, self.c, self._trajectories, seed=int(cfg.seed))
        self.cur: Dict[str, Any] = {}
        self.open_now: List[str] = []           # repertoire outcomes not yet achieved in this objective
        self.updates = 0

    # ------------------------------------------------------------------------------------------------ data
    #: newest records of one objective that LCL reads (a long live objective is not re-read in full every step)
    MAX_RECORDS = 600
    #: decisions awaiting their consequences (evidence); live outcomes mature after up to 24 h
    MAX_PENDING = 4096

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
                sc = score_candidates(self.a.model, self.heads, items, self.a._goal_text(),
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
        sc = score_candidates(self.a.model, self.heads, items, self.a._goal_text(), cands, opts, policy=policy,
                              transition=transition, plan_depth=depth, feas=feas, gamma=c.gamma)
        self.last_cands, self.last_feas = list(cands), feas
        qo = sc["q_obj"].float().cpu()                                                  # [N, M]
        qr = sc["q_rep"].float().cpu()                                                  # [U, N, M]
        ver = sc["ver"].float().cpu()
        u = (self.state.intention or {}).get("u")
        if opts:
            w = torch.full((len(opts),), 1.0 / len(opts))
            if u in opts:
                w = 0.5 * w
                w[opts.index(u)] += 0.5
            rep = (w.view(-1, 1, 1) * qr).sum(0)                                         # [N, M]
        else:
            rep = torch.zeros_like(qo)
        um = c.w_obj * qo + c.w_rep * rep                                                # [N, M] member utilities
        pv = torch.sigmoid(ver)
        U = um.mean(-1) + c.w_ver * pv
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

    def _recovery(self, evals: Sequence[Any], feas: torch.Tensor, p_base: torch.Tensor
                  ) -> Tuple[float, Optional[torch.Tensor], Dict[str, Any]]:
        """Bounded recovery exploration after repeated results that told CAM nothing new (agent.redundant_streak):
        (rate, distribution, diagnostics); rate 0 when not stuck or nothing different is on offer."""
        c, a = self.c, self.a
        streak = int(getattr(a, "redundant_streak", 0) or 0)
        reads = int(getattr(a, "internal_read_streak", 0) or 0)
        over = max(streak - int(c.recovery_after) + 1, reads - int(c.recovery_after_internal) + 1)
        if not c.recovery or over < 1:
            return 0.0, None, {}
        recent = {d.get("operation") for d in (a.objective_ops or [])[-int(c.recovery_window):] if "status" in d}
        S = [i for i, e in enumerate(evals) if bool(feas[i]) and e.action.operation not in recent]
        if not S:
            return 0.0, None, {"streak": streak, "internal_reads": reads, "candidates": 0}
        pb = p_base.double()
        mass = float(sum(float(pb[i]) for i in S))
        w = torch.zeros(len(evals), dtype=torch.float64)
        for i in S:
            base = 0.5 * (float(pb[i]) / mass if mass > 1e-12 else 1.0 / len(S)) + 0.5 / len(S)
            nov = (evals[i].extras or {}).get("hcpc_novelty")        # learned share of new content in the result
            w[i] = base * ((0.5 + min(1.0, max(0.0, float(nov)))) if nov is not None else 1.0)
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
        a, c, st = self.a, self.c, self.state
        dm = a.decider
        p, sc = dm.probabilities(evals, base_rule)
        p_base = p.detach().double().cpu()
        cur = self.cur if self.cur.get("n") == len(evals) else None
        feas = torch.tensor([bool(e.feasible) for e in evals]) & (p_base > 0)
        if not bool(feas.any()):
            feas = torch.ones(len(evals), dtype=torch.bool)
        diag: Dict[str, Any] = {"alpha": st.alpha(), "levels": {k: st.level(k) for k in st.tests},
                                "sigma": st.sigma()}
        if cur is None:                                       # no learned scores (should not happen): the base rule
            mu = p_base
            mode = "base"
            pi_l = pi_x = pi_o = pi_probe = p_base
            pi_lp = pi_lr = pi_rec = None
        else:
            U = cur["U"].double()
            sig = st.sigma()
            raw = [(e.extras or {}).get("prior_raw") for e in evals]
            done = getattr(self, "done_keys", set())
            sup = support_weights(raw, c.support_lo_nats, c.support_hi_nats,
                                  [action_key(e.action) in done for e in evals])
            A = cur.get("A_plan")
            L = cur.get("pol")
            pols = lcl_policies(p_base, U, None if A is None else A.double(), None if L is None else L.double(),
                                st, sig, feas, sup)
            pi_o, pi_l, pi_lp, pi_lr, pi_probe = (pols["ordinary"], pols["learned"], pols.get("plan"),
                                                  pols.get("reward"), pols["probe"])
            pi_x = experiment_dist(p_base, cur["U_sample"].double(), cur["ver"].double(), cur["info"].double(), c,
                                   sig, feas)
            perms = (a.task.data_permissions or {}) if a.task is not None else {}
            e_rate = c.explore_rate if perms.get("experiments", True) is not False else 0.0
            if e_rate > 0 and c.adapt and c.alpha_fixed < 0:   # changed mechanics: more informative experiments
                e_rate = min(0.5, e_rate * (2.0 - st.reliab))
            r_rate = c.probe_rate if c.alpha_fixed < 0 else 0.0
            mu = e_rate * pi_x + r_rate * pi_probe + (1.0 - e_rate - r_rate) * pi_o
            rec_rate, pi_rec, rec_info = self._recovery(evals, feas, p_base) if c.alpha_fixed < 0 else (0.0, None, {})
            x = st.rng.random()
            if rec_rate > 0 and pi_rec is not None:
                mu = (1.0 - rec_rate) * mu + rec_rate * pi_rec
            if rec_rate > 0 and pi_rec is not None and x < rec_rate:
                mode = "recovery"
            else:
                x = (x - rec_rate) / max(1e-12, 1.0 - rec_rate) if rec_rate > 0 and pi_rec is not None else x
                mode = "experiment" if x < e_rate else ("probe" if x < e_rate + r_rate else "ordinary")
            if rec_info:
                diag["recovery"] = {**rec_info, "rate": round(rec_rate, 4)}
            diag.update(support=None if sup is None else [round(float(v), 3) for v in sup],
                        U=[round(float(v), 4) for v in U], pi_ordinary=[round(float(v), 4) for v in pi_o],
                        pi_learned=[round(float(v), 4) for v in pi_l], pi_experiment=[round(float(v), 4) for v in pi_x],
                        p_base=[round(float(v), 4) for v in p_base], intention=cur.get("intention"),
                        rates={"experiment": e_rate, "probe": r_rate}, reliability=round(st.reliab, 4),
                        beta_plan=st.beta_plan(), beta_reward=st.beta_reward(), plan_depth=cur.get("plan_depth"))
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
        mode_dist = {"experiment": pi_x, "probe": pi_probe, "ordinary": pi_o,
                     "recovery": pi_rec if cur is not None and mode == "recovery" else None}.get(mode, mu)
        if mode_dist is None:
            mode_dist = mu
        draw = (1.0 - c.eps) * mode_dist + c.eps * unif if mode != "base" else mu
        idx = int(torch.multinomial(draw.float(), 1, generator=a.gen))
        sel = dict(sc.get("selection") or {})
        sel["policy_centred_logp_chosen"] = float(sc["log_policy"][0, idx]) if "log_policy" in sc else 0.0
        diag.update(mode=mode, chosen=idx, propensity=float(mu[idx]),
                    argmax_changed=bool(int(torch.argmax(mu)) != int(torch.argmax(p_base))))
        extra = {"selection": {"rule": RULE_LCL, "base_rule": base_rule, **sel, "lcl": diag}}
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
        st.pending[dec.decision_id] = info
        st.counts[mode] = st.counts.get(mode, 0) + 1
        self.cur = {}
        return dec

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
