"""cam_live.ms2_agent — the agent's side of the second-generation strategic level (``predict.ms2``;
docs/MULTISCALE2.md). ``ms.enabled = true`` and ``ms.gen = 2``. A subclass of the generation-1 controller: the same
place in LCL's decision cycle (``step`` in propose, ``focus`` / ``decision_diag`` / ``on_decision`` in LCL's select,
``after_learn``), the same shared network and strategic heads, different representation, evidence, decisions and
authority:

* strategies are ``Strategy2`` (intended effect, causal hypothesis, expected intermediate outcomes, tools of any
  family); the backbone generates them (``GEN_USER2``); without a generator (debug scale) or when generation gives
  nothing, the structural tool-family candidates of generation 1 are the fallback;
* the operational level acts through the strategy's *listed* tools (any family) with generation 1's focus share, and
  information actions (``lcl._is_read``) keep their mass only while they measurably change decisions (``InfoGate``);
  LCL's values are conditioned on the strategy's intended consequences (``strategy_goal2``);
* the bootstrap values are ``estimate2`` with the prior delay model and no milestone knowledge; the learned policy's
  values mix the lifetime-learned statistical models (delays per strategy, milestone Bayes factors) with the
  strategic network's committed values Q_S (weight ``w_net``); authority comes from ``PolicyTest`` (randomised
  disagreement points, doubly robust, per objective), never from one-step forecasts (``CalibrationLog`` only);
* the strategic progress head is trained on *objective-level* progress labels, not on any verified positive.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .ms_agent import MSController
from .predict.lcl import read_trajectory
from .predict.ms import (focus_dist, record_ms, score_strategies, strategic_rows, structural_strategies)
from .predict.ms2 import (CalibrationLog, DelayFamily, DelayModel, Evidence2, InfoGate, MilestoneModel, PolicyTest,
                          Strategy2, decide2, estimate2, listed, parse_generated2, returns_from, strategy_goal2)

GEN_SYSTEM2 = ("You are helping an autonomous agent reconsider its overall approach. Answer only with the requested "
               "lines.")
GEN_USER2 = ("Objective: {objective}\n\nTools the agent has: {tools}\n\nApproaches it has considered so far, with its "
             "own estimated value (0-1) and how long it pursued each in this objective:\n{known}\n\nIts most recent "
             "actions and their results:\n{recent}\n\nPropose up to {k} distinct overall approaches that differ from "
             "the ones above. Describe each by the change it makes in the world and why that change achieves the "
             "objective - not as a list of tools; an approach may use any of the tools. One line each, exactly:\n"
             "STRATEGY: <the intended effect on the world> | WHY: <how that achieves the objective> | EXPECT: "
             "<intermediate outcome 1>; <intermediate outcome 2> | TOOLS: <tool names it would use> | P: <your "
             "probability 0-1 that it achieves the objective>")


def strategic_progress_target(recs: Sequence[Any], steps: Sequence[Any], seg: Any, c: Any, closed: bool
                              ) -> Optional[float]:
    """Generation 2's strategic consequence label of decision t under strategy s: did its action (acting through s)
    produce verified *objective-level* progress - not merely a verified intermediate outcome. None when it did not
    act through s or its verification is pending."""
    from .predict.ms import credited
    t = seg.t
    s = steps[t]
    op = recs[t].decision.chosen.operation
    if not credited(op, seg.ops) or s.new is None:
        return None
    return 1.0 if s.r_obj > 0 else 0.0


class MS2Controller(MSController):
    def __init__(self, agent: Any, cfg: Any):
        super().__init__(agent, cfg)
        c = self.c
        self.provider.progress_fn = strategic_progress_target
        self.reps2: List[Strategy2] = []                  # the repertoire (lifetime), Strategy2
        self.delays = DelayFamily(child_n=c.delay_child_n)
        self.miles = MilestoneModel()
        self.policy = PolicyTest(alpha=c.bet_alpha, q_min=c.q_min, k_rand=c.k_rand, seed=int(cfg.seed))
        self.calib = CalibrationLog()
        self.gate = InfoGate(decay=c.gate_decay, floor=c.gate_floor)
        self.prev_oid: Optional[str] = None
        self.counts2: Dict[str, int] = {}
        self.sim_proposer: Optional[Any] = None           # debug-scale stand-in for generation (eval harness only)

    # ------------------------------------------------------------------------------------------------ strategies
    def strategy(self) -> Optional[Strategy2]:          # type: ignore[override]
        return next((s for s in self.reps2 if s.sid == self.state.current), None)

    def _add(self, s: Strategy2) -> bool:
        for x in self.reps2:
            if x.sid == s.sid or x.text.strip().lower() == s.text.strip().lower():
                return False
        self.reps2.append(s)
        gen = [x for x in self.reps2 if x.source != "structural"]
        if len(gen) > self.c.max_repertoire:
            for x in gen:
                if x.sid != self.state.current:
                    self.reps2.remove(x)
                    break
        return True

    def _structural(self, tools: Sequence[Any], uncovered_only: bool = False) -> None:
        """Structural (tool-family) candidates. ``uncovered_only``: only for families no current strategy lists, so
        the focus can never make an available tool unreachable (ServiceLab-Causal: a fixed generated repertoire
        never took a newly available tool - 0 of 8 bundles against 8 of 8 with structural candidates)."""
        for s in structural_strategies(tools):
            if uncovered_only:
                fam = s.ops[0] if s.ops else ""
                names = [t.name for t in tools if getattr(t, "available", True) and t.name.startswith(fam)]
                others = [x for x in self.reps2 if x.source != "structural"]
                if not names or any(listed(n, x.tools) for x in others for n in names):
                    continue
            st2 = Strategy2(s.sid, s.text, tools=list(s.ops), source="structural")
            if self._add(st2):
                self.state.counts["structural_added"] = self.state.counts.get("structural_added", 0) + 1

    def eligible(self, tools: Sequence[Any]) -> List[Strategy2]:   # type: ignore[override]
        avail = [t.name for t in tools if getattr(t, "available", True)]
        return [s for s in self.reps2 if not s.tools or any(listed(n, s.tools) for n in avail)]

    def goal(self) -> str:
        base = self.a._goal_text()
        s = self.strategy()
        if s is None or not self.conditioned():
            return base
        return strategy_goal2(base, s)

    def goal_for_record(self, rec: Any, rng: Any) -> str:
        m = record_ms(rec)
        if m is None or not self.conditioned() or rng.random() >= self.c.condition_share:
            return rec.goal_text
        s = Strategy2(str(m.get("sid", "")), str(m.get("effect") or m["text"]), str(m.get("hypothesis") or ""),
                      list(m.get("milestones") or []))
        return strategy_goal2(rec.goal_text, s)

    # ------------------------------------------------------------------------------------------------ operational
    def _is_info(self, op: str) -> bool:
        lcl = getattr(self.a, "lcl", None)
        if lcl is not None and hasattr(lcl, "_is_read"):
            try:
                return bool(lcl._is_read(op))
            except Exception:  # noqa: BLE001
                pass
        return op == "wait" or op.startswith("internal.")

    def _shape(self, p: torch.Tensor, ops: Sequence[str]) -> torch.Tensor:
        s = self.strategy()
        if s is not None and s.tools:
            p = focus_dist(p, [listed(o, s.tools) for o in ops], self.c.focus_share)
        if self.c.info_gate:
            f = self.gate.factor()
            if f < 1.0:
                w = torch.tensor([f if self._is_info(o) else 1.0 for o in ops], dtype=p.dtype)
                q = p * w
                if float(q.sum()) > 0:
                    p = q / q.sum()
        return p

    def _note_pref(self, p: torch.Tensor, ops: Sequence[str]) -> None:
        """The state-changing operation the (unshaped) policy prefers at this decision; and the information gate's
        update for the previous decision if it was an information action (did it change this preference?)."""
        if "pref" in self.cur:
            return
        best, bv = None, -1.0
        for o, v in zip(ops, p.tolist()):
            if not self._is_info(o) and v > bv:
                best, bv = o, float(v)
        self.cur["pref"] = best
        lcl = getattr(self.a, "lcl", None)
        pairs = lcl._current_steps() if lcl is not None else []
        if not pairs:
            return
        rec, _ = pairs[-1]
        op = rec.decision.chosen.operation
        if not self._is_info(op):
            self.gate.after_action()               # the previous decision acted: the gate reopens
            return
        m = record_ms(rec) or {}
        before = m.get("pref")
        novel = True
        res = rec.result
        txt = " ".join(o.text for o in (getattr(res, "observations", None) or [])[:2])
        if txt:
            seen = getattr(self, "_seen_obs", set())
            novel = txt not in seen
            seen.add(txt)
            self._seen_obs = seen
        changed = self.gate.after_info(before, best if novel else before)
        self.cur["info_changed"] = bool(changed)
        self.counts2["info_changed" if changed else "info_unchanged"] = \
            self.counts2.get("info_changed" if changed else "info_unchanged", 0) + 1

    def focus(self, p: torch.Tensor, evals: Sequence[Any]) -> torch.Tensor:
        ops = [e.action.operation for e in evals]
        self._note_pref(p, ops)
        return self._shape(p, ops)

    def focus_actions(self, p: torch.Tensor, actions: Sequence[Any]) -> torch.Tensor:
        return self._shape(p, [a.operation for a in actions])

    def affinity(self, evals: Sequence[Any]) -> List[bool]:
        s = self.strategy()
        if s is None or not s.tools:
            return [False] * len(evals)
        return [listed(e.action.operation, s.tools) for e in evals]

    # ------------------------------------------------------------------------------------------------ evidence
    def _evidence2(self) -> Tuple[Dict[str, Evidence2], List[Any]]:
        lcl = getattr(self.a, "lcl", None)
        pairs = lcl._current_steps() if lcl is not None else []
        recs = [r for r, _ in pairs]
        steps = [s for _, s in pairs]
        segs = strategic_rows(recs, steps)
        ev: Dict[str, Evidence2] = {}
        prev: Optional[str] = None
        for t, seg in enumerate(segs):
            if seg is None:
                prev = None
                continue
            e = ev.setdefault(seg.text, Evidence2())
            if seg.text != prev:
                e.k_prod = 0
            prev = seg.text
            s = steps[t]
            e.n += 1
            op = recs[t].decision.chosen.operation
            if self._is_info(op):
                e.info += 1
                continue
            from .predict.ms import credited
            if not credited(op, seg.ops):
                continue                                   # not an action of this strategy: no evidence about it
            if s.new is None:
                e.pending += 1
                continue
            asked = bool(getattr(s, "asked", None)) or bool(s.has_verifiable)
            if s.r_obj > 0:
                if e.obj_pos > 0:
                    e.k_after += 1
                    e.pos_after += 1
                e.obj_pos += 1
            if s.has_verifiable:
                e.attempts += 1
                if s.new:
                    e.exec_ok += 1
                    e.last_exec_failed = False
                else:
                    e.exec_fail += 1
                    e.last_exec_failed = True
            else:
                e.last_exec_failed = False
            if s.achieved:
                e.milestones.extend(str(x) for x in s.achieved)
            failed = bool(s.has_verifiable and not s.new)
            if s.r_obj <= 0 and not (failed and self.c.exec_split):
                if e.obj_pos > 0:
                    e.k_after += 1
                else:
                    e.k_prod += 1
                    e.k_max = max(e.k_max, e.k_prod)
            # complete: the action could change nothing (no outcome query at all: environments issue none for an
            # action that cannot change anything)
            res = recs[t].result
            e.complete = not asked and not (getattr(res, "expected_outcomes", None) or [])
        return ev, pairs

    def _p0(self, s: Strategy2) -> float:
        c = self.c
        return c.p0 if s.p0 is None else (1 - c.p0_shrink) * c.p0 + c.p0_shrink * float(s.p0)

    def _rows2(self, ev: Dict[str, Evidence2], R: int, reps: Sequence[Strategy2], learned: bool,
               net: Optional[Dict[str, torch.Tensor]]) -> List[Dict[str, Any]]:
        c = self.c
        g = float(c.gamma)
        dms = [self.delays.get(s.sid if s.source == "structural" else s.text) if learned else DelayModel()
               for s in reps]
        mm = self.miles if (learned and c.milestones) else None
        p0s = [self._p0(s) for s in reps]
        fresh = []
        for s, p0, dm in zip(reps, p0s, dms):
            e = ev.get(s.text, Evidence2())
            fresh.append(estimate2(Evidence2(k_max=e.k_max, confirmed_fail=e.confirmed_fail), p0, dm, mm, g, R, 0.0,
                                   exec_split=c.exec_split).v)
        rows = []
        for i, (s, p0, dm) in enumerate(zip(reps, p0s, dms)):
            e = ev.get(s.text, Evidence2())
            is_cur = s.sid == self.state.current
            others = [v for j, v in enumerate(fresh) if j != i]
            fb = max(0.0, max(others) - c.switch_cost) if others else 0.0
            ee = e if is_cur else Evidence2(**{**e.__dict__, "k_prod": 0})
            est = estimate2(ee, p0, dm, mm, g, R, fb, exec_split=c.exec_split)
            v, sd = est.v, est.sd
            row = {"sid": s.sid, "text": s.text, "source": s.source, "v_stat": round(v, 4), "p_eff": est.p_eff,
                   "c_exec": est.c_exec, "f_obj": est.f_obj, "k_prod": e.k_prod if is_cur else 0, "k_max": e.k_max,
                   "obj_pos": e.obj_pos, "exec_fail": e.exec_fail, "confirmed_fail": e.confirmed_fail,
                   "complete": e.complete, "pending": e.pending, "last_exec_failed": e.last_exec_failed,
                   "tie": self.state.rng.random()}
            if learned and net is not None:
                q = net["q"][i].float().cpu()
                qn = float(q.mean())
                row.update(q_net=qn, sd_net=float(q.std()) if q.numel() > 1 else 0.0, f_net=float(net["p"][i]))
                w = float(c.w_net)
                v = (1 - w) * v + w * qn
                sd = math.sqrt((1 - w) * sd ** 2 + w * row["sd_net"] ** 2 + w * (1 - w) * (qn - est.v) ** 2)
            row.update(v=v, sd=sd)
            rows.append(row)
        return rows

    # ------------------------------------------------------------------------------------------------ generation
    def _generator_ready(self) -> bool:
        if self.c.gen2_sim and self.sim_proposer is not None:
            return True
        return super()._generator_ready()

    def _generate2(self, tools: Sequence[Any], rows: Sequence[Dict[str, Any]], pairs: Sequence[Any]
                   ) -> List[Strategy2]:
        names = [t.name for t in tools if getattr(t, "available", True)]
        if self.c.gen2_sim and self.sim_proposer is not None:
            out2 = []
            for j, d in enumerate(self.sim_proposer()):
                s = Strategy2(f"sim:{j}", d["effect"], d.get("hypothesis", ""), list(d.get("milestones") or []),
                              tools=[t for t in d.get("tools") or [] if t.endswith(".") or t in names],
                              source="simulated", p0=d.get("p0"))
                out2.append(s)
            return out2
        bb = self.a.model.backbone
        known = "\n".join(f"- {r['text'][:220]} (value {r['v']:.2f}; pursued {r['k_prod'] or r['k_max']} steps)"
                          for r in rows) or "- none yet"
        recent = []
        for rec, s in list(pairs)[-6:]:
            res = rec.result
            st_ = getattr(getattr(res, "status", None), "value", getattr(res, "status", ""))
            txt = " ".join(o.text for o in (getattr(res, "observations", None) or [])[:1])[:160]
            recent.append(f"- {rec.decision.chosen.operation}: {st_} {txt}")
        user = GEN_USER2.format(objective=self.a._goal_text()[:1500], tools=", ".join(names)[:2500], known=known,
                                recent="\n".join(recent) or "- none yet", k=int(self.c.gen_k))
        prompt = bb.chat_prompt(user, system=GEN_SYSTEM2, thinking=False)
        with self.a._live():
            out = self.a.model.generate([prompt], max_new_tokens=int(self.c.gen_tokens) + 120, temperature=0.7,
                                        seed=self.state.rng.randrange(1 << 30))
        text = out[0][0] if out and out[0] else ""
        res = []
        for s in parse_generated2(text, names, int(self.c.gen_k)):
            s.sid = f"gen:{self.state.n_gen}:{len(res)}"
            res.append(s)
        self.cur.setdefault("generated_raw", text[:1200])
        return res

    def _novel2(self, new: Sequence[Strategy2]) -> List[Strategy2]:
        if not new:
            return []
        known = [s.text for s in self.reps2]
        texts = known + [s.text for s in new]
        with torch.no_grad():
            e = torch.nn.functional.normalize(self.a.model.encode_goals(texts).float(), dim=-1)
        keep: List[Strategy2] = []
        idx = list(range(len(known)))
        for j, s in enumerate(new):
            i = len(known) + j
            sim = float((e[idx] @ e[i]).max()) if idx else 0.0
            if sim < float(self.c.dup_cos):
                keep.append(s)
                idx.append(i)
            else:
                self.state.counts["restatements"] = self.state.counts.get("restatements", 0) + 1
        return keep

    # ------------------------------------------------------------------------------------------------ objective
    def begin_objective(self, task: Any) -> None:
        self._close_objective()
        super().begin_objective(task)
        self.gate = InfoGate(decay=self.c.gate_decay, floor=self.c.gate_floor)
        self._seen_obs = set()
        self.prev_oid = getattr(task, "objective_id", "") or None

    def _close_objective(self) -> None:
        """Lifetime updates from the objective that ended: delays (events / censored pursuits per strategy),
        milestone Bayes factors, and the policy test's objective-level score."""
        oid = self.prev_oid
        if not oid:
            return
        self.prev_oid = None
        try:
            recs = [r for r in self.a.store.trajectory(oid) if r.decision is not None and r.result is not None]
        except Exception:  # noqa: BLE001
            return
        if not recs:
            return
        steps = read_trajectory(recs)
        learning = bool(self.c.learn and getattr(self.a.settings, "learning", True))
        if self.policy.points:
            r = [float(s.r_obj) for s in steps]
            x = self.policy.close(returns_from(r, float(self.c.gamma)))
            self.state.log.append({"policy_test": oid, "x": x, "level": self.policy.level()})
        if not learning:
            return
        segs = strategic_rows(recs, steps)
        purs: Dict[str, Dict[str, Any]] = {}
        from .predict.ms import credited
        for t, seg in enumerate(segs):
            if seg is None:
                continue
            m = record_ms(recs[t]) or {}
            key = str(m.get("sid")) if str(m.get("source", "")) == "structural" else seg.text
            p = purs.setdefault(key, {"steps": 0, "first": None, "miles": [], "ach": False})
            op = recs[t].decision.chosen.operation
            s = steps[t]
            if self._is_info(op) or not credited(op, seg.ops) or s.new is None:
                continue
            if not (s.has_verifiable and not s.new):
                p["steps"] += 1
            if s.r_obj > 0 and p["first"] is None:
                p["first"] = max(1, p["steps"])
                p["ach"] = True
            p["miles"].extend(str(x) for x in s.achieved)
        for key, p in purs.items():
            if p["first"] is not None:
                self.delays.observe(key, int(p["first"]))
            elif p["steps"] > 0:
                self.delays.observe(key, None, int(p["steps"]))
            if self.c.milestones and (p["ach"] or p["steps"] >= 2):
                self.miles.observe_pursuit(p["miles"], bool(p["ach"]), 0.0 if p["ach"] else 0.5)

    # ------------------------------------------------------------------------------------------------ step
    def step(self, items: Sequence[Any], tools: Sequence[Any]) -> Dict[str, Any]:
        st, c = self.state, self.c
        self.cur = {}
        gen_ready = self._generator_ready()
        if c.gen2_structural == "always" or (c.gen2_structural in ("fallback", "uncovered") and not gen_ready):
            self._structural(tools)
        elif c.gen2_structural == "uncovered" and self.reps2:
            self._structural(tools, uncovered_only=True)
        ev, pairs = self._evidence2()
        R = self._remaining()
        reps = self.eligible(tools)
        rec: Dict[str, Any] = {"gen": 2, "remaining": R}

        learned_ok = bool(c.learn or c.authority_fixed >= 0)

        def score(rs: Sequence[Strategy2]) -> Optional[Dict[str, torch.Tensor]]:
            if not (rs and learned_ok):
                return None
            with self.a._live():
                return score_strategies(self.a.model, self.heads, items, self.a._goal_text(), [s.text for s in rs])

        rows_b = self._rows2(ev, R, reps, False, None)
        if gen_ready:
            vb = max((r["v"] for r in rows_b), default=0.0)
            m = sum(r["v"] for r in rows_b) / len(rows_b) if rows_b else 0.5
            from .predict.ms import deliberation_voc
            voc = deliberation_voc(vb, m, st.gen_values, st.n_gen, st.n_novel, c) if rows_b else 1.0
            rec["voc"] = round(voc, 4)
            if voc > 0:
                try:
                    new = self._novel2(self._generate2(tools, rows_b, pairs))
                    st.n_gen += 1
                    added = [s for s in new if self._add(s)]
                    st.n_novel += 1 if added else 0
                    rec["deliberated"] = {"proposed": [s.to_dict() for s in new], "added": [s.sid for s in added]}
                    st.counts["deliberations"] = st.counts.get("deliberations", 0) + 1
                    if added:
                        reps = self.eligible(tools)
                        rows_b = self._rows2(ev, R, reps, False, None)
                        for r in rows_b:
                            if r["sid"] in {s.sid for s in added}:
                                st.gen_values.append(float(r["v"]))
                except Exception as e:  # noqa: BLE001
                    st.counts["deliberation_errors"] = st.counts.get("deliberation_errors", 0) + 1
                    rec["deliberation_error"] = f"{type(e).__name__}: {e}"[:300]
            if not reps and c.gen2_structural in ("fallback", "uncovered"):
                self._structural(tools)
                reps = self.eligible(tools)
                rows_b = self._rows2(ev, R, reps, False, None)
        net = score(reps)
        rows_l = self._rows2(ev, R, reps, True, net) if learned_ok else None
        lam = float(c.authority_fixed) if c.authority_fixed >= 0 else self.policy.level()
        cur = st.current if any(s.sid == st.current for s in reps) else None
        gone = st.current is not None and cur is None
        w_R = min(1.0, R / max(1.0, float(c.delay_max)))
        kw = dict(use_vpi=bool(c.vpi), suspend=bool(c.suspend), vpi_scale=float(c.vpi_scale))
        d_b = decide2([dict(r) for r in rows_b], cur, c.switch_cost, w_R, **kw)
        d = d_b
        pol: Dict[str, Any] = {"lam": round(lam, 4)}
        if rows_l is not None:
            d_l = decide2([dict(r) for r in rows_l], cur, c.switch_cost, w_R, **kw)
            pol["learned"] = d_l.get("sid")
            pol["boot"] = d_b.get("sid")
            if d_l.get("sid") != d_b.get("sid"):
                if c.authority_fixed >= 0:
                    follow, q = lam >= 0.5, None
                else:
                    vl = {r["sid"]: r["v"] for r in rows_l}
                    follow, q = self.policy.choose(self.n_obj, lam, vl.get(d_l.get("sid"), 0.0),
                                                   vl.get(d_b.get("sid"), 0.0))
                pol.update(disagree=True, follow_learned=bool(follow), q=q)
                d = d_l if follow else d_b
                self.counts2["disagree"] = self.counts2.get("disagree", 0) + 1
        kind, sid = d["kind"], d["sid"]
        prev = st.current
        if gone:
            rec["unavailable"] = prev
            kind = "switch" if sid is not None else "none"
        if kind == "none":
            st.current = None
        if kind in ("start", "switch", "investigate", "terminate", "suspend") and sid is not None and sid != prev:
            if prev is not None:
                pr = next((r for r in rows_b if r["sid"] == prev), {})
                rec["terminated"] = {"sid": prev, "decisions": self.n_obj - st.seg_start, "kind": kind,
                                     "p_eff": round(float(pr.get("p_eff", 0.0)), 4)}
            st.current, st.seg_start = sid, self.n_obj
            self._interrupt_tactic("strategy " + kind)
            self.gate.open()
        elif kind == "adapt":
            self._interrupt_tactic("adapt")
            self.gate.open()
        st.counts[kind] = st.counts.get(kind, 0) + 1
        s = self.strategy()
        self._done_now = list(ev.get(s.text, Evidence2()).milestones) if s is not None else []
        rows_show = rows_l if (rows_l is not None and lam >= 0.5) else rows_b
        rec.update(kind=kind, sid=s.sid if s else None, text=s.text if s else None, effect=s.effect if s else None,
                   hypothesis=s.hypothesis if s else None, milestones=list(s.milestones) if s else [],
                   ops=list(s.tools) if s else [], source=s.source if s else None,
                   commit_len=self.n_obj - st.seg_start, authority=round(lam, 4), policy=pol,
                   gate=round(self.gate.factor(), 4),
                   alts=[r["text"] for r in rows_b if s is None or r["sid"] != s.sid],
                   values=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                            if k not in ("text", "tie")} for r in rows_show])
        if rows_l is not None:
            rec["values_boot"] = [{"sid": r["sid"], "v": round(r["v"], 4), "f_obj": round(r["f_obj"], 4)}
                                  for r in rows_b]
        self.cur.update(rec)
        if c.digest:
            self.a.set_digest_block("strategy", self._digest2(rows_show), int(c.digest_chars))
        return rec

    def _digest2(self, rows: Sequence[Dict[str, Any]]) -> str:
        s = self.strategy()
        if s is None:
            return ""
        r = next((x for x in rows if x["sid"] == s.sid), None)
        k = self.n_obj - self.state.seg_start
        val = f"estimated value {r['v']:.2f}" if r else ""
        out = f"CAM's current approach (chosen by its strategic values): {s.effect}"
        if s.hypothesis:
            out += f" - because {s.hypothesis}"
        out += f" (pursued for {k} decisions; {val})"
        if s.milestones:
            out += "\nexpected intermediate outcomes: " + "; ".join(s.milestones[:4])
        done = list(dict.fromkeys(getattr(self, "_done_now", []) or []))
        if done:                                  # procedural state: what is already verified under this approach
            out += "\nalready verified under it: " + "; ".join(done[-6:]) + " (do not redo these)"
        if r is not None and r.get("last_exec_failed"):
            out += "\nits last step failed: repair the step (another variant / a missing prerequisite), the approach " \
                   "itself is not refuted by that"
        return out

    # ------------------------------------------------------------------------------------------------ decision
    def on_decision(self, decision_id: str) -> None:
        rec = self.cur
        self.n_obj += 1
        if rec.get("sid") is None:
            return
        r = next((x for x in rec.get("values", []) if x.get("sid") == rec["sid"]), None)
        b = next((x for x in rec.get("values_boot", []) or [] if x.get("sid") == rec["sid"]), None)
        if r is not None and r.get("f_net") is not None:
            self.state.pending[decision_id] = {"sid": rec["sid"], "f_net": r["f_net"],
                                               "f_ev": (b or r).get("f_obj", 0.0), "objective": self.state.objective}

    def after_learn(self, budget_s: float) -> List[Any]:
        st = self.state
        if st.pending:
            lcl = getattr(self.a, "lcl", None)
            oids = list(dict.fromkeys((lcl.objectives if lcl is not None else [])[-3:]))
            cur = self._current_oid()
            for oid in oids:
                try:
                    recs = [r for r in self.a.store.trajectory(oid) if r.decision is not None and r.result is not None]
                except Exception:  # noqa: BLE001
                    continue
                steps = read_trajectory(recs)
                segs = strategic_rows(recs, steps)
                for rec_, seg in zip(recs, segs):
                    did = rec_.decision.decision_id
                    if seg is None or did not in st.pending:
                        continue
                    y = strategic_progress_target(recs, steps, seg, self.c, oid != cur)
                    if y is not None:
                        info = st.pending.pop(did)
                        self.calib.add(float(info["f_net"]), float(info["f_ev"]), y)
            if len(st.pending) > self.MAX_PENDING:
                for k in list(st.pending)[:-self.MAX_PENDING]:
                    st.pending.pop(k, None)
        if not (self.c.learn and self.a.settings.learning) or self.c.steps_per_decision <= 0:
            return []
        ups = self.a.learner.run_providers([self.provider.name], self.c.steps_per_decision, budget_s=budget_s,
                                           trigger="ms per-decision")
        self.updates += sum(1 for u in ups if u.param_groups)
        return ups

    def restore_decision(self, decision: Any) -> bool:
        sel = (decision.diagnostics or {}).get("selection")
        m = sel.get("ms") if isinstance(sel, dict) else None
        if not isinstance(m, dict):
            return False
        st = self.state
        sid = m.get("sid")
        if sid is not None and any(s.sid == sid for s in self.reps2) and sid != st.current:
            st.current, st.seg_start = sid, self.n_obj - int(m.get("commit_len") or 0)
        self.n_obj += 1
        return True

    # ------------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        d = super().state_dict()
        d.update(gen=2, reps2=[s.to_dict() for s in self.reps2], delays=self.delays.state_dict(),
                 miles=self.miles.state_dict(), policy=self.policy.state_dict(), calib=dict(self.calib.__dict__),
                 gate=self.gate.state_dict(), prev_oid=self.prev_oid, counts2=dict(self.counts2))
        return d

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        super().load_state_dict(d)
        self.reps2 = [Strategy2.from_dict(x) for x in d.get("reps2") or []]
        self.delays.load_state_dict(d.get("delays") or {})
        self.miles.load_state_dict(d.get("miles") or {})
        self.policy.load_state_dict(d.get("policy") or {})
        for k, v in (d.get("calib") or {}).items():
            setattr(self.calib, k, v)
        self.gate.load_state_dict(d.get("gate") or {})
        self.prev_oid = d.get("prev_oid")
        self.counts2 = dict(d.get("counts2") or {})

    def summary(self) -> Dict[str, Any]:
        return {"authority": self.policy.level(), "policy_n": self.policy.test.t, "calibration": self.calib.summary(),
                "repertoire": len(self.reps2), "counts": dict(self.state.counts), "counts2": dict(self.counts2),
                "delays_pool_n": len(self.delays.pool.events) + len(self.delays.pool.censored)}
