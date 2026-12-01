"""cam_live.sl_agent — the agent's side of the superlearner (docs/SUPERLEARNER.md, phase 1; ``predict.sl``,
``predict.sl_search``, ``predict.sl_loss``). Needs LCL (it builds on LCL's values, tests and selection).

* build: heads ``sl_actor`` / ``sl_reward`` registered before any checkpoint load; provider ``superlearner``
  registered after ``lcl``; LCL's state gets the tests ``search`` (pi_S vs LCL's full-authority policy) and ``actor``
  (CAM's actor vs the same; monitor only, never gating).
* ``retrieve`` (in ``propose``, after the pool is built): grounded action memory - the actions nearest to the actor's
  proto-action that CAM executed or Ornith proposed and the environment accepted, re-instantiated and passed through
  the agent's feasibility filter (authorization, interface, deadline, environment validator); refusals are counted
  by reason, never silently replaced.
* ``offer_slots`` (in ``_offer``): actor slots (Gumbel-top-k on the actor's logits over the not yet offered pool) and
  explore slots (Gumbel-top-k on ig_beta * IG); they replace policy-ranked walker / grounded slots, never backbone or
  skill slots; |C_t| is unchanged.
* ``score`` (in ``evaluate``): the actor over C_t and the pool, the latent search, pi_S, IG* (extras).
* ``mixture`` (in ``LCLController.select``): pi_S enters the ordinary policy with w_S = w_max level(search) x
  reliability (``w_fixed`` in matched evaluations) and LCL's probe mixture; mu stays exact.
* ``after_learn`` (in ``learn``): per-decision provider steps.
"""
from __future__ import annotations

import collections
import hashlib
import math
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .predict.lc import goal_text
from .predict.lcl import RestartBetting
from .predict.sl import (HEAD_ACTOR, HEAD_REWARD, PercentileNormaliser, RunningRMS, SLConfig, attach_sl_heads, bald,
                         exact_key, gumbel_top_k, r4, spec_compact, spec_from, transition_ig)
from .predict.sl_loss import SuperLearnerLoss
from .predict.sl_search import latent_search, search_policy

#: operations never kept in the action memory (run-specific arguments)
MEMORY_SKIP_OPS = ("skill.induce", "wait")


class SLState:
    """Non-neural superlearner state (agent JSON key ``superlearner``): return normaliser, information-gain scales,
    grounded action memory, counts, recent log. ``last`` / ``log`` refer to the run's decisions (cleared when a
    lifetime continues in a new run); the memory and the statistics carry over."""

    def __init__(self, c: SLConfig):
        self.c = c
        self.norm = PercentileNormaliser(c.ret_norm_rate, c.ret_norm_limit)
        self.ig_dyn, self.ig_con = RunningRMS(c.ig_rate), RunningRMS(c.ig_rate)
        self.memory: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
        self.counts: Dict[str, Any] = {}
        self.log: List[Dict[str, Any]] = []
        self.last: Dict[str, Any] = {}

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] = int(self.counts.get(key, 0)) + int(n)

    def count_failure(self, reason: str, n: int = 1) -> None:
        f = self.counts.setdefault("grounding_failures", {})
        f[reason] = int(f.get(reason, 0)) + int(n)

    def remember(self, a: Any, src: str, t: int) -> None:
        k = exact_key(a)
        d = self.memory.pop(k, None) or {"spec": spec_compact(a), "n": 0, "src": src}
        d["n"] = int(d.get("n", 0)) + 1
        d["t"] = int(t)
        if src == "executed":
            d["src"] = "executed"
        d["spec"].pop("action_id", None)
        d["spec"].pop("provenance", None)
        self.memory[k] = d
        while len(self.memory) > max(0, int(self.c.memory_size)):
            self.memory.popitem(last=False)                    # least recently used first

    def state_dict(self) -> Dict[str, Any]:
        return {"norm": self.norm.state_dict(), "ig_dyn": self.ig_dyn.state_dict(), "ig_con": self.ig_con.state_dict(),
                "memory": [[k, v] for k, v in self.memory.items()], "counts": self.counts, "log": self.log[-200:],
                "last": self.last}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        self.norm.load_state_dict(d.get("norm") or {})
        self.ig_dyn.load_state_dict(d.get("ig_dyn") or {})
        self.ig_con.load_state_dict(d.get("ig_con") or {})
        self.memory = collections.OrderedDict((str(k), dict(v)) for k, v in (d.get("memory") or []))
        self.counts = dict(d.get("counts") or {})
        self.log = list(d.get("log") or [])
        self.last = dict(d.get("last") or {})


class SuperLearner:
    def __init__(self, agent: Any, cfg: Any):
        self.a = agent
        self.c = SLConfig.from_cfg(cfg)
        self.lcl = getattr(agent, "lcl", None)
        if self.lcl is None:
            raise ValueError("superlearner.enabled needs lcl.enabled (the superlearner builds on LCL's values, betting "
                             "tests and selection)")
        self.seed = int(cfg.seed)
        self.heads = attach_sl_heads(agent.model, self.c, self.seed)
        self.actor, self.reward = self.heads[HEAD_ACTOR], self.heads[HEAD_REWARD]
        self.state = SLState(self.c)
        st = self.lcl.state
        for k in ("search", "actor"):                     # older LCL states load without them (fresh tests)
            if k not in st.tests:
                st.tests[k] = RestartBetting(alpha=st.c.bet_alpha)
        self.provider = SuperLearnerLoss(self.heads, self.lcl.heads, self.c, self.lcl._trajectories,
                                         transition=self._transition, depth=self._depth,
                                         scale=lambda: self.state.norm.scale(), lam=self.lam,
                                         gamma=self.lcl.c.gamma, w_ver=self.lcl.c.w_ver, seed=self.seed)
        self.cur: Dict[str, Any] = {}
        self.offer: Dict[str, Any] = {}
        self.updates = 0
        self._mem_emb: Dict[str, torch.Tensor] = {}
        self._mem_at = -10 ** 9
        self._items: Optional[List[Any]] = None
        self.pool: List[Any] = []

    # ------------------------------------------------------------------------------------------------ helpers
    def _transition(self) -> Any:
        heads = self.a.model.heads
        return heads["predict_transition"] if "predict_transition" in heads else None

    def _depth(self) -> int:
        """H = min(depth_max, the planner's measured horizon), raised to depth_min (STEVE weights decide how much an
        unreliable horizon counts)."""
        if not self.c.search or self._transition() is None:
            return 0
        planner = getattr(self.a, "planner", None)
        try:
            allowed = int(planner.controller.allowed()) if planner is not None else 1
        except Exception:  # noqa: BLE001
            allowed = 1
        return max(int(self.c.depth_min), min(int(self.c.depth_max), allowed))

    def lam(self) -> float:
        """lambda_t = lambda_0 max(f_min, 2^(-n / tau) (1 - level(search) x reliability)): the prior anchor decays with
        matured experience and with evidence for the search; a weak anchor remains."""
        st = self.lcl.state
        n = float(getattr(st, "r_n", 0))
        f = 2.0 ** (-n / max(float(self.c.prior_halflife), 1e-9)) * (1.0 - st.level("search") * st.reliab)
        return float(self.c.prior_weight) * max(float(self.c.prior_floor), f)

    def _gen(self, purpose: str) -> torch.Generator:
        """A generator seeded by (seed, decision number, purpose): draws are reproducible after a restore without
        checkpointing a generator state."""
        n = int(getattr(self.a, "n_decisions", 0))
        return torch.Generator().manual_seed(zlib.crc32(f"sl|{self.seed}|{n}|{purpose}".encode()) & 0x7FFFFFFF)

    def _goal(self) -> str:
        return self.a._goal_text()

    def _intention(self) -> Optional[str]:
        return (self.lcl.state.intention or {}).get("u")

    def _e_u(self) -> Optional[torch.Tensor]:
        u = self._intention()
        if not u:
            return None
        return self.a.model.encode_goals([goal_text(u)])

    def _core(self, items: Sequence[Any]) -> Any:
        m = self.a.model
        tok = m.tokenize([list(items)])
        return tok, m.core_forward(tok, None)

    def _z(self, out: Any, pad: torch.Tensor, e: torch.Tensor, e_g: torch.Tensor) -> torch.Tensor:
        m = self.a.model
        z = m.decision_latent(out.b, e, e_g)
        att = self.lcl.heads.get("lcl_attend")
        return z + att(e, out.h, pad) if att is not None else z

    @staticmethod
    def _dt(actions: Sequence[Any], dev: Any) -> torch.Tensor:
        return torch.tensor([max(float(getattr(getattr(a, "est_cost", None), "seconds", 1.0) or 1.0), 1.0)
                             for a in actions], device=dev)

    # ------------------------------------------------------------------------------------------------ memory
    def _side_effects(self, op: str) -> str:
        return (getattr(self.a, "tool_meta", {}).get(op) or ("", "external_write"))[1] or "external_write"

    def memorable(self, a: Any) -> bool:
        return (a.operation not in MEMORY_SKIP_OPS and not a.steps
                and self._side_effects(a.operation) != "external_write")

    def note_proposals(self, actions: Sequence[Any]) -> None:
        if not (self.c.memory and actions):
            return
        n = int(getattr(self.a, "n_decisions", 0))
        for a in actions:
            if self.memorable(a):
                self.state.remember(a, "proposed", n)

    def note_result(self, decision: Any, result: Any) -> None:
        from .contracts import ResultStatus
        if not self.c.memory or decision is None or result is None or result.status != ResultStatus.OK:
            return
        a = decision.chosen
        if self.memorable(a):
            self.state.remember(a, "executed", int(getattr(self.a, "n_decisions", 0)))
            self.state.count("memory_executed")

    @torch.no_grad()
    def _memory_embeddings(self, keys: Sequence[str]) -> torch.Tensor:
        n = int(getattr(self.a, "n_decisions", 0))
        if n - self._mem_at >= int(self.c.memory_refresh):        # the action encoder learns: refresh periodically
            self._mem_emb, self._mem_at = {}, n
        miss = [k for k in keys if k not in self._mem_emb]
        m = self.a.model
        for i in range(0, len(miss), 64):
            part = miss[i:i + 64]
            e, _ = m.encode_actions([[spec_from({**self.state.memory[k]["spec"], "action_id": f"mem{j}"})
                                      for j, k in enumerate(part)]])
            for j, k in enumerate(part):
                self._mem_emb[k] = e[0, j].detach()
        return torch.stack([self._mem_emb[k] for k in keys]) if keys else torch.zeros(0, int(m.d_model))

    def retrieve(self, items: Sequence[Any], b: torch.Tensor, pool: Sequence[Any], tools: Sequence[Any], now: float,
                 prefix: str) -> List[Any]:
        """Wolpertinger route (§3.2.3): the k_M memory entries nearest to the proto-action e_hat (cosine >= min_cos)
        that are not in the pool, re-instantiated (new action id, provenance ``memory``) and passed through the
        agent's feasibility filter and the environment's validator; refusals counted by reason."""
        c, st = self.c, self.state
        info: Dict[str, Any] = {"memory": len(st.memory), "retrieved": 0, "accepted": 0, "failures": {}}
        self.offer = {"memory": info}
        if not (c.memory and st.memory and c.memory_k > 0):
            return []
        t0 = time.perf_counter()
        a = self.a
        m = a.model
        with torch.no_grad():
            keys = list(st.memory)
            E = self._memory_embeddings(keys)
            e_hat = self.actor.proto_action(b.to(m.device), m.encode_goals([self._goal()]), self._e_u())[0]
            cos = F.cosine_similarity(E.to(e_hat.dtype), e_hat[None], dim=-1).double().cpu()
        have = {exact_key(x) for x in pool}
        have_ap = {a.approach_key(x) for x in pool} if callable(getattr(a, "approach_key", None)) else set()
        order = [i for i in torch.argsort(cos, descending=True).tolist() if float(cos[i]) >= c.memory_min_cos]
        picked: List[Any] = []
        for i in order:
            k = keys[i]
            if k in have:
                continue
            spec = st.memory[k]["spec"]
            x = spec_from({**spec, "action_id": "", "provenance": "memory"})
            if callable(getattr(a, "approach_key", None)) and a.approach_key(x) in have_ap:
                continue
            h = hashlib.sha256(f"{k}|memory".encode()).hexdigest()[:16]
            x.action_id = f"{prefix}_m{h}"
            picked.append((x, float(cos[i])))
            if len(picked) >= int(c.memory_k):
                break
        info["retrieved"] = len(picked)
        if not picked:
            info["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return []
        by_name = {t.name: t for t in tools}
        fails: Dict[str, int] = {}
        cand = []
        for x, cs in picked:
            t = by_name.get(x.operation)
            if t is None or not getattr(t, "available", True):
                fails["tool_unavailable"] = fails.get("tool_unavailable", 0) + 1
            elif str(getattr(t, "side_effects", "")) == "external_write":
                fails["external_write_excluded"] = fails.get("external_write_excluded", 0) + 1
            else:                                           # grounded in the tool as the environment describes it now
                x.modality = str(t.modality or x.modality)
                if not x.auth_scope and getattr(t, "auth_scope", ""):
                    x.auth_scope = t.auth_scope
                cand.append(x)
        invalid: Dict[str, int] = {}
        saved, a.validate_fn = a.validate_fn, None          # the filter without its fail-open fallback ...
        try:
            kept = a._feasible(list(cand), tools, now, invalid) if cand else []
        finally:
            a.validate_fn = saved
        for k_, v_ in invalid.items():
            fails[k_] = fails.get(k_, 0) + int(v_)
        # the filter keeps everything when every candidate fails its interface or deadline check (a fail-open meant for
        # the backbone's whole proposal set); a remembered action is judged on its own (review 2026-12-01)
        perm = set(a.task.interfaces) if a.task is not None and a.task.interfaces else set()
        deadline = a._deadline()
        own = []
        for x in kept:
            if perm and any(md not in perm and md != "internal" for md in [x.modality] + [y.modality for y in x.steps]):
                fails["interface_not_permitted"] = fails.get("interface_not_permitted", 0) + 1
            elif deadline is not None and float(x.est_cost.seconds) > max(deadline - now, 0.0):
                fails["exceeds_time_left"] = fails.get("exceeds_time_left", 0) + 1
            else:
                own.append(x)
        out = []
        for x in own:                                       # ... then the environment's validator, one by one
            errs: List[Any] = []
            if saved is not None:
                try:
                    errs = list(saved(x) or [])
                except Exception:  # noqa: BLE001
                    errs = []
            if errs:
                fails["validator_refused"] = fails.get("validator_refused", 0) + 1
            else:
                out.append(x)
        for r_, n_ in fails.items():
            st.count_failure(r_, n_)
        st.count("memory_retrieved", len(picked))
        st.count("memory_accepted", len(out))
        info.update(accepted=len(out), failures=fails, cos=[round(cs, 3) for _, cs in picked][:8],
                    ids=[x.action_id for x in out], ms=round((time.perf_counter() - t0) * 1000.0, 2))
        return out

    # ------------------------------------------------------------------------------------------------ offer
    def begin_offer(self, items: Sequence[Any]) -> None:
        self._items = list(items)

    @torch.no_grad()
    def _universe_scores(self, items: Sequence[Any], actions: Sequence[Any]) -> Dict[str, torch.Tensor]:
        """The actor's logits and the information gain IG over ``actions`` (one core pass, one transition call)."""
        a, m, c = self.a, self.a.model, self.c
        tok, out = self._core(items)
        e, _ = m.encode_actions([list(actions)])
        eO = m.encode_goals([self._goal()])
        z = self._z(out, tok.pad_mask, e, eO)
        n = len(actions)
        logits = self.actor.logits(z, torch.ones(1, n, dtype=torch.bool, device=z.device), out.b, self._e_u())[0]
        res = {"logits": logits.double().cpu()}
        tr = self._transition()
        q = torch.sigmoid(self.lcl.heads["lcl_value"](z[0])).double()                  # [n, J] value members
        con = bald(q).cpu()
        if tr is not None:
            zb = m.decision_latent(out.b, e, eO)[0]
            o = tr(zb, self._dt(actions, zb.device).to(zb.dtype), out.b.expand(n, -1))
            dyn = transition_ig(o.member_mean, o.member_log_var).cpu()
        else:
            dyn = torch.zeros(n, dtype=torch.float64)
        self.state.ig_dyn.update(dyn)
        self.state.ig_con.update(con)
        res["ig_dyn"], res["ig_con"] = dyn, con
        res["ig"] = dyn / self.state.ig_dyn.scale() + c.ig_w_consequence * con / self.state.ig_con.scale()
        return res

    def offer_slots(self, bb: Sequence[Any], pool: Sequence[Any], fixed: set, room: int
                    ) -> Tuple[List[int], List[int], Dict[str, Any]]:
        """(actor slot indices, explore slot indices into ``pool``, info). Keys l(a) + G_a and ig_beta IG(a) + G_a,
        G_a ~ Gumbel(0, 1) from the decision's seeded generator (sampling without replacement)."""
        c = self.c
        avail = [i for i in range(len(pool)) if i not in fixed]
        if room <= 0 or not avail or (c.actor_slots <= 0 and c.explore_slots <= 0):
            return [], [], {}
        t0 = time.perf_counter()
        items = self._items if self._items is not None else self.a._items()
        U = list(bb) + list(pool)
        with self.a._live():
            sc = self._universe_scores(items, U)
        nb = len(bb)
        lp, igp = sc["logits"][nb:], sc["ig"][nb:]
        self.cur_offer = {"ids": [x.action_id for x in U], "logits": sc["logits"], "ig": sc["ig"],
                          "ig_dyn": sc["ig_dyn"], "ig_con": sc["ig_con"]}
        gen = self._gen("offer")
        n_a = min(int(c.actor_slots), room, len(avail))
        act: List[int] = []
        keys_a: List[float] = []
        if n_a > 0:
            av = torch.tensor(avail)
            idx, keys, ok = gumbel_top_k(lp[av], torch.ones(len(avail), dtype=torch.bool), n_a, gen)
            act = [avail[int(i)] for i, v in zip(idx, ok) if bool(v)]
            keys_a = [float(k) for k, v in zip(keys, ok) if bool(v)]
        left = [i for i in avail if i not in set(act)]
        n_e = min(int(c.explore_slots), room - len(act), len(left))
        exp: List[int] = []
        keys_e: List[float] = []
        if n_e > 0:
            av = torch.tensor(left)
            idx, keys, ok = gumbel_top_k(float(c.ig_beta) * igp[av].double(), torch.ones(len(left), dtype=torch.bool),
                                         n_e, gen)
            exp = [left[int(i)] for i, v in zip(idx, ok) if bool(v)]
            keys_e = [float(k) for k, v in zip(keys, ok) if bool(v)]
        info = {"actor": [{"id": pool[i].action_id, "op": pool[i].operation, "key": round(k, 3),
                           "logit": round(float(lp[i]), 4)} for i, k in zip(act, keys_a)],
                "explore": [{"id": pool[i].action_id, "op": pool[i].operation, "key": round(k, 3),
                             "ig": round(float(igp[i]), 4)} for i, k in zip(exp, keys_e)],
                "pool": len(pool), "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "memory": self.offer.get("memory")}
        self.offer.update(slots=info)
        return act, exp, info

    # ------------------------------------------------------------------------------------------------ evaluate
    def _goals(self) -> Tuple[List[str], List[float]]:
        """G_t: the objective, the active intention and the open repertoire outcomes with the largest LCL weights
        (<= goals_max), weights as in LCL's utility U."""
        lc = self.lcl.c
        opts = list(self.lcl.open_now)
        u = self._intention()
        texts, ws = [self._goal()], [float(lc.w_obj)]
        if opts:
            w = {o: 1.0 / len(opts) for o in opts}
            if u in w:
                w = {o: 0.5 * v for o, v in w.items()}
                w[u] += 0.5
            order = sorted(opts, key=lambda o: (-w[o], -opts.index(o)))      # equal weights: the most recent first
            for o in order[:max(0, int(self.c.goals_max) - 1)]:
                texts.append(goal_text(o))
                ws.append(float(lc.w_rep) * w[o])
        return texts, ws

    def score(self, items: Sequence[Any], evals: Sequence[Any]) -> None:
        """The actor over C_t and the pool, the latent search over C_t, pi_S and IG* (candidate extras)."""
        c, a = self.c, self.a
        t0 = time.perf_counter()
        self.cur = {}
        cands = [e.action for e in evals]
        n = len(cands)
        if n == 0:
            return
        cid = {x.action_id for x in cands}
        ck = {exact_key(x) for x in cands}
        rest = [p for p in self.pool if p.action_id not in cid and exact_key(p) not in ck][:max(0, int(c.pool_log_max))]
        U = cands + rest
        m = a.model
        feas = torch.tensor([bool(e.feasible) for e in evals])
        if not bool(feas.any()):
            feas = torch.ones(n, dtype=torch.bool)
        sup, exp_sup = self.lcl.support(evals)
        cuda = torch.cuda.is_available() and str(getattr(m, "device", "cpu")).startswith("cuda")
        mem0 = torch.cuda.memory_allocated() if cuda else 0
        with torch.no_grad():
            tok, out = self._core(items)
            dev = out.b.device
            e_U, _ = m.encode_actions([U])
            texts, ws = self._goals()
            e_G = m.encode_goals(texts)
            e_u = self._e_u()
            z = self._z(out, tok.pad_mask, e_U, e_G[:1])
            logits = self.actor.logits(z, torch.ones(1, len(U), dtype=torch.bool, device=dev), out.b, e_u)[0]
            lc_ = logits[:n].double().cpu().masked_fill(~feas, float("-inf"))
            pi_actor = torch.softmax(lc_, -1)
            done = getattr(self.lcl, "done_keys", set()) or set()
            from .lcl_agent import action_key           # LCL's done_keys use its own key (operation + arguments)
            allowed = torch.tensor([action_key(x) not in done for x in U], device=dev)
            allowed[:n] &= feas.to(dev)
            depth = self._depth()
            nrm = self.state.norm
            scale = nrm.scale() if nrm.n > 0 else None      # no data yet: the root's own spread (sl_search)
            res = None if not c.search else latent_search(
                m, self.lcl.heads, self.actor, self.reward, self._transition(), b=out.b, h=out.h, pad=tok.pad_mask,
                e_A=e_U, dt_A=self._dt(U, dev), n_root=n, root_feas=feas, allowed=allowed, e_goals=e_G, w_goals=ws,
                w_ver=self.lcl.c.w_ver, gamma=self.lcl.c.gamma, depth=depth if c.search else 0, k_child=c.k_child,
                beta=c.beta_search, scale=scale, scale_limit=c.ret_norm_limit, var_floor=c.steve_var_floor, e_u=e_u,
                chunk_rows=c.chunk_rows,
                deep_actions=c.deep_actions, budget_ms=c.budget_ms, generator=self._gen("search"),
                root_logits=logits,
                ig_scales=(self.state.ig_dyn.scale(), self.state.ig_con.scale()),
                ig_w_consequence=c.ig_w_consequence, directed=bool(c.ig_directed))
        # the normaliser is updated with this decision's values before it scales them (DreamerV3's order). Search off
        # (arm S0): no pi_S - the actor learns by prior distillation only and acts through its slots
        if res is not None:
            nrm.update(res.q_hat.cpu()[feas])
        scale = nrm.scale()
        pol = search_policy(res, pi_actor, sup, feas, c.beta_search, c.kappa, scale) if res is not None else None
        # IG over C_t: IG* from the search's first level, else the pool's IG computed for the offer
        ig = ig_x = None
        if res is not None and res.ig_star is not None:
            ig = res.ig_star.cpu()
            ig_x = res.ig_dyn_star.cpu() if res.ig_dyn_star is not None else None
        else:
            co = getattr(self, "cur_offer", None) or {}
            pos = {i_: j for j, i_ in enumerate(co.get("ids", []))}
            if co and all(x.action_id in pos for x in cands):
                ig = torch.tensor([float(co["ig"][pos[x.action_id]]) for x in cands], dtype=torch.float64)
                if co.get("ig_dyn") is not None:
                    ig_x = torch.tensor([float(co["ig_dyn"][pos[x.action_id]]) for x in cands], dtype=torch.float64)
        top = torch.argsort(logits[n:].double().cpu(), descending=True)[:16].tolist() if len(rest) else []
        pi_U = torch.softmax(logits.double().cpu(), -1)
        st = self.lcl.state
        self.cur = {
            "n": n, "pi_s": pol["pi_s"] if pol else None, "pi_actor": pi_actor, "ig": ig, "ig_explore": ig_x,
            "pool_specs": [spec_compact(x) for x in rest],
            "diag": {"pool": len(self.pool), "universe": len(U), "goals": [{"text": t, "w": round(w, 4)}
                                                                            for t, w in zip(texts, ws)],
                     "pi_actor": r4(pi_actor, 6), "pi_search": r4(pol["pi_s"], 6) if pol else None,
                     "actor_top_pool": [{"id": rest[i].action_id, "op": rest[i].operation,
                                         "p": round(float(pi_U[n + i]), 4)} for i in top],
                     "search": {"depth": res.depth, "depth_target": res.depth_target, "k_child": res.k_child,
                                "rows": res.rows, "ms": round(res.ms, 1), "skipped": res.skipped,
                                "steve_w": r4(res.steve_w[feas.to(res.steve_w.device)].mean(0)),
                                "q_hat": r4(res.q_hat), "sigma_q": r4(res.sigma_q), "adv": r4(pol["adv"]),
                                "adv_gated": r4(pol["adv_gated"]), "t_means": [r4(x) for x in res.t_means.T],
                                "scale": round(scale, 5), "beta": c.beta_search, "kappa": c.kappa}
                     if res is not None else {"off": True},
                     "ig": r4(res.ig) if res is not None and res.ig is not None else None, "ig_star": r4(ig),
                     "support": r4(sup) if sup is not None else None,
                     "levels": {"search": round(st.level("search"), 4), "actor": round(st.level("actor"), 4)},
                     "lambda": round(self.lam(), 4), "offer": self.offer.get("slots"),
                     "memory": self.offer.get("memory"),
                     "gpu": {"alloc_before_gb": round(mem0 / 2 ** 30, 3),
                             "alloc_after_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 3),
                             "process_peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
                     if cuda else None},
            "search_s": time.perf_counter() - t0}
        for i, e in enumerate(evals):
            e.extras["sl_logit"] = float(logits[i])
            e.extras["sl_pi_actor"] = float(pi_actor[i])
            if pol is not None:
                e.extras["sl_pi_search"] = float(pol["pi_s"][i])
                if math.isfinite(float(res.q_hat[i])):
                    e.extras["sl_q_hat"] = float(res.q_hat[i])
            if ig is not None and math.isfinite(float(ig[i])):
                e.extras["sl_ig"] = float(ig[i])

    # ------------------------------------------------------------------------------------------------ select
    def explore_signal(self, n: int) -> Optional[List[float]]:
        """IG* over the offered candidates: one (averaged) epistemic signal of LCL's exploratory values."""
        cur = self.cur if self.cur.get("n") == n else {}
        ig = cur.get("ig_explore")                       # the transition ensemble's part: LCL adds the value ensemble's
        if not self.c.ig_signal or ig is None or len(ig) != n:   # disagreement itself (no double counting)
            return None
        vals = [float(x) for x in ig]
        if not all(math.isfinite(x) for x in vals):
            fin = [x for x in vals if math.isfinite(x)]
            if not fin:
                return None
            lo = min(fin)
            vals = [x if math.isfinite(x) else lo for x in vals]
        return vals

    def weight(self) -> float:
        st = self.lcl.state
        w = float(self.c.w_fixed) if self.c.w_fixed >= 0 else float(self.c.w_max) * st.level("search") * st.reliab
        return min(1.0, max(0.0, w))                      # a mixture weight: pi_o stays a distribution

    def mixture(self, evals: Sequence[Any], feas: torch.Tensor) -> Optional[Dict[str, Any]]:
        """pi_S and pi_theta(. | C_t) on LCL's feasible support, the weight of pi_S in the ordinary policy, and the
        diagnostics; None without a score for this candidate set."""
        cur = self.cur if self.cur.get("n") == len(evals) else None
        if cur is None:
            return None
        f = feas.double()
        pa = cur["pi_actor"].double() * f
        if float(pa.sum()) <= 0:
            return None
        pa = pa / pa.sum()
        ps = None
        if cur.get("pi_s") is not None:
            ps = cur["pi_s"].double() * f
            ps = ps / ps.sum() if float(ps.sum()) > 0 else None
        w = self.weight() if ps is not None else 0.0
        diag = dict(cur["diag"])
        diag.update(w_search=round(w, 4), pi_search=r4(ps, 6) if ps is not None else None, pi_actor=r4(pa, 6),
                    probe=bool(self.c.probe and ps is not None))
        return {"pi_s": ps, "pi_actor": pa, "w": w, "diag": diag}

    def after_select(self, decision: Any) -> None:
        """The logged pool (reanalysis and the actor's rows survive in the store), counts and the recent log."""
        cur = self.cur if self.cur.get("n") == len(decision.candidates) else {}
        if cur:
            decision.diagnostics["sl_pool"] = cur.get("pool_specs") or []
        st = self.state
        st.count("decisions")
        lc = ((decision.diagnostics.get("selection") or {}).get("lcl") or {}) if isinstance(
            decision.diagnostics, dict) else {}
        sl = lc.get("sl") or {}
        org = (decision.diagnostics.get("offer") or {}).get("origins") or []
        ci = int(decision.chosen_index)
        origin = org[ci] if ci < len(org) else ""
        if origin in ("actor", "explore", "memory") or decision.chosen.provenance == "memory":
            st.count("executed_" + (origin or "memory"))
        st.last = {"d": decision.decision_id, "mode": lc.get("mode"), "origin": origin,
                   "depth": (sl.get("search") or {}).get("depth"), "w": sl.get("w_search")}
        st.log = (st.log + [st.last])[-200:]
        self.cur = {}
        self.pool = []
        self.offer = {}
        self.cur_offer = {}
        self._items = None

    # ------------------------------------------------------------------------------------------------ learn
    def after_learn(self, budget_s: float) -> List[Any]:
        if not (self.c.learn and self.a.settings.learning) or self.c.steps_per_decision <= 0:
            return []
        ups = self.a.learner.run_providers([self.provider.name], self.c.steps_per_decision, budget_s=budget_s,
                                           trigger="superlearner per-decision")
        self.updates += sum(1 for u in ups if u.param_groups)
        return ups

    def probe(self, model: Any, batch: Any, store: Any) -> Dict[str, torch.Tensor]:
        """Retention probe: the actor's probabilities on the learner's fixed probe batch (drift is visible)."""
        with torch.no_grad():
            mask = batch.a_mask.bool()
            lg = self.actor.logits(batch.z, mask, batch.b).masked_fill(~mask, float("-inf"))
            p = torch.softmax(lg.double(), -1)
            return {"sl_actor_probs": torch.nan_to_num(p, nan=0.0).detach()}

    # ------------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        return {**self.state.state_dict(), "updates": self.updates}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        self.state.load_state_dict(d)
        self.updates = int(d.get("updates", 0))

    def restore_pending_info(self, sl_diag: Dict[str, Any], n: int) -> Dict[str, Any]:
        out = {}
        for key, src in (("pi_s", "pi_search"), ("pi_actor", "pi_actor")):
            v = sl_diag.get(src)
            if isinstance(v, list) and len(v) == n and all(x is not None for x in v):
                out[key] = [float(x) for x in v]
        return out
