"""cam_live.predict.sl_loss — learner provider ``superlearner`` (docs/SUPERLEARNER.md §3.4): search -> actor, and the
one-step reward head on real consequences only.

Per replayed decision i (its stored context, offered set C_i, logged pool P_i):

    L_KL,i    = sum_{a in C_i} pi_S,i(a) [log pi_S,i(a) - log pi_theta(a | C_i)]      (Sampled MuZero, renormalised)
    L_prior,i = KL(pi_L,i || pi_theta(. | C_i))                                     (decaying prior distillation)
    L_H,i     = -H(pi_theta(. | C_i))
    L_proto,i = 1 - cos(e_hat_i, sg[sum_a pi_S,i(a) e_a])
    L_imag    = mean over depth-1 imagined nodes KL(wbar_n || pi_theta(. | S_n))      (the actor at imagined beliefs)
    L_rew     = BCE(r_g(z_i(a_i)), y_g,i),  y_O = verified objective reward, y_u = 1[u produced here] (HER)

pi_S,i is reanalysed with the current networks (MuZero Reanalyze: no gradient, shallower, K' smaller); the newest
decision uses its decision-time pi_S. The actor's inputs are detached at z and b (``actor_grad_core`` false): its
losses move the actor only; ``predict_policy`` and R_psi are not in its graph. L_rew is a real-consequence loss and,
like ``lcl``, reaches the core. Imagined values enter only the actor's targets: no critic, reward, outcome or evidence
target is computed from them.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .lc import goal_text
from .lcl import first_achieved, read_trajectory
from .sl import SLConfig, exact_key, kl_on_set, set_log_softmax, spec_from
from .sl_search import latent_search, search_policy


def _norm_on(p: Optional[Sequence[Any]], feas: Sequence[bool]) -> Optional[List[float]]:
    if p is None or len(p) != len(feas):
        return None
    v = [max(0.0, float(x)) if (f and x is not None and math.isfinite(float(x))) else 0.0 for x, f in zip(p, feas)]
    s = sum(v)
    return [x / s for x in v] if s > 0 else None


class SuperLearnerLoss:
    """Provider ``superlearner`` (frequent timescale; reads its own trajectories, so ``uses_batch`` is False)."""

    timescale = "frequent"
    uses_batch = False
    needs_latents = False
    adapter_grad = False
    carries_lifetime = False

    def __init__(self, heads: Dict[str, Any], lcl_heads: Dict[str, Any], c: SLConfig, trajectories: Callable,
                 *, transition: Callable[[], Any] = lambda: None, depth: Callable[[], int] = lambda: 1,
                 scale: Callable[[], float] = lambda: 0.05, lam: Callable[[], float] = lambda: 1.0,
                 gamma: float = 0.9, w_ver: float = 1.0, seed: int = 0):
        self.name = "superlearner"
        self.heads, self.lcl_heads, self.c = heads, lcl_heads, c
        self.weight = float(c.weight)
        self.trajectories = trajectories           # callable: () -> [(objective_id, [records in order])], newest last
        self.transition, self.depth, self.scale, self.lam = transition, depth, scale, lam
        self.gamma, self.w_ver = float(gamma), float(w_ver)
        self.rng = random.Random(f"sl:{seed}")
        self.seed = int(seed)
        self.steps = 0
        self.last: Dict[str, float] = {}

    def eligible(self, record: Any) -> bool:
        return getattr(record, "result", None) is not None

    def state_dict(self) -> Dict[str, Any]:
        return {"steps": self.steps, "rng": list(self.rng.getstate()[1]), "rng_v": self.rng.getstate()[0]}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.steps = int(d.get("steps", 0))
        try:
            self.rng.setstate((d["rng_v"], tuple(d["rng"]), None))
        except Exception:  # noqa: BLE001 — a fresh stream is fine
            pass

    # ------------------------------------------------------------------------------------------------ sampling
    def _sample(self) -> List[Tuple[List[Any], List[Any], int]]:
        """The newest decision always; ``recent_share`` from the current / previous objective; the rest from all of
        LCL's objectives (mechanism-relevant replay mixed with retention)."""
        trajs = [(oid, recs) for oid, recs in (self.trajectories() or []) if recs][-self.c.max_objectives:]
        pools = []
        for _, recs in trajs:
            recs = [r for r in recs if getattr(r, "decision", None) is not None and r.result is not None
                    and r.decision.candidates]
            if recs:
                pools.append((recs, read_trajectory(recs)))
        if not pools:
            return []
        B = max(1, int(self.c.batch))
        recent = pools[-2:]
        out = [(pools[-1][0], pools[-1][1], len(pools[-1][1]) - 1)]
        n_recent = int(round(self.c.recent_share * B)) if len(pools) > 2 else B
        while len(out) < n_recent:
            recs, steps = recent[self.rng.randrange(len(recent))]
            out.append((recs, steps, self.rng.randrange(len(steps))))
        while len(out) < B:
            recs, steps = pools[self.rng.randrange(len(pools))]
            out.append((recs, steps, self.rng.randrange(len(steps))))
        return out

    @staticmethod
    def row_data(recs: Sequence[Any], steps: Sequence[Any], t: int) -> Dict[str, Any]:
        """What the losses read of one stored decision: C_i (+ feasibility), the logged pool, the logged policies
        (pi_S, pi_L / p_base, support), goals and intention, and the actions already verified in the objective."""
        rec = recs[t]
        dec = rec.decision
        cands = [cv.action for cv in dec.candidates]
        nC = len(cands)
        pr = list(dec.probabilities or [])
        feas = [bool(cv.feasible) and (float(pr[i]) > 0 if len(pr) == nC else True)
                for i, cv in enumerate(dec.candidates)]
        if not any(feas):
            feas = [True] * nC
        diag = dec.diagnostics if isinstance(dec.diagnostics, dict) else {}
        sel = diag.get("selection") if isinstance(diag.get("selection"), dict) else {}
        lc = sel.get("lcl") if isinstance(sel.get("lcl"), dict) else {}
        sl = lc.get("sl") if isinstance(lc.get("sl"), dict) else {}
        keys = {exact_key(a) for a in cands}
        pool = []
        for d in diag.get("sl_pool") or []:
            try:
                a = spec_from(d)
            except Exception:  # noqa: BLE001 — an unreadable logged spec is skipped
                continue
            k = exact_key(a)
            if k not in keys:
                keys.add(k)
                pool.append(a)
        goals = [(str(g.get("text")), float(g.get("w", 1.0))) for g in (sl.get("goals") or [])
                 if isinstance(g, dict) and g.get("text")]
        if not goals:
            goals = [(rec.goal_text, 1.0)]
        done = {exact_key(recs[k].decision.chosen) for k in range(t) if steps[k].new}
        return {"rec": rec, "cands": cands, "feas": feas, "pool": pool, "chosen": int(dec.chosen_index),
                "pi_s": _norm_on(sl.get("pi_search"), feas),
                "pi_l": _norm_on(lc.get("pi_learned"), feas) or _norm_on(lc.get("p_base"), feas),
                "support": lc.get("support") if isinstance(lc.get("support"), list) and
                len(lc.get("support")) == nC else None,
                "goals": goals, "intention": lc.get("intention"), "done": done}

    # ------------------------------------------------------------------------------------------------ loss
    def loss(self, model: Any, batch: Any, store: Any) -> Tuple[Optional[Tensor], Dict[str, float]]:
        c = self.c
        # validation (no gradient): the actor's KL to moving targets is not a held-out prediction loss and must not
        # gate promotion; its drift is measured by the ``sl_actor`` retention probe
        if not c.learn or not torch.is_grad_enabled():
            return None, {}
        rows = self._sample()
        if not rows:
            return None, {}
        actor, reward = self.heads["sl_actor"], self.heads["sl_reward"]
        att = self.lcl_heads.get("lcl_attend")
        dev = model.device
        data = [self.row_data(recs, steps, t) for recs, steps, t in rows]
        B = len(data)
        recs_t = [d["rec"] for d in data]
        tok = model.tokenize([store.items(r.context_item_refs) for r in recs_t])
        out = model.core_forward(tok, None)
        pad = tok.pad_mask

        def zlat(b: Tensor, h: Tensor, p: Tensor, e_a: Tensor, e_g: Tensor) -> Tensor:
            z = model.decision_latent(b, e_a, e_g)
            return z + att(e_a, h, p) if att is not None else z
        metrics: Dict[str, float] = {"rows": float(B)}
        loss: Optional[Tensor] = None
        # ---- one-step reward head: executed decisions with matured verified answers only (real consequences)
        if c.w_reward > 0:
            gr, yr, mr = [], [], []
            for (recs, steps, t), d in zip(rows, data):
                fut = first_achieved(steps, t)
                if c.her_ratio > 0 and fut and self.rng.random() < c.her_ratio:
                    j, u = fut[self.rng.randrange(len(fut))]
                    gr.append(goal_text(u))
                    yr.append(1.0 if j == t else 0.0)
                else:
                    gr.append(d["rec"].goal_text)
                    yr.append(float(steps[t].r_obj))
                mr.append(steps[t].new is not None)
            m = torch.tensor(mr, device=dev)
            if bool(m.any()):
                e_ch, _ = model.encode_actions([[d["rec"].decision.chosen] for d in data])
                zr = zlat(out.b, out.h, pad, e_ch, model.encode_goals(gr))[:, 0]
                rl = reward(zr)                                                            # [B, Jr] logits
                y = torch.tensor(yr, dtype=rl.dtype, device=dev).clamp(0, 1).unsqueeze(-1).expand_as(rl)
                l_rew = F.binary_cross_entropy_with_logits(rl[m], y[m])
                loss = c.w_reward * l_rew
                metrics.update(reward_bce=float(l_rew.detach()), reward_rows=float(m.sum()),
                               reward_y=float(y[m].mean()))
        # ---- the actor: inputs detached at z and b
        U = [d["cands"] + d["pool"] for d in data]
        nU = [len(u) for u in U]
        e_O = model.encode_goals([d["rec"].goal_text for d in data])
        intents = [d["intention"] for d in data]
        e_u = torch.zeros_like(e_O)
        iu = [i for i, u in enumerate(intents) if u]
        if iu:
            with torch.no_grad():
                e_u[iu] = model.encode_goals([goal_text(intents[i]) for i in iu]).to(e_u.dtype)
        grad_core = bool(c.actor_grad_core)
        with torch.set_grad_enabled(grad_core):
            e_U, mU = model.encode_actions(U)
            bb = out.b if grad_core else out.b.detach()
            hh = out.h if grad_core else out.h.detach()
            z_U = zlat(bb, hh, pad, e_U, e_O if grad_core else e_O.detach())
        mU = mU.bool()
        logits = actor.logits(z_U, mU, bb, e_u)                                            # [B, NU]
        NUm = int(e_U.shape[1])
        cmask = torch.zeros(B, NUm, dtype=torch.bool, device=dev)
        for i, d in enumerate(data):
            cmask[i, :len(d["cands"])] = torch.tensor(d["feas"], device=dev)
        lpC = set_log_softmax(logits, cmask)
        pC = torch.exp(lpC).masked_fill(~cmask, 0.0)
        # ---- targets: reanalysed pi_S (no gradient), the decision-time one for the newest decision
        tgt = torch.zeros(B, NUm, dtype=torch.float64, device=dev)
        has_t = [False] * B
        nodes: List[Tuple[int, Dict[str, Tensor]]] = []
        n_re = 0
        transition = self.transition()
        if c.search and (c.reanalyse or any(d["pi_s"] is not None for d in data)):
            with torch.no_grad():
                for i, d in enumerate(data):
                    nC = len(d["cands"])
                    feas = torch.tensor(d["feas"], device=dev)
                    if i == 0 and d["pi_s"] is not None:
                        tgt[i, :nC] = torch.tensor(d["pi_s"], dtype=torch.float64, device=dev)
                        has_t[i] = True
                    if not c.reanalyse:
                        if not has_t[i] and d["pi_s"] is not None:
                            tgt[i, :nC] = torch.tensor(d["pi_s"], dtype=torch.float64, device=dev)
                            has_t[i] = True
                        continue
                    k = nU[i]
                    gt = [g for g, _ in d["goals"]][:max(1, int(c.goals_max))]
                    gw = [w for _, w in d["goals"]][:len(gt)]
                    allowed = torch.tensor([exact_key(a) not in d["done"] for a in U[i]], device=dev)
                    allowed[:nC] &= feas
                    dt = torch.tensor([max(float(getattr(a.est_cost, "seconds", 1.0) or 1.0), 1.0) for a in U[i]],
                                      device=dev)
                    res = latent_search(
                        model, self.lcl_heads, actor, reward, transition, b=out.b[i:i + 1].detach(),
                        h=out.h[i:i + 1].detach(), pad=pad[i:i + 1], e_A=e_U[i:i + 1, :k].detach(), dt_A=dt,
                        n_root=nC, root_feas=feas, allowed=allowed, e_goals=model.encode_goals(gt), w_goals=gw,
                        w_ver=self.w_ver, gamma=self.gamma, depth=min(int(c.reanalyse_depth), int(self.depth())),
                        k_child=int(c.reanalyse_k), beta=c.beta_search, scale=float(self.scale()),
                        var_floor=c.steve_var_floor, e_u=e_u[i:i + 1] if intents[i] else None,
                        chunk_rows=c.chunk_rows, deep_actions=c.deep_actions, budget_ms=c.budget_ms,
                        generator=torch.Generator().manual_seed(self.seed * 1000003 + self.steps * 101 + i),
                        root_logits=logits[i, :k].detach(), directed=False)
                    n_re += 1
                    if not has_t[i]:
                        sup = torch.tensor(d["support"], dtype=torch.float64) if d["support"] is not None else None
                        pol = search_policy(res, pC[i, :nC].detach().double(), sup, feas, c.beta_search, c.kappa,
                                            float(self.scale()))
                        tgt[i, :nC] = pol["pi_s"].to(dev)
                        has_t[i] = True
                    if res.nodes:
                        nodes.append((i, res.nodes))
        metrics["reanalysed"] = float(n_re)
        rows_t = torch.tensor(has_t, device=dev)
        l_actor = None
        if bool(rows_t.any()):
            l_kl = kl_on_set(tgt, logits, cmask)[rows_t].mean()
            l_actor = l_kl
            metrics["kl"] = float(l_kl.detach())
            with torch.no_grad():
                agree = (tgt.masked_fill(~cmask, -1).argmax(-1) == pC.masked_fill(~cmask, -1).argmax(-1))[rows_t]
            metrics["top1_agree"] = float(agree.double().mean())
        # decaying prior distillation towards LCL's full-authority policy (else Ornith's calibrated base)
        lam = float(self.lam())
        pl = torch.zeros(B, NUm, dtype=torch.float64, device=dev)
        has_p = [False] * B
        for i, d in enumerate(data):
            if d["pi_l"] is not None:
                pl[i, :len(d["cands"])] = torch.tensor(d["pi_l"], dtype=torch.float64, device=dev)
                has_p[i] = True
        rows_p = torch.tensor(has_p, device=dev)
        if lam > 0 and bool(rows_p.any()):
            l_prior = kl_on_set(pl, logits, cmask)[rows_p].mean()
            l_actor = lam * l_prior if l_actor is None else l_actor + lam * l_prior
            metrics["prior_kl"] = float(l_prior.detach())
        metrics["lambda"] = lam
        ent = -(pC * lpC.masked_fill(~cmask, 0.0)).sum(-1)
        metrics["entropy"] = float(ent.detach().mean())
        if c.entropy > 0 and l_actor is not None:
            l_actor = l_actor - c.entropy * ent.mean()
        # proto-action: towards the search policy's expected action embedding (retrieval from the action memory)
        if c.w_proto > 0 and bool(rows_t.any()):
            e_hat = actor.proto_action(bb, e_O.detach(), e_u)
            with torch.no_grad():
                tau = (tgt.to(e_U.dtype).unsqueeze(-1) * e_U.detach()).sum(1)
            cos = F.cosine_similarity(e_hat[rows_t], tau[rows_t], dim=-1)
            l_proto = (1.0 - cos).mean()
            l_actor = l_proto * c.w_proto if l_actor is None else l_actor + c.w_proto * l_proto
            metrics["proto"] = float(l_proto.detach())
        # the actor at imagined beliefs (depth-1 nodes of the reanalysed searches)
        if c.w_imag > 0 and nodes:
            parts = []
            for i, nd in nodes:
                k = nU[i]
                R = int(nd["b"].shape[0])
                take = list(range(R))
                if R > int(c.imag_nodes):
                    take = sorted(self.rng.sample(take, int(c.imag_nodes)))
                ti = torch.tensor(take, device=dev)
                bn, S, valid, wbar = nd["b"][ti], nd["S"][ti], nd["valid"][ti], nd["wbar"][ti]
                r = int(bn.shape[0])
                with torch.no_grad():
                    za = att(e_U[i:i + 1, :k], out.h[i:i + 1].detach(), pad[i:i + 1]) if att is not None else None
                    zn = model.decision_latent(bn, e_U[i, :k].detach().expand(r, -1, -1), e_O[i].detach().expand(r, -1))
                    if za is not None:
                        zn = zn + za
                ln = actor.logits(zn, torch.ones(r, k, dtype=torch.bool, device=dev), bn,
                                  e_u[i:i + 1].expand(r, -1) if intents[i] else None)
                parts.append(kl_on_set(wbar, ln.gather(-1, S), valid).mean())
            if parts:
                l_imag = torch.stack(parts).mean()
                l_actor = c.w_imag * l_imag if l_actor is None else l_actor + c.w_imag * l_imag
                metrics["imag_kl"] = float(l_imag.detach())
        if l_actor is not None:
            loss = l_actor if loss is None else loss + l_actor
            metrics["actor"] = float(l_actor.detach())
        self.steps += 1
        self.last = dict(metrics)
        return loss, metrics
