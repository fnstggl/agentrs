"""cam_live.predict.sl_search — sampled latent search over CAM's learned model (docs/SUPERLEARNER.md §3.3).

A Sampled-MuZero search expanded breadth-limited in batched tensors (no sequential MCTS; LightZero's pUCT traversal
is not reused - at depth <= 3 a level-by-level expansion is exact and fast):

* root R = the feasible offered candidates C_t; every root action is imagined under every transition member m
  (``predict_transition``, randomised priors; member means, no aleatoric noise): b_1^{a,m};
* at each imagined node the actor re-samples K' actions without replacement (Gumbel-top-k on its logits at the
  imagined belief, over the pool minus the actions already used on the path and minus those whose verified change
  already happened); each row keeps its transition member;
* values per goal g (objective, intention, open repertoire outcomes): LCL's value members Q_g^j, the one-step reward
  head r_g^j (``sl_reward``); inner nodes back up r + gamma V_child, a node's value is the improved-policy-weighted
  mean over its sampled set (Gumbel-MuZero's improved policy restricted to the sampled set, self-normalised);
* root targets per horizon h = 0..H (tree truncated at depth h), combined by inverse member variance (STEVE): an
  unreliable model's members disagree and its horizons get no weight - the search then reduces to LCL's values.

Everything here is computed without gradient and is ``imagined``: the caller uses it for the actor's targets and for
exploration only, never as a label of a critic, reward, outcome or evidence.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor

from .sl import bald, gumbel_top_k, set_log_softmax, steve_combine, transition_ig

#: latents per chunk = chunk_rows x LATENTS_PER_ROW (bounds the transient memory of the trunk and the actor)
LATENTS_PER_ROW = 16


@dataclass
class SearchResult:
    q_hat: Tensor                         # [N_root] combined value (nan where infeasible)
    sigma_q: Tensor                       # [N_root] its uncertainty
    t_means: Tensor                       # [N_root, H+1] mean target per horizon
    steve_w: Tensor                       # [N_root, H+1] inverse-variance weights
    depth: int                            # levels actually expanded
    depth_target: int                     # levels requested (min(depth_max, measured horizon))
    k_child: int
    rows: int                             # imagined node rows over all levels
    ms: float
    skipped: str = ""                     # why a deeper level was not expanded (budget), "" otherwise
    ig: Optional[Tensor] = None           # [N_root] IG at the root (scaled)
    ig_star: Optional[Tensor] = None      # [N_root] IG* = IG + gamma mean_m max IG at the next imagined step
    ig_dyn_star: Optional[Tensor] = None  # [N_root] IG* of the transition ensemble alone (LCL's exploration signal:
                                          # LCL supplies the value ensemble's disagreement itself)
    nodes: Dict[str, Tensor] = field(default_factory=dict)   # depth-1 nodes: b, S, valid, wbar (actor's loss)
    is_skill: Optional[List[bool]] = None  # root actions that are skills (procedures hook, phase 2)
    imagined: bool = True                 # model output, never an observation or a label


def _chunks(n: int, per: int):
    per = max(1, int(per))
    for i in range(0, n, per):
        yield i, min(n, i + per)


def _latent(model: Any, b: Tensor, e: Tensor, g: Tensor, za: Optional[Tensor]) -> Tensor:
    z = model.decision_latent(b, e, g)
    return z + za if za is not None else z


@torch.no_grad()
def latent_search(model: Any, lcl_heads: Dict[str, Any], actor: Any, reward: Any, transition: Any, *,
                  b: Tensor, h: Tensor, pad: Tensor, e_A: Tensor, dt_A: Tensor, n_root: int, root_feas: Tensor,
                  allowed: Tensor, e_goals: Tensor, w_goals: Sequence[float], w_ver: float, gamma: float, depth: int,
                  k_child: int, beta: float, scale: Optional[float], var_floor: float = 1e-4,
                  e_u: Optional[Tensor] = None, scale_limit: float = 0.05,
                  chunk_rows: int = 512, deep_actions: int = 32, budget_ms: float = 1500.0,
                  generator: Optional[torch.Generator] = None, root_logits: Optional[Tensor] = None,
                  ig_scales: Optional[Sequence[float]] = None, ig_w_consequence: float = 1.0,
                  directed: bool = True) -> SearchResult:
    """b [1, D], h [1, T, D], pad [1, T]: the decision's belief and core token states; e_A [1, NA, D] the action
    universe (the first ``n_root`` are the offered candidates C_t, the rest the pool), dt_A [NA] seconds; root_feas
    [n_root]; allowed [NA]: actions imagined nodes may re-sample; e_goals [G, D] (goal 0 = the objective) with
    weights w_goals; e_u [1, D] the active intention (actor input) or None. ``root_logits`` [NA]: the actor's logits
    at the root (computed when None). ``ig_scales``: (s_dyn, s_con) running scales of the information-gain terms.
    ``scale``: the return normaliser's S for the node policies; None (no data yet): the P95 - P5 spread of the root's
    model-free targets T_0, at least ``scale_limit``."""
    t0 = time.perf_counter()
    dev = b.device
    NA, D = int(e_A.shape[1]), int(b.shape[-1])
    G = int(e_goals.shape[0])
    wg = torch.tensor([float(x) for x in w_goals], dtype=torch.float64, device=dev)
    att = lcl_heads.get("lcl_attend")
    za = att(e_A, h, pad)[0] if att is not None else None                                # [NA, D] root read-out
    vh, verh = lcl_heads["lcl_value"], lcl_heads["lcl_verified"]
    eO = e_goals[:1]
    per = max(1, int(chunk_rows)) * LATENTS_PER_ROW
    s_dyn, s_con = (ig_scales or (1.0, 1.0))
    # ---- root: values of every offered candidate (no model)
    zr = [_latent(model, b, e_A[:, :n_root], e_goals[g:g + 1], None if za is None else za[:n_root][None])[0]
          for g in range(G)]                                                             # G x [n_root, D]
    Q0 = torch.stack([torch.sigmoid(vh(z)) for z in zr], 1).double()                    # [n_root, G, J]
    R0 = torch.stack([torch.sigmoid(reward(z)) for z in zr], 1).double()                # [n_root, G, Jr]
    pver = torch.sigmoid(verh(zr[0])[:, 0]).double()                                     # [n_root]
    J = Q0.shape[-1]

    def pair(r: Tensor) -> Tensor:                    # reward members paired with value members (else their mean)
        return r if r.shape[-1] == J else r.mean(-1, keepdim=True).expand(*r.shape[:-1], J)
    R0 = pair(R0)
    T0 = (wg.view(1, G, 1) * Q0).sum(1) + float(w_ver) * pver[:, None]                    # [n_root, J]
    if scale is None:
        m0 = T0.mean(-1)[root_feas.to(dev)]
        sp = float(torch.quantile(m0, 0.95) - torch.quantile(m0, 0.05)) if m0.numel() > 1 else 0.0
        scale = max(float(scale_limit), sp)
    if root_logits is None:
        zA = _latent(model, b, e_A, eO, None if za is None else za[None])
        root_logits = actor.logits(zA, torch.ones(1, NA, dtype=torch.bool, device=dev), b, e_u)[0]
    root_logits = root_logits.to(dev)
    F_ = torch.nonzero(root_feas.to(dev), as_tuple=False).flatten()
    nF = int(F_.numel())
    targets: List[Tensor] = [T0]
    nodes: Dict[str, Tensor] = {}
    ig = ig_star = ig_dyn = ig_dyn_star = None
    depth = max(0, int(depth))
    if nF == 0 or transition is None:
        depth = 0
    rows_total = 0
    depth_eff = 0
    skipped = ""
    if depth > 0:
        M = int(transition.n_members)
        zbar = model.decision_latent(b, e_A[:, F_], eO)[0]                                  # [nF, D] plain trunk
        out = transition(zbar, dt_A[F_].to(zbar.dtype), b.expand(nF, D))
        ig_dyn0 = transition_ig(out.member_mean, out.member_log_var)                        # [nF]
        ig_con0 = bald(Q0[F_, 0, :])                                                       # [nF]
        ig = torch.full((n_root,), float("nan"), dtype=torch.float64, device=dev)
        ig[F_] = ig_dyn0 / s_dyn + float(ig_w_consequence) * ig_con0 / s_con
        ig_dyn = torch.full((n_root,), float("nan"), dtype=torch.float64, device=dev)
        ig_dyn[F_] = ig_dyn0 / s_dyn
        bm = out.member_mean.permute(1, 0, 2).reshape(nF * M, D)                           # row = root * M + member
        member = torch.arange(M, device=dev).repeat(nF)
        used = torch.zeros(nF * M, NA, dtype=torch.bool, device=dev)
        used[torch.arange(nF * M, device=dev), F_.repeat_interleave(M)] = True
        allowed = allowed.to(dev)
        deep = None
        if NA > int(deep_actions):
            deep = torch.argsort(root_logits.masked_fill(~allowed, float("-inf")), descending=True)[:int(deep_actions)]
        levels: List[Dict[str, Any]] = []
        L = 1
        while True:
            tl = time.perf_counter()
            R = int(bm.shape[0])
            rows_total += R
            cand = deep if (L >= 3 and deep is not None) else torch.arange(NA, device=dev)
            nc = int(cand.numel())
            # the actor at the imagined beliefs (the root's history read-out: no history exists for an imagined state)
            lg = torch.empty(R, nc, dtype=root_logits.dtype, device=dev)
            eAc = e_A[0, cand]
            zac = None if za is None else za[cand]
            ones = torch.ones(1, nc, dtype=torch.bool, device=dev)
            for i, j in _chunks(R, max(1, per // max(nc, 1))):
                r = j - i
                zz = _latent(model, bm[i:j], eAc.expand(r, -1, -1), eO.expand(r, -1),
                             None if zac is None else zac[None])
                lg[i:j] = actor.logits(zz, ones.expand(r, -1), bm[i:j],
                                       None if e_u is None else e_u.expand(r, -1)).to(lg.dtype)
            alw = allowed[cand][None, :] & ~used[:, cand]
            S_loc, _, valid = gumbel_top_k(lg, alw, k_child, generator)
            K = int(S_loc.shape[1])
            S = cand[S_loc]                                                                 # [R, K] global indices
            lS = lg.gather(-1, S_loc).double()
            Q = torch.zeros(R, K, G, J, dtype=torch.float64, device=dev)
            RH = torch.zeros(R, K, G, J, dtype=torch.float64, device=dev)
            for i, j in _chunks(R, max(1, per // max(K, 1))):
                r = j - i
                eS = e_A[0][S[i:j]]                                                         # [r, K, D]
                zS = None if za is None else za[S[i:j]]
                for g in range(G):
                    z = _latent(model, bm[i:j], eS, e_goals[g:g + 1].expand(r, -1), zS)
                    Q[i:j, :, g] = torch.sigmoid(vh(z)).double()
                    RH[i:j, :, g] = pair(torch.sigmoid(reward(z)).double())
            lev = {"b": bm, "member": member, "S": S, "valid": valid, "lS": lS, "Q": Q, "RH": RH}
            levels.append(lev)
            depth_eff = L
            el = (time.perf_counter() - t0) * 1000.0
            go = L < depth
            if go and el + (time.perf_counter() - tl) * 1000.0 * max(K, 1) > float(budget_ms):
                go, skipped = False, f"budget: depth {L + 1} not expanded ({el:.0f} ms spent)"
            need_ig = L == 1 and directed
            if not (go or need_ig):
                break
            ch_b = torch.empty(R, K, D, dtype=bm.dtype, device=dev) if go else None
            ig1 = torch.zeros(R, K, dtype=torch.float64, device=dev) if need_ig else None
            for i, j in _chunks(R, max(1, per // max(K, 1))):
                r = j - i
                zb = model.decision_latent(bm[i:j], e_A[0][S[i:j]], eO.expand(r, -1))      # [r, K, D]
                o = transition(zb, dt_A[S[i:j]].to(zb.dtype), bm[i:j, None].expand(r, K, D))
                if need_ig:
                    ig1[i:j] = transition_ig(o.member_mean, o.member_log_var) / s_dyn
                if go:
                    mi = member[i:j].view(r, 1).expand(r, K)
                    ri = torch.arange(r, device=dev).view(r, 1).expand(r, K)
                    ki = torch.arange(K, device=dev).view(1, K).expand(r, K)
                    ch_b[i:j] = o.member_mean[mi, ri, ki]
            if need_ig:
                lev["ig_dyn"] = ig1.masked_fill(~valid, float("-inf"))                     # model disagreement only
                ig1 = ig1 + float(ig_w_consequence) * bald(Q[:, :, 0, :]) / s_con
                lev["ig"] = ig1.masked_fill(~valid, float("-inf"))
            if not go:
                break
            bm = ch_b.reshape(R * K, D)
            member = member.repeat_interleave(K)
            used = used.repeat_interleave(K, 0)
            used[torch.arange(R * K, device=dev), S.reshape(-1)] = True
            L += 1
        # ---- backups (bottom-up): V^{(t)} of every node for every truncation t below it
        Vn: Optional[List[Tensor]] = None
        for L in range(depth_eff, 0, -1):
            lev = levels[L - 1]
            Q, RH, lS, valid = lev["Q"], lev["RH"], lev["lS"], lev["valid"]
            R, K = valid.shape
            pi = torch.exp(set_log_softmax(lS, valid))                                      # actor on the set
            # a child with no action left to sample (every allowed action already used on its path, or done) is a
            # leaf: its horizons fall back to this level's bootstrapped Q(b, a), not to r + gamma 0 (review 2026-12-01)
            leaf = (~levels[L]["valid"].any(-1)).view(R, K, 1, 1) if L < depth_eff else None
            V: List[Tensor] = []
            for t in range(0, depth_eff - L + 1):
                Qs = Q if t == 0 else RH + float(gamma) * Vn[t - 1].view(R, K, G, J)
                if t > 0 and leaf is not None:
                    Qs = torch.where(leaf, Q, Qs)
                c = (wg.view(1, 1, G, 1) * Qs).sum(2).mean(-1)                               # [R, K] composite
                c = torch.where(valid, c, torch.zeros_like(c))
                A = c - (pi * c).sum(-1, keepdim=True)
                w = torch.exp(set_log_softmax(lS + float(beta) * A / max(float(scale), 1e-9), valid))
                w = torch.where(valid, w, torch.zeros_like(w))
                V.append((w[..., None, None] * Qs).sum(1))                                  # [R, G, J]
                if L == 1 and t == depth_eff - 1:
                    nodes = {"b": lev["b"].detach(), "S": lev["S"], "valid": valid, "wbar": w.detach(),
                             "member": lev["member"]}
            Vn = V
        R0F, Q0F = R0[F_], Q0[F_]
        leaf1 = (~levels[0]["valid"].any(-1)).view(nF, M, 1, 1)                             # imagined leaves
        for hh in range(1, depth_eff + 1):
            Vh = Vn[hh - 1].view(nF, M, G, J)
            inner = torch.where(leaf1, Q0F[:, None].expand(nF, M, G, J), R0F[:, None] + float(gamma) * Vh)
            T = (wg.view(1, 1, G, 1) * inner).sum(2) + float(w_ver) * pver[F_].view(nF, 1, 1)
            full = torch.full((n_root, M * J), float("nan"), dtype=torch.float64, device=dev)
            full[F_] = T.reshape(nF, M * J)
            targets.append(full)
        if directed and "ig" in levels[0]:
            best = levels[0]["ig"].max(-1).values                                           # [nF * M]
            best = torch.where(torch.isfinite(best), best, torch.zeros_like(best)).view(nF, M).mean(-1)
            ig_star = ig.clone()
            ig_star[F_] = ig[F_] + float(gamma) * best
            bd = levels[0]["ig_dyn"].max(-1).values
            bd = torch.where(torch.isfinite(bd), bd, torch.zeros_like(bd)).view(nF, M).mean(-1)
            ig_dyn_star = ig_dyn.clone()
            ig_dyn_star[F_] = ig_dyn[F_] + float(gamma) * bd
    q_hat, sigma_q, w = steve_combine([torch.nan_to_num(t, nan=0.0) for t in targets], var_floor)
    q_hat = q_hat.masked_fill(~root_feas.to(dev), float("nan"))
    t_means = torch.stack([t.double().mean(-1) for t in targets], -1)
    return SearchResult(q_hat=q_hat, sigma_q=sigma_q, t_means=t_means, steve_w=w, depth=depth_eff,
                        depth_target=depth, k_child=int(k_child), rows=rows_total,
                        ms=(time.perf_counter() - t0) * 1000.0, skipped=skipped, ig=ig, ig_star=ig_star,
                        ig_dyn_star=ig_dyn_star, nodes=nodes)


def search_policy(res: SearchResult, pi_actor: Tensor, support: Optional[Tensor], feas: Tensor, beta: float,
                  kappa: float, scale: float) -> Dict[str, Tensor]:
    """pi_S over the root (§3.3): pessimistic Q~ = Q_hat - kappa sigma; advantage against the actor's expectation over
    the feasible *supported* mass (w ~ pi_actor s, as LCL's ``tilt``: centred on the whole set, the supported actions'
    negative advantages would let an unsupported action with a high extrapolated value gain mass relatively); then
    support-gated (``improved_policy``). Returns pi_S, the advantages and Q~."""
    from .sl import improved_policy
    f = feas.to(torch.bool).cpu()
    q = (res.q_hat.cpu() - float(kappa) * res.sigma_q.cpu()).double()
    q = torch.where(f, q, torch.zeros_like(q))
    pa = pi_actor.double().cpu() * f
    pa = pa / pa.sum().clamp_min(1e-30)
    w = pa if support is None else pa * support.double().cpu().clamp(0.0, 1.0)
    w = w / w.sum() if float(w.sum()) > 1e-12 else pa
    A = torch.where(f, q - (w * q).sum(), torch.zeros_like(q))
    pi_s, A_t = improved_policy(pa, A, None if support is None else support.cpu(), beta, scale, f)
    return {"pi_s": pi_s, "adv": A, "adv_gated": A_t, "q_tilde": q}
