"""LC harness: the complete learning cycle (amendment 2026-11-29d Directive 1 §9) on the full-size Ornith CAM
architecture - Ornith-1.5-9B's semantic embeddings (taps 15 / 23 / 31, d_sem 12288, LoRA at zero, served from the
cache written by lc_embed.py), the 52.7 M experiential core / decision trunk / encoders of configs/lc_cycle.yaml,
section lc's heads (cam_live.predict.lc), on CPU.

One *lifetime* = a sequence of objectives in one ServiceLab world (same hidden mechanics; every objective starts from
an empty installation, an empty context window and a fresh episode; what carries over between objectives is the
weights and, inside a lifetime, the replay and the authority gate). Per decision CAM:
  1. encodes its window (goal, tools, its own executed actions, observations, verified outcomes) into b_t;
  2. predicts for every candidate action z_t(a), its goal value Q(z_t(a), g), its result class and its next latent;
  3. selects from pi ~ pi0 exp(beta_t (Q - max Q) / sigma_t) (pi0 = Ornith's prior; beta_t from the authority gate);
  4. executes the action and observes the environment's result and its verified outcomes;
  5. (learning arms) takes ``steps_per_decision`` gradient steps on replayed trajectories and saves its weights;
evaluation-only fields (the oracle's good actions, the distance to the goal) are logged next to the decision and
never reach the learner (``Lifetime.decide`` receives no environment object).

    python lc_cycle.py run --arm L --world 0 --out DIR [--objectives train2] [--init CKPT --init-groups exp,heads]
    arms: L (full), NL (learning disabled), L1 (one-step value), LnoH (no hindsight), LnoT (no transition /
          anti-collapse), Lh (heads only), LnoA (no candidate attention), R (non-neural count baseline: tabular
          Monte-Carlo value per action)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evidence", "EU", "scripts"))

import lc_env  # noqa: E402
import lc_items  # noqa: E402
from cam_live.predict import lc as LC  # noqa: E402

ARMS = {
    "L": {}, "NL": {"_learn": False}, "L1": {"n_step": 1, "bootstrap": False}, "LnoH": {"her": False},
    "LnoT": {"w_transition": 0.0, "w_var": 0.0, "w_cov": 0.0}, "Lh": {"train_core": False}, "LnoA": {"attend": False},
    "R": {"_learn": False, "_count": True},
}


class Episode:
    """What the learner keeps of one objective: its items, its choices and the outcomes the environment verified."""

    def __init__(self, objective_outcome: str, objective_id: str, t0: float):
        self.objective_outcome = objective_outcome
        self.objective_id = objective_id
        self.t0 = t0
        self.steps: List[List[Any]] = []          # items appended by each executed decision
        self.actions: List[int] = []
        self.classes: List[int] = []
        self.achievements: List[Tuple[int, str]] = []
        self.rewards: List[float] = []            # the objective's verified reward per decision
        self.verified: List[float] = []           # 1 where the decision's action yielded a verified outcome
        self.j_obj: Optional[int] = None

    @property
    def T(self) -> int:
        return len(self.actions)

    def window(self, t: int, goal: Optional[str] = None) -> List[Any]:
        """Items available before decision t (t = 0..T), the goal item's text replaced by ``goal``."""
        g = LC.goal_text(goal if goal is not None else self.objective_outcome)
        items = lc_items.start_items(g, self.t0, self.objective_id)
        for s in self.steps[:t]:
            items.extend(s)
        return items


@contextlib.contextmanager
def swapped(model: Any, exp: Any):
    old = model.exp
    model.exp = exp
    try:
        yield
    finally:
        model.exp = old


class Lifetime:
    def __init__(self, cfg: Any, lc: LC.LCConfig, cache: str, prior: Dict[str, Dict[str, Any]], seed: int,
                 learn: bool, count: bool = False, device: str = "cpu"):
        from eu_common import build
        torch.manual_seed(seed)
        self.cfg, self.lc, self.learn, self.count = cfg, lc, learn, count
        self.dev = torch.device(device)
        # the seeded initialisation is made on the CPU (identical across devices), then moved
        self.model = build(cfg, cache, "cpu")
        self.heads = LC.attach_lc_heads(self.model, lc, seed)
        if self.dev.type != "cpu":
            self.model.backbone._dev = self.dev
            self.model.exp.to(self.dev)
            for h in self.heads.values():
                h.to(self.dev)
        self.model.train(False)
        self.actions = lc_env.all_actions()
        self.specs = [lc_items.action_spec(op, a) for op, a in self.actions]
        self.prior = prior
        self.rng = random.Random(f"lc-train:{seed}")
        self.replay: List[Episode] = []
        self.gate = LC.AuthorityGate(lc.authority_full, lc.authority_min_n, lc.authority_conf,
                                     lc.authority_min_clusters, lc.authority_recent)
        self.G_hist: List[float] = []
        self.count_sum = [0.0] * len(self.actions)
        self.count_n = [0] * len(self.actions)
        self.ver_k = [0] * len(self.actions)          # counting competitor of the verified head
        self.ver_n = [0] * len(self.actions)
        self.pending: List[Dict[str, Any]] = []
        self.glm = LC.InRunGLM(self.model.d_model, lc.glm_k, lc.glm_prior_var, lc.glm_noise, lc.glm_forget, seed) \
            if lc.glm_authority else None
        from cam_live.reward.validity import BettingTest
        self.bet = BettingTest(alpha=lc.bet_alpha, sign=1)
        #: the pre-declared verifiable outcome templates of the world (hindsight-evidence gate)
        self.hindsight_goals = [lc_env.component_outcome(c) for c in lc_env.NAMES]
        self.n_steps = 0
        self.losses: List[Dict[str, float]] = []
        self._build_opt()

    # ------------------------------------------------------------------------------------------------ state
    def _build_opt(self) -> None:
        if not self.lc.train_core:                 # heads only: the experiential network stays as loaded
            for p in self.model.exp.parameters():
                p.requires_grad_(False)
        att = self.heads.get("lc_attend")
        if att is not None and not self.lc.train_core:
            for p in att.parameters():
                p.requires_grad_(False)
        exp_all = [p for p in self.model.exp.parameters() if p.requires_grad]
        fast = set()
        if self.lc.lr_trunk > 0:
            for mod in (self.model.exp.trunk, self.model.exp.action_enc, self.model.exp.goal_enc):
                fast |= {id(p) for p in mod.parameters() if p.requires_grad}
        exp_p = [p for p in exp_all if id(p) not in fast]
        trunk_p = [p for p in exp_all if id(p) in fast]
        head_p = [p for k, h in self.heads.items() if k != "lc_attend" for p in h.parameters() if p.requires_grad]
        groups = [{"params": head_p, "lr": self.lc.lr_heads}]
        if self.lc.train_core:
            groups.append({"params": exp_p, "lr": self.lc.lr_core})
            if trunk_p:
                groups.append({"params": trunk_p, "lr": self.lc.lr_trunk})
            if att is not None:                    # part of E, new: it starts at the heads' rate
                groups.append({"params": list(att.parameters()), "lr": self.lc.lr_heads})
        self.opt = torch.optim.AdamW(groups, weight_decay=0.0)
        self.target = LC.EMATarget({"exp": self.model.exp, **self.heads})

    def weights(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.model.trainable_state().items() if not k.startswith("backbone.")}

    def load_weights(self, state: Dict[str, torch.Tensor], groups: Sequence[str]) -> Dict[str, int]:
        """Load the named parameter groups ("exp" = the experiential network, "heads" = the LC heads) of ``state``;
        everything else keeps its fresh initial value. Fresh optimizer, target = the loaded online weights."""
        own = self.model._trainable_named()
        n = {"exp": 0, "heads": 0}
        with torch.no_grad():
            for k, v in state.items():
                grp = "exp" if (k.startswith("exp.") or k.startswith("heads.lc_attend.")) else \
                    "heads" if k.startswith("heads.") else None
                if grp in groups and k in own:
                    own[k].copy_(v)
                    n[grp] += 1
        self._build_opt()
        return n

    def save(self, path: str, full: bool = False) -> None:
        d: Dict[str, Any] = {"weights": self.weights(), "n_steps": self.n_steps}
        if full:
            d.update(opt=self.opt.state_dict(), gate=self.gate.state_dict(), G_hist=self.G_hist)
        tmp = path + ".tmp"
        torch.save(d, tmp)
        os.replace(tmp, path)

    def save_full(self, path: str, act_rng: random.Random, next_obj: int, summary: List[Dict[str, Any]],
                  wall: float) -> None:
        """Everything a resumed lifetime needs (weights, target, optimizer, replay, gate, counters, random states)."""
        d = {"weights": self.weights(), "target": {k: m.state_dict() for k, m in self.target.target.items()},
             "opt": self.opt.state_dict(), "gate": self.gate.state_dict(), "G_hist": self.G_hist,
             "count_sum": self.count_sum, "count_n": self.count_n, "ver_k": self.ver_k, "ver_n": self.ver_n, "replay": self.replay, "n_steps": self.n_steps,
             "rng": self.rng.getstate(), "act_rng": act_rng.getstate(), "torch_rng": torch.get_rng_state(),
             "next_obj": next_obj, "summary": summary, "wall": wall, "bet": self.bet.state_dict(),
             "glm": None if self.glm is None else self.glm.state_dict()}
        tmp = path + ".tmp"
        torch.save(d, tmp)
        os.replace(tmp, path)

    def load_full(self, path: str, act_rng: random.Random) -> Tuple[int, List[Dict[str, Any]], float]:
        d = torch.load(path, map_location="cpu", weights_only=False)
        own = self.model._trainable_named()
        with torch.no_grad():
            for k, v in d["weights"].items():
                if k in own:
                    own[k].copy_(v)
        for k, sd in d["target"].items():
            self.target.target[k].load_state_dict(sd)
        self.opt.load_state_dict(d["opt"])
        self.gate.load_state_dict(d["gate"])
        self.G_hist, self.count_sum, self.count_n = d["G_hist"], d["count_sum"], d["count_n"]
        self.ver_k, self.ver_n = d.get("ver_k", self.ver_k), d.get("ver_n", self.ver_n)
        self.replay, self.n_steps = d["replay"], d["n_steps"]
        self.rng.setstate(d["rng"])
        act_rng.setstate(d["act_rng"])
        torch.set_rng_state(d["torch_rng"])
        if d.get("bet"):
            self.bet.load_state_dict(d["bet"])
        if self.glm is not None and d.get("glm"):
            self.glm.load_state_dict(d["glm"])
        return int(d["next_obj"]), d["summary"], float(d["wall"])

    # ------------------------------------------------------------------------------------------------ encoding
    def _beliefs(self, windows: Sequence[Sequence[Any]]) -> torch.Tensor:
        tok = self.model.tokenize(windows)
        return self.model.core_forward(tok).b

    def _encode(self, windows: Sequence[Sequence[Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok = self.model.tokenize(windows)
        out = self.model.core_forward(tok)
        return out.b, out.h, tok.pad_mask

    def _z(self, b: torch.Tensor, h: torch.Tensor, pad: torch.Tensor, e_a: torch.Tensor, e_g: torch.Tensor,
           attend: Any) -> torch.Tensor:
        """z_t(a) [B, N, D] = DecisionTrunk(b, e_a, e_g) (+ CandidateAttention over the core's token states)."""
        z = self.model.decision_latent(b, e_a, e_g)
        if attend is not None:
            z = z + attend(e_a, h, pad)
        return z

    def _q(self, z: torch.Tensor, head: Any) -> torch.Tensor:
        return torch.sigmoid(head(z))                     # [..., M]

    def sigma(self) -> float:
        n0, s0 = 8.0, 0.3
        g = self.G_hist
        if not g:
            return s0
        m = sum(g) / len(g)
        return math.sqrt((n0 * s0 ** 2 + sum((x - m) ** 2 for x in g)) / (n0 + len(g)))

    def authority(self) -> float:
        return self.lc.authority_max * self.gate.level()

    # ------------------------------------------------------------------------------------------------ decide
    @torch.no_grad()
    def decide(self, ep: Episode, feature: str, rng: random.Random) -> Dict[str, Any]:
        m = self.model
        b, h, pad = self._encode([ep.window(ep.T)])                                # [1, D]
        e_a, _ = m.encode_actions([self.specs])                                    # [1, N, D]
        e_g = m.encode_goals([LC.goal_text(ep.objective_outcome)])                 # [1, D]
        z = self._z(b, h, pad, e_a, e_g, self.heads.get("lc_attend"))             # [1, N, D]
        qm = self._q(z, self.heads["lc_value"])[0].cpu()                           # [N, M]
        q, q_sd = qm.mean(-1), qm.std(-1)
        if self.count:
            q = torch.tensor([self.count_sum[i] / (self.count_n[i] + 1.0) for i in range(len(self.actions))])
            q_sd = torch.zeros_like(q)
        oc = torch.softmax(self.heads["lc_outcome"](z[0]), -1).cpu()               # [N, C]
        ver = None
        if "lc_verified" in self.heads:
            ver = self.heads["lc_verified"](z[0])[:, 0].cpu()
            if self.count:
                ver = torch.tensor([math.log((self.ver_k[i] + 1.0) / (self.ver_n[i] - self.ver_k[i] + 1.0))
                                    for i in range(len(self.actions))])
        tr = self.heads["lc_transition"](z[0], torch.full((z.shape[1],), self.lc.decision_s, device=self.dev),
                                         b.expand(z.shape[1], -1))
        sens = LC.action_sensitivity((tr.mean - b).cpu())
        tr_var = tr.epistemic_var.mean(-1).cpu()
        b = b.cpu()
        pri = torch.tensor([float(self.prior[feature][s.action_id]["prior"]) for s in self.specs])
        logp0 = torch.log_softmax(pri / self.lc.prior_temp, -1)
        beta = self.authority()
        glm = {}
        if self.glm is not None:
            # v6: the in-run goal-family head decides the exploit choice, with authority from its betting evidence
            xg = self.glm.features(z[0])
            mu, _ = self.glm.predict(xg)
            level = max(0.0, min(1.0, self.bet.log_w / math.log(1.0 / self.lc.bet_alpha)))
            beta = self.lc.authority_max * level
            _, pi_l = LC.select_probs(logp0, mu, self.lc.authority_max, self.sigma(), 0.0)
            p, pi = LC.select_probs(logp0, mu, beta, self.sigma(), self.lc.explore_eps)
            glm = {"_x": xg, "_piL": pi_l, "_pi0": logp0.exp(), "glm_mu": mu.tolist(), "bet_logw": self.bet.log_w,
                   "glm_n": self.glm.n}
        else:
            p, pi = LC.select_probs(logp0, q, beta, self.sigma(), self.lc.explore_eps, q_sd, self.lc.explore_ig)
        experiment = self.lc.explore_rate > 0 and rng.random() < self.lc.explore_rate
        if experiment:
            member = rng.randrange(qm.shape[-1])
            qs = q if self.count else qm[:, member]
            info = LC.standardise(tr_var)
            p = LC.experiment_probs(logp0, qs, self.lc.explore_beta, self.sigma(), info, self.lc.explore_info,
                                    self.lc.explore_mix, ver, self.lc.explore_verified)
            p = (1.0 - self.lc.explore_eps) * p + self.lc.explore_eps / p.shape[-1]
        a = int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(rng.randrange(2 ** 31))))
        v_hat = float((pi * q).sum())
        hg = None
        if self.lc.hindsight_gate:
            # D1 §6 evidence: the same goal-conditioned value's predictions for every pre-declared verifiable outcome
            # template of the world that is not yet verified in this objective (fixed before the run; logged before
            # the outcome; achieved or not alike)
            done = {o for _, o in ep.achievements}
            goals = [o for o in self.hindsight_goals if o not in done]
            if goals:
                bh, hh, ph = self._encode([ep.window(ep.T, g) for g in goals])
                eg = m.encode_goals([LC.goal_text(g) for g in goals])
                zh = self._z(bh, hh, ph, e_a.expand(len(goals), -1, -1), eg, self.heads.get("lc_attend"))
                qh = self._q(zh, self.heads["lc_value"]).mean(-1).cpu()             # [G, N]
                hg = {g: (float(qh[i, a]), float((p * qh[i]).sum())) for i, g in enumerate(goals)}
        if glm:
            glm["_p"] = p
        return {**glm, "hg": hg, "a": a, "experiment": experiment, "ver_logit": None if ver is None else ver.tolist(), "info_var": tr_var.tolist(), "q": q.tolist(), "q_sd": q_sd.tolist(), "p": p.tolist(), "p0": logp0.exp().tolist(),
                "beta": beta, "sigma": self.sigma(), "gate": self.gate.level(), "gate_corr": self.gate.corr(),
                "gate_n": len(self.gate.pairs), "v_hat": v_hat, "q_a": float(q[a]), "adv_pred": float(q[a]) - v_hat,
                "p_class": oc[a].tolist(), "sens": sens, "b_norm": float(b.norm()), "b": b[0].tolist()}

    # ------------------------------------------------------------------------------------------------ mature
    def mature(self, ep: Episode, records: List[Dict[str, Any]], final: bool, horizon: int = 8) -> None:
        """Feed the gate with every decision whose realised return is known: at the episode's end, or ``horizon``
        decisions later (truncated return)."""
        gamma = self.lc.gamma
        for t, r in enumerate(records):
            if r.get("_matured"):
                continue
            if not final and ep.T - t < horizon:
                continue
            G = LC.realised_return(t, ep.rewards, ep.j_obj, gamma, horizon)   # truncated return G^(H)
            self.gate.add(r["adv_pred"], r["v_hat"], G, ep.objective_id)
            self.G_hist.append(G)
            if self.count:
                self.count_sum[r["a"]] += G
                self.count_n[r["a"]] += 1
            r["_matured"] = True
            r["G"] = G
            for g, (qa, vh) in (r.get("hg") or {}).items():
                j = next((jj for jj, oo in ep.achievements if oo == g and jj >= t), None)
                Gg = LC.realised_return(t, LC.indicator_rewards(j, ep.T), j, gamma, horizon)
                self.gate.add(qa - vh, vh, Gg, ep.objective_id)

    # ------------------------------------------------------------------------------------------------ learn
    def _sample(self, cur: Episode) -> List[Tuple[Episode, int]]:
        B = self.lc.batch
        pool = [(e, t) for e in self.replay for t in range(e.T)]
        cur_pool = [(cur, t) for t in range(cur.T)]
        out: List[Tuple[Episode, int]] = []
        if cur_pool:
            out.append(cur_pool[-1])
            out += [self.rng.choice(cur_pool) for _ in range(min(len(cur_pool), B // 3))]
        allp = pool + cur_pool
        if self.lc.prio_share > 0:              # decisions <= n_step before a verified outcome or a reward
            n = self.lc.n_step
            ev = [(e, t) for e, t in allp
                  if any((e.verified[k] if k < len(e.verified) else 0) or e.rewards[k] for k in range(t, min(e.T, t + n)))]
            for _ in range(int(self.lc.prio_share * B)):
                if ev and len(out) < B:
                    out.append(self.rng.choice(ev))
        while len(out) < B and allp:
            out.append(self.rng.choice(allp))
        return out

    def train_step(self, cur: Episode) -> Optional[Dict[str, float]]:
        lc, m = self.lc, self.model
        batch = self._sample(cur)
        if not batch:
            return None
        gamma = lc.gamma
        goals, j_goals, wins, a_idx, cls, boot_w, part, boot_idx, kk, tr_w = [], [], [], [], [], [], [], [], [], []
        vers: List[float] = []
        for ep, t in batch:
            ach = ep.achievements
            obj = (ep.objective_outcome, ep.j_obj)
            rel = False
            if lc.her:
                g, j, rel = LC.her_goal(ach, obj, t, self.rng, lc.her_ratio)
            else:
                g, j = obj
            rew = LC.indicator_rewards(j, ep.T) if rel else ep.rewards
            y0, bi = LC.td_target(t, rew, j, ep.T, lc.n_step, gamma, lc.bootstrap)
            goals.append(g)
            j_goals.append(j)
            wins.append(ep.window(t, g))
            a_idx.append(ep.actions[t])
            cls.append(ep.classes[t])
            vers.append(ep.verified[t] if t < len(ep.verified) else 0.0)
            part.append(y0)
            boot_idx.append(bi)
            boot_w.append(ep.window(bi, g) if bi is not None else None)
            ks = [k for k in lc.horizons if t + k <= ep.T]
            k = self.rng.choice(ks)
            kk.append(k)
            tr_w.append(ep.window(t + k, g))
        m.train(True)
        b, h, pad = self._encode(wins)                                             # [B, D]
        e_a, _ = m.encode_actions([self.specs])
        e_g = m.encode_goals(goals)
        ea = e_a[0, torch.tensor(a_idx, device=self.dev)].unsqueeze(1)                              # [B, 1, D]
        z = self._z(b, h, pad, ea, e_g, self.heads.get("lc_attend"))[:, 0]        # [B, D]
        q_logit = self.heads["lc_value"](z)                                        # [B, M]
        with torch.no_grad():
            tgt_exp = self.target.target["exp"]
            y = torch.tensor(part, dtype=torch.float32, device=self.dev)
            bi_rows = [i for i, x in enumerate(boot_idx) if x is not None]
            if bi_rows:
                with swapped(m, tgt_exp):
                    bb, hb, pb = self._encode([boot_w[i] for i in bi_rows])
                    ea_t, _ = m.encode_actions([self.specs])
                    eg_t = m.encode_goals([goals[i] for i in bi_rows])
                    zt = self._z(bb, hb, pb, ea_t.expand(len(bi_rows), -1, -1), eg_t,
                                 self.target.target.get("lc_attend"))
                qt = self._q(zt, self.target.target["lc_value"]).mean(-1).max(-1).values    # [R]
                for r, i in enumerate(bi_rows):
                    y[i] = y[i] + gamma ** (boot_idx[i] - batch[i][1]) * qt[r]
            same = [i for i in range(len(batch)) if boot_idx[i] is not None and batch[i][1] + kk[i] == boot_idx[i]]
            with swapped(m, tgt_exp):
                bt = self._beliefs(tr_w)                                           # [B, D] target beliefs t+k
        y = y.clamp(0.0, 1.0)
        l_val = F.binary_cross_entropy_with_logits(q_logit, y.unsqueeze(-1).expand_as(q_logit))
        l_out = F.cross_entropy(self.heads["lc_outcome"](z), torch.tensor(cls, device=self.dev))
        losses = {"value": float(l_val.detach()), "outcome": float(l_out.detach())}
        loss = lc.w_value * l_val + lc.w_outcome * l_out
        if lc.w_verified > 0 and "lc_verified" in self.heads:
            l_ver = F.binary_cross_entropy_with_logits(self.heads["lc_verified"](z)[:, 0],
                                                       torch.tensor(vers, dtype=torch.float32, device=self.dev))
            loss = loss + lc.w_verified * l_ver
            losses["verified"] = float(l_ver.detach())
        if lc.w_transition > 0:
            dt = torch.tensor([float(k) * lc.decision_s for k in kk], device=self.dev)
            tr = self.heads["lc_transition"](z, dt, b)
            pm = F.normalize(tr.member_mean, dim=-1)
            l_tr = (1.0 - (pm * F.normalize(bt, dim=-1).unsqueeze(0)).sum(-1)).mean()
            loss = loss + lc.w_transition * l_tr
            losses["transition"] = float(l_tr.detach())
        if lc.w_var > 0 or lc.w_cov > 0:
            v, c = LC.vicreg_terms(b, lc.var_floor)
            loss = loss + lc.w_var * v + lc.w_cov * c
            losses["var"], losses["cov"] = float(v.detach()), float(c.detach())
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for g in self.opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, lc.clip)
        self.opt.step()
        self.target.update(lc.target_tau)
        m.train(False)
        self.n_steps += 1
        losses["y_mean"] = float(y.mean())
        losses["b_spread"] = LC.pairwise_rel_distance(b.detach())
        return losses


# ==================================================================================================== running
def run_lifetime(a: argparse.Namespace) -> Dict[str, Any]:
    from eu_common import load_cfg  # noqa: F401  (EU_SET overrides are not used here)
    from cam_live.config import CamLiveConfig
    torch.set_num_threads(int(os.environ.get("LC_THREADS", "8")))
    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    cfg.device = "cpu"
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    over = dict(ARMS[a.arm])
    for kv in (a.set or []):
        k, v = kv.split("=", 1)
        over[k] = json.loads(v)
    learn = bool(over.pop("_learn", True))
    count = bool(over.pop("_count", False))
    lc = replace(LC.LCConfig.from_cfg(cfg), **over)
    prior = json.load(open(os.path.join(a.emb, "prior.json")))["prior"]
    L = Lifetime(cfg, lc, os.path.join(a.emb, "emb_cache.pt"), prior, a.seed, learn, count, dev)
    init_note = None
    if a.init:
        st = torch.load(a.init, map_location="cpu", weights_only=False)["weights"]
        init_note = L.load_weights(st, a.init_groups.split(","))
    world = lc_env.World.make(a.world)
    feats = objectives(a.objectives, a.world)
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(f"lc-act:{a.world}:{a.seed}:{a.act_seed}")
    summary: List[Dict[str, Any]] = []
    t_start = time.time()
    k0 = 0
    state_path = os.path.join(a.out, "state.pt")
    log_path = os.path.join(a.out, "decisions.jsonl")
    if os.path.exists(state_path):                     # resume at the objective boundary where it was stopped
        k0, summary, wall0 = L.load_full(state_path, rng)
        t_start -= wall0
        keep = [x for x in open(log_path) if x.strip() and json.loads(x)["obj"] < k0] if os.path.exists(log_path) else []
        open(log_path, "w").writelines(keep)
        print(f"[{a.arm} w{a.world}] resumed at objective {k0}", flush=True)
    log = open(log_path, "a" if k0 > 0 else "w")
    stop_file = os.environ.get("LC_STOP_FILE", "")
    for k, f in enumerate(feats):
        if k < k0:
            continue
        if stop_file and os.path.exists(stop_file):      # the GPU hold ends: stop at this objective boundary
            L.save_full(state_path, rng, k, summary, time.time() - t_start)
            log.close()
            print(f"[{a.arm} w{a.world}] stopped at objective {k} (state saved)", flush=True)
            sys.exit(75)
        env = lc_env.Episode(world, f, a.budget, informative=bool(a.informative))
        ep = Episode(env.objective_outcome, f"o{k}", t0=1e6 * (k + 1))
        recs: List[Dict[str, Any]] = []
        while not env.done:
            good = env.oracle_good(L.actions)            # evaluation only: logged, never given to the learner
            dist0 = env.distance()
            r = L.decide(ep, f, rng)
            op, args = L.actions[r["a"]]
            res = env.step(op, args)
            t = ep.T
            ts = ep.t0 + lc_items.DECISION_S * (t + 1)
            ep.steps.append(lc_items.step_items(L.specs[r["a"]], res.status, res.failure_class, res.text, res.verified,
                                                ts, len(env.installed), t, res.readings, env.pass_share()))
            ep.rewards.append(float(res.reward))
            if L.glm is not None:               # prequential: predicted before this outcome, updated after it
                L.bet.update(LC.betting_increment(r["_piL"], r["_pi0"], r["_p"], r["a"], res.reward))
                L.glm.update(r["_x"][r["a"]], res.reward)
            ep.verified.append(1.0 if res.verified else 0.0)
            L.ver_n[r["a"]] += 1
            L.ver_k[r["a"]] += 1 if res.verified else 0
            ep.actions.append(r["a"])
            ep.classes.append(LC.outcome_class(res.status, res.failure_class, lc.n_outcome_classes))
            for v in res.verified:
                ep.achievements.append((t, v))
            if res.achieved:
                ep.j_obj = t
            ev = {"good": good, "chosen_good": bool(good[r["a"]]), "dist_before": dist0, "dist_after": env.distance(),
                  "mass_good": float(sum(p for p, g in zip(r["p"], good) if g)),
                  "mass0_good": float(sum(p for p, g in zip(r["p0"], good) if g)),
                  "q_auc": auc_of(r["q"], good),
                  "glm_auc": auc_of(r["glm_mu"], good) if "glm_mu" in r else None}
            recs.append(r)
            L.mature(ep, recs, final=False)
            losses = []
            if L.learn:
                for _ in range(lc.steps_per_decision):
                    x = L.train_step(ep)
                    if x:
                        losses.append(x)
            row = {k2: v for k2, v in r.items() if k2 not in ("b",) and not k2.startswith("_")}
            row.update(obj=k, feature=f, t=t, op=op, args=args, status=res.status, fc=res.failure_class,
                       verified=res.verified, readings=res.readings, reward=res.reward, achieved=res.achieved, eval=ev, loss=mean_dicts(losses),
                       n_steps=L.n_steps, wall=round(time.time() - t_start, 1))
            row["b"] = [round(x, 4) for x in r["b"]] if a.keep_b else None
            log.write(json.dumps(row) + "\n")
            log.flush()
        L.mature(ep, recs, final=True)
        L.replay.append(ep)
        summary.append({"obj": k, "feature": f, "achieved": ep.j_obj is not None, "share": env.pass_share(),
                        "return": LC.realised_return(0, ep.rewards, ep.j_obj, lc.gamma),
                        "decisions": ep.T, "to_goal": (ep.j_obj + 1) if ep.j_obj is not None else None,
                        "closure": len(env.need),
                        "gate": L.gate.level(), "gate_corr": L.gate.corr(), "n_steps": L.n_steps})
        if L.learn:
            L.save(os.path.join(a.out, "ckpt_latest.pt"))
        print(f"[{a.arm} w{a.world}] obj {k} {f}: achieved={ep.j_obj is not None} T={ep.T} gate={L.gate.level():.2f} "
              f"corr={L.gate.corr()} steps={L.n_steps} wall={time.time() - t_start:.0f}s", flush=True)
    if os.path.exists(state_path):
        os.remove(state_path)
    if a.save_final or L.learn:
        L.save(os.path.join(a.out, "weights_final.pt"))
        if os.path.exists(os.path.join(a.out, "ckpt_latest.pt")):
            os.remove(os.path.join(a.out, "ckpt_latest.pt"))
    out = {"arm": a.arm, "world": a.world, "seed": a.seed, "objectives": feats, "summary": summary,
           "lc": lc.__dict__, "learn": learn, "count": count, "init": a.init, "init_groups": a.init_groups,
           "init_loaded": init_note, "wall_s": time.time() - t_start, "code": os.path.abspath(__file__),
           "emb": os.path.abspath(a.emb), "budget": a.budget, "informative": bool(a.informative), "device": dev}
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    return out


def objectives(spec: str, world: int) -> List[str]:
    if spec == "train2":
        return lc_env.TRAIN_FEATURES * 2
    if spec.startswith("train") and spec[5:].isdigit():          # trainN: N passes over the train features
        return lc_env.TRAIN_FEATURES * int(spec[5:])
    if spec == "test":
        return list(lc_env.TEST_FEATURES)
    if spec == "test2":
        return lc_env.TEST_FEATURES * 2
    return spec.split(",")


def auc_of(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else 0.5 if p == n else 0.0
    return w / (len(pos) * len(neg))


def mean_dicts(ds: Sequence[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not ds:
        return None
    keys = set().union(*ds)
    return {k: sum(d.get(k, 0.0) for d in ds) / len(ds) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, choices=sorted(ARMS))
    r.add_argument("--world", type=int, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--act-seed", type=int, default=0)
    r.add_argument("--objectives", default="train2")
    r.add_argument("--budget", type=int, default=20)
    r.add_argument("--informative", type=int, default=1, help="dependency errors name the missing prerequisite")
    r.add_argument("--out", required=True)
    r.add_argument("--emb", default="/workspace/camlive/runs/cam_live/lc/emb2")
    r.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs",
                                                    "lc_cycle.yaml"))
    r.add_argument("--init", default=None)
    r.add_argument("--init-groups", default="exp,heads")
    r.add_argument("--set", action="append")
    r.add_argument("--save-final", action="store_true")
    r.add_argument("--keep-b", action="store_true")
    r.add_argument("--device", default=os.environ.get("LC_DEVICE", "cpu"))
    a = ap.parse_args()
    if a.cmd == "run":
        run_lifetime(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
