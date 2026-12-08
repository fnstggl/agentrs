"""Plasticity-preserving baselines (directive §10): Continual Backpropagation, ReDo and Shrink & Perturb.

None of these protects old knowledge; they target loss of plasticity. All re-initialisations draw from the backbone's
initialisation distribution (MLP.bound) using the learner's seeded torch.Generator (deterministic)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .neural_base import MLP, NeuralLearner, redo_scores


def _reset_opt_entries(opt, W_in: torch.Tensor, b_in: Optional[torch.Tensor], W_out: torch.Tensor,
                       idx: torch.Tensor, reset_step: bool) -> None:
    """Zero optimiser moments (and per-element step if present and reset_step) for the incoming rows / bias entries
    and outgoing columns of the units `idx`."""
    for p, sl in ((W_in, (idx, slice(None))), (b_in, (idx,)), (W_out, (slice(None), idx))):
        if p is None or p not in opt.state:
            continue
        st = opt.state[p]
        for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            if key in st and isinstance(st[key], torch.Tensor) and st[key].shape == p.shape:
                st[key][sl] = 0.0
        if reset_step and "step" in st and isinstance(st["step"], torch.Tensor) and st["step"].shape == p.shape:
            st["step"][sl] = 0.0


class ContinualBackprop(NeuralLearner):
    """Continual Backpropagation (Dohare et al., Nature 2024, "Loss of plasticity in deep continual learning"),
    following the generate-and-test code [CODE loss-of-plasticity/lop/algos/gnt.py:GnT@3138c55]:
      per hidden unit: age += 1; running utility u <- decay*u + (1-decay)*new_util with Adam-style bias correction;
      util_type "contribution": new_util = mean_k|w_out[k,i]| * mean_batch|h_i| (features of the training batch);
      "adaptable_contribution": |h_i - mean_act_i| * mean|w_out| / mean|w_in|;
      units with age > maturity_threshold are eligible; replacement_rate * n_eligible units per step are replaced
      (fractional counts accumulated, `accumulate=True` as in the published permuted-MNIST config); the lowest
      bias-corrected-utility eligible units get fresh incoming weights U(-bound, bound), zero bias, ZERO outgoing
      weights, age 0, and their optimiser state (AdamGnT moments and per-element steps) is reset.
    Defaults: replacement_rate 1e-4, decay 0.99, maturity 100 (published config values; util_type there was
    adaptable_contribution with SGD — we default to "contribution", the utility described in the paper).
    Note [CODE gnt.py@3138c55]: gnt.py also adds a "bias correction" to the next layer's bias, but because it zeroes
    mean_feature_act of the replaced units before using it, that correction is a no-op in the official code; we
    reproduce the code behaviour (next_bias_correction=False) and offer the intended correction as an option.
    'adam' is mapped to AdamGnT (per-element bias correction), as in the official code."""

    def __init__(self, in_dim, out_dim, kind="classification", replacement_rate: float = 1e-4,
                 decay_rate: float = 0.99, maturity_threshold: int = 100, util_type: str = "contribution",
                 next_bias_correction: bool = False, name=None, **kw):
        if kw.get("optimizer", "adam") == "adam":
            kw["optimizer"] = "adam_gnt"
        self.replacement_rate, self.decay_rate = float(replacement_rate), float(decay_rate)
        self.maturity_threshold, self.util_type = int(maturity_threshold), util_type
        self.next_bias_correction = bool(next_bias_correction)
        super().__init__(in_dim, out_dim, kind, name=name or f"cbp[rr={replacement_rate:g}]", **kw)
        H = self.net.sizes[1:-1]
        z = lambda h: torch.zeros(h, dtype=torch.float64)
        self.util = [z(h) for h in H]
        self.bc_util = [z(h) for h in H]
        self.ages = [z(h) for h in H]
        self.mean_act = [z(h) for h in H]
        self.accum = [0.0 for _ in H]
        self.n_replaced = [0 for _ in H]
        self._hs: list[torch.Tensor] = []

    def _loss(self, X, Y, task_id):
        out, _, hs = self.net(X, collect=True)
        self._hs = [h.detach().double() for h in hs]
        return self._data_loss(out, Y)

    def _update_utility(self, i: int, f: torch.Tensor) -> None:
        d = self.decay_rate
        self.util[i] *= d
        bc = 1 - d ** self.ages[i]
        self.mean_act[i] *= d
        self.mean_act[i] += (1 - d) * f.mean(0)
        bc_act = self.mean_act[i] / bc
        cur, nxt = self.net.layers[i], self.net.layers[i + 1]
        out_mag = nxt.weight.detach().double().abs().mean(0)
        in_mag = cur.weight.detach().double().abs().mean(1)
        if self.util_type == "contribution":
            new = out_mag * f.abs().mean(0)
        elif self.util_type == "adaptable_contribution":
            new = out_mag * (f - bc_act).abs().mean(0) / in_mag
        elif self.util_type == "zero_contribution":
            new = out_mag * (f - bc_act).abs().mean(0)
        elif self.util_type == "weight":
            new = out_mag
        else:
            raise ValueError(self.util_type)
        self.util[i] += (1 - d) * new
        self.bc_util[i] = self.util[i] / bc

    @torch.no_grad()
    def _post_step(self, X, Y, task_id):
        if self.replacement_rate <= 0:
            return
        for i, f in enumerate(self._hs):
            self.ages[i] += 1
            self._update_utility(i, f)
            elig = torch.where(self.ages[i] > self.maturity_threshold)[0]
            if len(elig) == 0:
                continue
            self.accum[i] += self.replacement_rate * len(elig)
            n = int(self.accum[i])
            self.accum[i] -= n
            if n == 0:
                continue
            order = np.argsort(self.bc_util[i][elig].numpy(), kind="stable")[:n]
            idx = elig[torch.as_tensor(order)]
            saved_mean = self.mean_act[i][idx].clone()
            self.util[i][idx] = 0.0
            self.mean_act[i][idx] = 0.0
            cur, nxt = self.net.layers[i], self.net.layers[i + 1]
            b = self.net.bound(i)
            cur.weight[idx] = torch.empty(len(idx), cur.in_features, dtype=cur.weight.dtype).uniform_(
                -b, b, generator=self.gen)
            if cur.bias is not None:
                cur.bias[idx] = 0.0
            if self.next_bias_correction and nxt.bias is not None:
                corr = saved_mean / (1 - self.decay_rate ** self.ages[i][idx])
                nxt.bias += (nxt.weight[:, idx].double() * corr).sum(1).to(nxt.bias.dtype)
            nxt.weight[:, idx] = 0.0
            self.ages[i][idx] = 0.0
            _reset_opt_entries(self.opt, cur.weight, cur.bias, nxt.weight, idx, reset_step=True)
            self.n_replaced[i] += len(idx)

    def _extra_state(self):
        return {"util": list(self.util), "bc_util": list(self.bc_util), "ages": list(self.ages),
                "mean_act": list(self.mean_act), "accum": list(self.accum), "n_replaced": list(self.n_replaced)}

    def _load_extra(self, d):
        self.util, self.bc_util, self.ages = list(d["util"]), list(d["bc_util"]), list(d["ages"])
        self.mean_act, self.accum = list(d["mean_act"]), [float(a) for a in d["accum"]]
        self.n_replaced = [int(a) for a in d["n_replaced"]]

    def _extra_diagnostics(self):
        return {"n_replaced": list(self.n_replaced)}

    def config(self):
        return {**super().config(), "replacement_rate": self.replacement_rate, "decay_rate": self.decay_rate,
                "maturity_threshold": self.maturity_threshold, "util_type": self.util_type,
                "next_bias_correction": self.next_bias_correction}

    def notes(self):
        return f"generate-and-test; replaced units per layer so far {self.n_replaced}"


class ReDo(NeuralLearner):
    """Recycling Dormant neurons (Sokar et al., ICML 2023). Every `period` steps, hidden units with score
    s_i = E|h_i| / mean_j E|h_j| <= tau on the current training batch are recycled: incoming weights re-drawn from the
    initial distribution, bias 0, outgoing weights 0, and the optimiser moments of those weights reset (step count
    kept), as in the official recycler [CODE dopamine/labs/redo/weight_recyclers.py@master 2026-12-08: incoming
    re-init, outgoing zero, reset_momentum]. Deviation: the official code re-initialises incoming weights with
    xavier-uniform; we use the backbone's own init distribution. tau default 0.1 (the paper's value could not be
    verified from the fetched config; configurable)."""

    def __init__(self, in_dim, out_dim, kind="classification", tau: float = 0.1, period: int = 100, name=None, **kw):
        self.tau, self.period = float(tau), int(period)
        super().__init__(in_dim, out_dim, kind, name=name or f"redo[tau={tau:g},T={period}]", **kw)
        self.n_recycled = [0 for _ in self.net.sizes[1:-1]]
        self._hs: list[torch.Tensor] = []

    def _loss(self, X, Y, task_id):
        out, _, hs = self.net(X, collect=True)
        self._hs = [h.detach() for h in hs]
        return self._data_loss(out, Y)

    @torch.no_grad()
    def _post_step(self, X, Y, task_id):
        if (self.n_steps + 1) % self.period != 0:
            return
        for i, h in enumerate(self._hs):
            idx = torch.where(redo_scores(h.double()) <= self.tau)[0]
            if len(idx) == 0:
                continue
            cur, nxt = self.net.layers[i], self.net.layers[i + 1]
            b = self.net.bound(i)
            cur.weight[idx] = torch.empty(len(idx), cur.in_features, dtype=cur.weight.dtype).uniform_(
                -b, b, generator=self.gen)
            if cur.bias is not None:
                cur.bias[idx] = 0.0
            nxt.weight[:, idx] = 0.0
            _reset_opt_entries(self.opt, cur.weight, cur.bias, nxt.weight, idx, reset_step=False)
            self.n_recycled[i] += len(idx)

    def _extra_state(self):
        return {"n_recycled": list(self.n_recycled)}

    def _load_extra(self, d):
        self.n_recycled = [int(a) for a in d["n_recycled"]]

    def _extra_diagnostics(self):
        return {"n_recycled": list(self.n_recycled)}

    def config(self):
        return {**super().config(), "tau": self.tau, "period": self.period}

    def notes(self):
        return f"dormant-unit recycling; recycled per layer so far {self.n_recycled}"


class ShrinkPerturb(NeuralLearner):
    """Shrink & Perturb.
    mode="boundary" (Ash & Adams, NeurIPS 2020, "On Warm-Starting Neural Network Training"): at every boundary
      theta <- shrink * theta + perturb * theta_fresh, theta_fresh a fresh draw from the initialisation, exactly as the
      official shrink_perturb() [CODE JordanAsh/warm_start/run.py:shrink_perturb@master 2026-12-08] with its defaults
      shrink 0.4, perturb 0.1; the optimiser is re-created (a new training run starts from the warm start).
    mode="step" (the continual variant of Dohare et al. 2024 [CODE loss-of-plasticity/lop/algos/bp.py:perturb]):
      L2 weight decay through the optimiser plus N(0, sigma^2) noise added to every weight and bias after every step."""

    def __init__(self, in_dim, out_dim, kind="classification", mode: str = "boundary", shrink: float = 0.4,
                 perturb: float = 0.1, sigma: float = 1e-4, reset_opt: bool = True, name=None, **kw):
        assert mode in ("boundary", "step")
        self.mode, self.shrink, self.perturb, self.sigma = mode, float(shrink), float(perturb), float(sigma)
        self.reset_opt = bool(reset_opt)
        if mode == "step":
            kw.setdefault("weight_decay", 1e-4)
        super().__init__(in_dim, out_dim, kind,
                         name=name or (f"snp-boundary[{shrink:g},{perturb:g}]" if mode == "boundary"
                                       else f"snp-step[wd={kw.get('weight_decay')},s={sigma:g}]"), **kw)

    @torch.no_grad()
    def _consolidate(self, task_id):
        if self.mode != "boundary":
            return
        fresh = MLP(self.in_dim, self.hidden, self.out_dim, self.activation, dtype=self.dtype, gen=self.gen)
        for p, q in zip(self.net.parameters(), fresh.parameters()):
            p.copy_(self.shrink * p + self.perturb * q)
        if self.reset_opt:
            self.opt = self._make_opt()

    @torch.no_grad()
    def _post_step(self, X, Y, task_id):
        if self.mode != "step" or self.sigma <= 0:
            return
        for p in self.net.parameters():
            p.add_(torch.empty_like(p).normal_(0.0, self.sigma, generator=self.gen))

    def config(self):
        return {**super().config(), "mode": self.mode, "shrink": self.shrink, "perturb": self.perturb,
                "sigma": self.sigma, "reset_opt": self.reset_opt}

    def notes(self):
        return f"shrink&perturb mode={self.mode}"
