"""cam_live.feedback.value — the goal-conditioned, learned value of observed consequences (directive sections 5 C, 7, 8,
10, 14).

    V(t | g) = sum over consequence events e of decision t observed so far   w_theta(g, m_e, h_e, rho_e) * delta_e / s_m

* ``delta_e`` is the credited change of event e (``feedback.ledger``), ``s_m`` a running scale of metric m's
  changes, ``h_e`` the horizon of the event since its origin, ``rho_e`` its reliability and provenance.
* ``w_theta(g, m, ...)`` is a small network of the goal's embedding, the metric descriptor's embedding (meaning, unit,
  semantics, scope, source: ``MetricDescriptor.text``) and the event's context. Nothing fixes the sign or size of any
  metric's weight: views, replies or a removal are worth what the verified outcomes say they are worth *for this
  goal*, and an unfamiliar metric or objective gets the weight its description and goal suggest from what was
  learned on others (transfer through the shared embeddings).
* Linear in the observed changes: the value of a decision is the sum of its events' values, and the value of an
  interval is the sum of the events observed in it, so the same model is fitted to per-decision verified progress
  *and* to unattributed changes of the objective's verified level (return decomposition), and correlated metrics
  that report the same consequence share its weight in a joint fit instead of each being credited with it.
* Output layer initialised at zero: an untrained model values every consequence at 0 (absence of evidence is not
  value). Uncertainty: a bootstrapped ensemble (Poisson(1) weights per member and sample); the provisional value is
  the ensemble mean shrunk by its epistemic spread, ``mean * mean^2 / (mean^2 + var)``.
* Targets are verified outcomes only (``reward.inner.verified_progress`` annotations, signed verifier level
  readings). A value computed by this module is an *estimate*, labelled so wherever it is used and never stored or
  counted as an outcome.

Never-trained controls (``placebo``): the same architecture with a random, non-zero output layer, and the fixed
"more is better" proxy sum_e symlog(delta_e) — what ``feedback.authority`` requires the learned value to beat.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .ledger import ConsequenceEvent
from .metrics import PROVENANCES, SEMANTICS, MetricDescriptor, MetricRegistry

Embedder = Callable[[Sequence[str]], Tensor]


# ================================================================================================= text embeddings
class HashEmbedder:
    """Deterministic bag of hashed words and character trigrams, L2-normalised: texts that share words share
    directions. The fallback when no model encoder is given (tests, diagnostics); the agent passes the shared
    network's semantic encoder (``model.encode_goals``) instead."""

    def __init__(self, dim: int = 64, seed: int = 0):
        self.dim, self.seed = int(dim), int(seed)
        self._cache: Dict[str, Tensor] = {}

    def _one(self, s: str) -> Tensor:
        v = torch.zeros(self.dim, dtype=torch.float32)
        words = [w for w in "".join(c if c.isalnum() else " " for c in s.lower()).split() if w]
        grams = words + [w[i:i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for g in grams:
            h = int(hashlib.blake2b(f"{self.seed}|{g}".encode(), digest_size=8).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        n = float(v.norm())
        return v / n if n > 0 else v

    def __call__(self, texts: Sequence[str]) -> Tensor:
        out = []
        for s in texts:
            if s not in self._cache:
                self._cache[s] = self._one(s)
            out.append(self._cache[s])
        return torch.stack(out) if out else torch.zeros(0, self.dim)


# ================================================================================================= configuration
@dataclass
class ValueConfig:
    enabled: bool = False
    d_proj: int = 16
    hidden: int = 32
    n_members: int = 5
    lr: float = 3e-3
    weight_decay: float = 1e-4
    l2_out: float = 1e-2              # pull of every weight w towards 0 (prior: a consequence has no value)
    steps_per_fit: int = 40
    batch: int = 64
    refit_every: int = 8              # new verified targets between refits (one refit = one model version)
    max_samples: int = 4096
    min_samples: int = 8              # no fit (and no value other than 0) before this many verified targets
    n_placebo: int = 8
    placebo_std: float = 0.5
    scale_min_events: int = 20        # s_m is frozen once a metric has this many changes
    seed: int = 0


def symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def _horizon_feats(h: Optional[float]) -> List[float]:
    x = math.log1p(max(0.0, float(h))) if h is not None else 0.0
    return [x / 12.0, (x / 12.0) ** 2, 1.0 if h is None else 0.0]


N_CTX = 3 + 2 + len(PROVENANCES) + len(SEMANTICS)


# ================================================================================================= network
class _WeightNet(nn.Module):
    """w(g, m, ctx) for one ensemble member."""

    def __init__(self, d_emb: int, cfg: ValueConfig, out_std: float = 0.0):
        super().__init__()
        p, h = cfg.d_proj, cfg.hidden
        self.pg, self.pm = nn.Linear(d_emb, p), nn.Linear(d_emb, p)
        self.body = nn.Sequential(nn.Linear(3 * p + N_CTX, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.out = nn.Linear(h, 1)
        if out_std > 0:
            nn.init.normal_(self.out.weight, std=out_std)
        else:
            nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.icpt = nn.Sequential(nn.Linear(d_emb, h), nn.SiLU(), nn.Linear(h, 2))   # decision / per-hour intercepts
        nn.init.zeros_(self.icpt[-1].weight)
        nn.init.zeros_(self.icpt[-1].bias)

    def forward(self, eg: Tensor, em: Tensor, ctx: Tensor) -> Tensor:
        a, b = self.pg(eg), self.pm(em)
        return self.out(self.body(torch.cat([a * b, a, b, ctx], -1))).squeeze(-1)


@dataclass
class Sample:
    """One verified target and the consequences it is fitted to. ``kind``: "decision" (y = the decision's verified
    progress; events = its own events observed by ``at``) or "interval" (y = the verified level change over an
    interval of length ``dt_s``; events = every event observed in it)."""
    goal: str
    events: List[Tuple[str, float, Optional[float], float, str, str]]   # (metric, delta, horizon, rel, prov, sem)
    y: float
    kind: str = "decision"
    dt_s: float = 0.0
    key: str = ""
    weight: float = 1.0


class ConsequenceValue:
    """The learned value model with its ensemble, scales, training buffer and never-trained controls."""

    def __init__(self, registry: MetricRegistry, cfg: Optional[ValueConfig] = None,
                 embed: Optional[Embedder] = None, d_emb: Optional[int] = None):
        self.cfg = cfg or ValueConfig()
        self.registry = registry
        self.embed = embed or HashEmbedder(dim=d_emb or 64, seed=self.cfg.seed)
        probe = self.embed(["probe"])
        self.d_emb = int(probe.shape[-1])
        g = torch.Generator().manual_seed(1_000 + self.cfg.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2_000 + self.cfg.seed)
            self.members = nn.ModuleList([_WeightNet(self.d_emb, self.cfg) for _ in range(self.cfg.n_members)])
            # initialise each member's body differently (the zero output keeps every member's value at 0)
            self.placebos = nn.ModuleList([_WeightNet(self.d_emb, self.cfg, out_std=self.cfg.placebo_std)
                                           for _ in range(self.cfg.n_placebo)])
        for p in self.placebos.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.members.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        self.scales: Dict[str, Tuple[float, int]] = {}     # metric -> (mean |delta|, n)
        self.y_scale: Tuple[float, int] = (0.0, 0)
        self.samples: List[Sample] = []
        self.version = 0                                     # number of refits
        self.n_targets = 0
        self._since_fit = 0
        self.rng = random.Random(self.cfg.seed)
        self._gen = g
        self.fit_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------------------------------- features
    def note_event(self, ev: ConsequenceEvent) -> None:
        """Running scale of a metric's changes (frozen after ``scale_min_events``)."""
        if ev.delta is None or ev.delta == 0:
            return
        s, n = self.scales.get(ev.metric, (0.0, 0))
        if n >= self.cfg.scale_min_events:
            return
        self.scales[ev.metric] = ((s * n + abs(float(ev.delta))) / (n + 1), n + 1)

    def scale(self, metric: str) -> float:
        s, n = self.scales.get(metric, (0.0, 0))
        return s if (n > 0 and s > 0) else 1.0

    @staticmethod
    def event_tuple(ev: ConsequenceEvent, registry: MetricRegistry) -> Optional[Tuple[str, float, Optional[float],
                                                                                         float, str, str]]:
        if ev.delta is None:
            return None
        m = registry.get(ev.metric)
        sem = m.semantics if m is not None else "level"
        return (ev.metric, float(ev.delta), ev.horizon_s, float(ev.reliability), ev.provenance, sem)

    def _tensors(self, goal: str, events: Sequence[Tuple[str, float, Optional[float], float, str, str]]
                 ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """(e_g [n, D], e_m [n, D], ctx [n, N_CTX], x [n]) for the events of one sample."""
        n = len(events)
        eg = self.embed([goal]).expand(n, -1)
        texts = []
        for m, *_ in events:
            d = self.registry.get(m)
            texts.append(d.text() if d is not None else m)
        em = self.embed(texts)
        ctx = torch.zeros(n, N_CTX)
        x = torch.zeros(n)
        for i, (m, delta, h, rel, prov, sem) in enumerate(events):
            hf = _horizon_feats(h)
            ctx[i, :3] = torch.tensor(hf)
            ctx[i, 3] = float(rel)
            ctx[i, 4] = 1.0 if prov == "verifier" else 0.0
            if prov in PROVENANCES:
                ctx[i, 5 + PROVENANCES.index(prov)] = 1.0
            if sem in SEMANTICS:
                ctx[i, 5 + len(PROVENANCES) + SEMANTICS.index(sem)] = 1.0
            x[i] = float(delta) / self.scale(m)
        return eg, em, ctx, x

    # ------------------------------------------------------------------------------------------- values
    def _values(self, nets: Sequence[_WeightNet], goal: str, events: Sequence[Tuple[Any, ...]], *, kind: str,
                dt_s: float, grad: bool = False) -> Tensor:
        """[len(nets)] value of one sample under each net (intercept included for fitting only when asked)."""
        if not events or not len(nets):
            return torch.zeros(len(nets))
        eg, em, ctx, x = self._tensors(goal, events)
        ctx_g = torch.enable_grad() if grad else torch.no_grad()
        with ctx_g:
            return torch.stack([(net(eg, em, ctx) * x).sum() for net in nets])

    def value(self, goal: str, events: Sequence[ConsequenceEvent]) -> Dict[str, Any]:
        """The estimate for one decision (or interval): ensemble mean, epistemic std, the shrunk provisional value,
        and every never-trained control's value. ``trained`` is False before the first fit (values are then 0)."""
        tup = [t for t in (self.event_tuple(e, self.registry) for e in events) if t is not None]
        v = self._values(list(self.members), goal, tup, kind="decision", dt_s=0.0)
        mean = float(v.mean()) if len(v) else 0.0
        var = float(v.var(unbiased=True)) if len(v) > 1 else 0.0
        prov = mean * (mean * mean / (mean * mean + var)) if (mean * mean + var) > 0 else 0.0
        pl = self._values(list(self.placebos), goal, tup, kind="decision", dt_s=0.0).tolist() if len(self.placebos) \
            else []
        fixed = sum(symlog(t[1]) for t in tup)
        return {"mean": mean, "std": math.sqrt(max(var, 0.0)), "provisional": prov, "n_events": len(tup),
                "placebo": pl + [fixed], "fixed_proxy": fixed, "version": self.version,
                "trained": self.version > 0, "label": "estimate"}

    def weights(self, goal: str, metrics: Sequence[str], horizon_s: Optional[float] = 3600.0) -> Dict[str, float]:
        """Learned value per typical change (one running scale ``s_m``) of each metric for ``goal`` (diagnostic)."""
        out = {}
        for m in metrics:
            d = self.registry.get(m)
            tup = [(m, self.scale(m), horizon_s, d.reliability if d else 0.5, d.provenance if d else "",
                    d.semantics if d else "level")]
            out[m] = float(self._values(list(self.members), goal, tup, kind="decision", dt_s=0.0).mean())
        return out

    # ------------------------------------------------------------------------------------------- learning
    def add_sample(self, s: Sample) -> bool:
        """Add one verified target. Returns True when it triggered a refit (a new model version)."""
        if not math.isfinite(s.y):
            return False
        if s.key:
            self.samples = [x for x in self.samples if x.key != s.key]
        self.samples.append(s)
        if len(self.samples) > self.cfg.max_samples:
            del self.samples[:len(self.samples) - self.cfg.max_samples]
        m, n = self.y_scale
        self.y_scale = ((m * n + abs(s.y)) / (n + 1), n + 1)
        self.n_targets += 1
        self._since_fit += 1
        if len(self.samples) >= self.cfg.min_samples and self._since_fit >= self.cfg.refit_every:
            self.fit()
            return True
        return False

    def fit(self, steps: Optional[int] = None) -> Dict[str, Any]:
        """Bootstrapped fit of every member on the buffer: squared error of (value + intercept) against the
        verified target, in units of the target's typical size, plus an L2 pull of every weight towards 0."""
        steps = self.cfg.steps_per_fit if steps is None else int(steps)
        ys = max(self.y_scale[0], 1e-6)
        if not self.samples:
            return {}
        S = len(self.samples)
        # per-sample tensors once per fit (scales are those of this moment)
        cache = []
        for s in self.samples:
            eg1 = self.embed([s.goal])
            cache.append((eg1, self._tensors(s.goal, s.events) if s.events else None))
        y = torch.tensor([s.y for s in self.samples]) / ys
        is_dec = torch.tensor([s.kind == "decision" for s in self.samples])
        dt_h = torch.tensor([s.dt_s / 3600.0 for s in self.samples])
        sw = torch.tensor([s.weight for s in self.samples])
        # Poisson(1) bootstrap weight of each sample, per member (fixed for this fit)
        boot = torch.tensor([[self._poisson1() for _ in range(S)] for _ in self.members], dtype=torch.float32)
        losses = []
        for _ in range(steps):
            idx = self.rng.sample(range(S), min(self.cfg.batch, S))
            egs = torch.cat([cache[i][0] for i in idx])
            ev = [(j, cache[i][1]) for j, i in enumerate(idx) if cache[i][1] is not None]
            if ev:
                EG = torch.cat([t[0] for _, t in ev])
                EM = torch.cat([t[1] for _, t in ev])
                CX = torch.cat([t[2] for _, t in ev])
                X = torch.cat([t[3] for _, t in ev])
                seg = torch.cat([torch.full((t[3].shape[0],), j, dtype=torch.long) for j, t in ev])
            tot = torch.zeros(())
            ii = torch.tensor(idx)
            for k, net in enumerate(self.members):
                ic = net.icpt(egs)
                base = torch.where(is_dec[ii], ic[:, 0], ic[:, 1] * dt_h[ii])
                pred, reg = base, torch.zeros(())
                if ev:
                    wv = net(EG, EM, CX)
                    pred = pred + torch.zeros(len(idx)).index_add(0, seg, wv * X)
                    reg = (wv ** 2).mean()
                w = boot[k][ii] * sw[ii]
                if float(w.sum()) <= 0:
                    continue
                tot = tot + (w * ((pred - y[ii]) ** 2)).sum() / w.sum() + self.cfg.l2_out * reg
            self.opt.zero_grad()
            tot.backward()
            self.opt.step()
            losses.append(float(tot.detach()) / max(1, len(self.members)))
        self.version += 1
        self._since_fit = 0
        rec = {"version": self.version, "samples": len(self.samples), "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None, "steps": steps}
        self.fit_log = (self.fit_log + [rec])[-256:]
        return rec

    def _poisson1(self) -> int:
        L, k, p = math.exp(-1.0), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        return {"members": self.members.state_dict(), "placebos": self.placebos.state_dict(),
                "opt": self.opt.state_dict(), "scales": {k: list(v) for k, v in self.scales.items()},
                "y_scale": list(self.y_scale), "version": self.version, "n_targets": self.n_targets,
                "since_fit": self._since_fit,
                "samples": [s.__dict__ for s in self.samples[-self.cfg.max_samples:]]}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.members.load_state_dict(d["members"])
        self.placebos.load_state_dict(d["placebos"])
        self.opt.load_state_dict(d["opt"])
        self.scales = {k: (float(v[0]), int(v[1])) for k, v in (d.get("scales") or {}).items()}
        self.y_scale = (float(d["y_scale"][0]), int(d["y_scale"][1]))
        self.version, self.n_targets = int(d["version"]), int(d["n_targets"])
        self._since_fit = int(d.get("since_fit", 0))
        self.samples = [Sample(**{**s, "events": [tuple(e) for e in s["events"]]}) for s in d.get("samples", [])]
