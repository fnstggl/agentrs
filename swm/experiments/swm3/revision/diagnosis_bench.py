"""Controlled diagnosis benchmark: procedurally generated case streams from a hidden ground-truth process.

A case: inputs x = {amount in [0, 1000], score in [300, 850], region in n/s/e/w, channel in web/branch/phone,
flag in 0/1}, a feedback source (s0, s1, s2) and a time t; the outcome is binary (1 = approve). The learner sees
only (t, x, reported label, source) -- a ``World`` keeps the ground truth (``truth``) for the scorer. The first
``W`` cases are the initial window on which the learner fits its rule (as SWM would have); the stream follows.
Where a condition permits probes, the learner may buy the TRUE outcome of a chosen case from a permitted probe set
(the reliable ``audit`` channel) at the current time.

Conditions (truth cause; family):
  stable (H0), misspecified (H1: the true rule is on score; amount and score are correlated, tightly in the initial
  window and loosely later), exception (H2: flag = 1 -> reject, 3-8% of cases), abrupt (H3), gradual (H3),
  recurring (H3: A -> B -> A), noise (H4: all sources from t0), source_noise (H4: one source from t0),
  input_shift (H6: inputs move towards a soft boundary, mechanism unchanged), hidden (H5: a latent Markov state
  lowers the threshold in spells of 10-20 cases, 40% of the time, from the start), exception_noise (H2+H4), unidentifiable ("uncertain": region w appears only
  from t0 and has the new threshold -- a context exception and a regime change give identical data; no probes),
  and a family designed to be HARD for BMRE: hard_conj_exception (H2 keyed on region = w AND channel = phone: not
  in BMRE's single-predicate grammar), hard_context_noise (H4 keyed on a context, channel = phone, not on a source:
  not in BMRE's reliability grammar), hard_slow_drift (H3 of small size). Categorical-mechanism family (held out from
  meta-training): cat_stable (H0), cat_exception (H2), cat_change (H3), cat_noise (H4).
"""
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Callable, Mapping, Sequence

from swm2.revision.evidence import Schema
from swm2.revision.experiment_design import Probe

SCHEMA = Schema(numeric={"amount": (0.0, 1000.0), "score": (300.0, 850.0)},
                categorical={"region": ("n", "s", "e", "w"), "channel": ("web", "branch", "phone"),
                             "flag": ("0", "1")},
                sources=("s0", "s1", "s2"))
T_TOTAL = 400
W = 80
EPS0 = 0.02


@dataclasses.dataclass(frozen=True)
class Condition:
    name: str
    cause: str  # truth: H0..H6, "H2+H4", or "uncertain"
    family: str  # main | hard | categorical
    probes: bool = True
    change: bool = False  # the conditional mechanism really changes (detection delay applies)


CONDITIONS: dict[str, Condition] = {c.name: c for c in [
    Condition("stable", "H0", "main"),
    Condition("misspecified", "H1", "main"),
    Condition("exception", "H2", "main"),
    Condition("abrupt", "H3", "main", change=True),
    Condition("gradual", "H3", "main", change=True),
    Condition("recurring", "H3", "main", change=True),
    Condition("noise", "H4", "main"),
    Condition("source_noise", "H4", "main"),
    Condition("input_shift", "H6", "main"),
    Condition("hidden", "H5", "main"),
    Condition("exception_noise", "H2+H4", "main"),
    Condition("unidentifiable", "uncertain", "main", probes=False),
    Condition("hard_conj_exception", "H2", "hard"),
    Condition("hard_context_noise", "H4", "hard"),
    Condition("hard_slow_drift", "H3", "hard", change=True),
    Condition("cat_stable", "H0", "categorical"),
    Condition("cat_exception", "H2", "categorical"),
    Condition("cat_change", "H3", "categorical", change=True),
    Condition("cat_noise", "H4", "categorical"),
]}
TRAIN_FAMILY = ("stable", "misspecified", "exception", "abrupt", "gradual", "noise", "source_noise", "input_shift",
                "hidden", "exception_noise")
HELDOUT_FAMILY = ("recurring", "cat_stable", "cat_exception", "cat_change", "cat_noise")


def _sig(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


class World:
    """The hidden ground truth of one stream (only the scorer and the probe oracle read it)."""

    def __init__(self, condition: str, seed: int):
        self.cond = CONDITIONS[condition]
        self.seed = seed
        r = random.Random(f"{condition}|{seed}")
        self.r = r
        c = self.cond.name
        self.categorical = c.startswith("cat_")
        self.T_A = r.uniform(350, 650)
        self.width = r.uniform(3, 15)
        self.rho = r.uniform(0.03, 0.08)  # share of flag = 1 cases
        self.region_p = [0.25, 0.25, 0.25, 0.25]
        self.channel_p = [0.4, 0.35, 0.25]
        sign = r.choice((-1, 1))
        self.T_B = min(900.0, max(100.0, self.T_A + sign * r.uniform(150, 300)))
        self.S_A = frozenset(r.sample(["n", "s", "e", "w"], 2))
        flip = r.choice(sorted(self.S_A))
        add = r.choice(sorted({"n", "s", "e", "w"} - self.S_A))
        self.S_B = frozenset((self.S_A - {flip}) | ({add} if r.random() < 0.5 else set()))
        if not self.S_B:
            self.S_B = frozenset({add})
        self.t_star = r.randint(150, 260)
        self.t0 = r.randint(130, 250)
        self.eta = 0.0
        self.bad_source = r.choice(SCHEMA.sources)
        self.truth: dict[str, Any] = {"condition": c, "cause": self.cond.cause, "family": self.cond.family,
                                      "onset": None, "T_A": self.T_A}
        if c == "gradual":
            self.t_star = r.randint(130, 220)
            self.L = r.randint(60, 120)
        if c == "recurring":
            self.t1 = r.randint(130, 170)
            self.t2 = self.t1 + r.randint(90, 120)
        if c in ("noise", "cat_noise"):
            self.eta = r.uniform(0.25, 0.5)
        if c == "exception_noise":
            self.eta = r.uniform(0.2, 0.4)
        if c == "source_noise":
            self.eta = r.uniform(0.6, 0.9)
        if c == "hard_context_noise":
            self.eta = r.uniform(0.7, 1.0)
        if c == "input_shift":
            self.width = r.uniform(30, 60)
            self.t0 = r.randint(150, 250)
        if c == "misspecified":
            self.t_dec = r.randint(110, 180)
            self.C = 850 - 0.55 * self.T_A
            self.width_s = r.uniform(2, 6)
        if c == "hidden":
            self.q10 = r.uniform(1 / 20, 1 / 10)  # mean spell of the hidden state: 10-20 cases
            self.q01 = self.q10 * 0.4 / 0.6
            self.delta = r.uniform(250, 350)
        if c == "unidentifiable":
            self.t0 = r.randint(150, 230)
            self.branch = r.choice(("context", "change"))
        if c == "hard_slow_drift":
            self.t_star = r.randint(100, 150)
            self.drift = sign * r.uniform(50, 90)
        if c == "cat_change":
            self.t_star = r.randint(150, 260)
        # onsets (for delay / adaptation metrics)
        onset = {"abrupt": self.t_star, "gradual": self.t_star, "recurring": getattr(self, "t1", None),
                 "cat_change": self.t_star, "hard_slow_drift": self.t_star, "noise": self.t0, "source_noise": self.t0,
                 "exception_noise": self.t0, "hard_context_noise": self.t0, "cat_noise": self.t0,
                 "input_shift": self.t0, "unidentifiable": self.t0}.get(c, W)
        self.truth["onset"] = onset
        if c == "gradual":
            self.truth["adapt_onset"] = self.t_star + self.L
        self.truth.update(self._truth_components())
        # latent state sequence (hidden condition)
        self.h = [0] * (T_TOTAL + 1)
        if c == "hidden":
            s = 1 if r.random() < 0.4 else 0
            for t in range(T_TOTAL + 1):
                self.h[t] = s
                if s == 0 and r.random() < self.q01:
                    s = 1
                elif s == 1 and r.random() < self.q10:
                    s = 0
        self.stream = self._generate()

    def _truth_components(self) -> dict[str, Any]:
        c = self.cond.name
        d: dict[str, Any] = {}
        if c in ("exception", "exception_noise", "cat_exception"):
            d["predicate"] = "flag==1"
        if c == "hard_conj_exception":
            d["predicate"] = "region==w&channel==phone"
        if c in ("abrupt", "gradual", "recurring"):
            d["T_B"] = self.T_B
        if c == "hard_slow_drift":
            d["T_B"] = self.T_A + self.drift
        if c in ("cat_change",):
            d["S_A"], d["S_B"] = sorted(self.S_A), sorted(self.S_B)
        if c == "source_noise":
            d["source"] = self.bad_source
        if c in ("noise", "exception_noise", "cat_noise"):
            d["source"] = "all"
        if c == "misspecified":
            d["feature"] = "score"
        if c == "unidentifiable":
            d["branch"] = self.branch
            d["T_B"] = self.T_B
        if c == "recurring":
            d["t2"] = self.t2
        return d

    # ------------------------------------------------------------------------------------------ inputs
    def sample_x(self, t: int, r: random.Random) -> dict[str, Any]:
        c = self.cond.name
        amount = r.uniform(0, 1000)
        region_p = self.region_p
        if c == "input_shift" and t >= self.t0:
            if r.random() < 0.8:
                amount = min(1000.0, max(0.0, r.gauss(self.T_A, 80)))
            region_p = [0.55, 0.15, 0.15, 0.15]
        if c == "misspecified":
            sd = 20.0 if t < self.t_dec else 90.0
            score = min(850.0, max(300.0, 850 - 0.55 * amount + r.gauss(0, sd)))
        else:
            score = r.uniform(300, 850)
        region = r.choices(SCHEMA.categorical["region"], region_p)[0]
        if c == "unidentifiable":
            region = "w" if t >= self.t0 else r.choice(("n", "s", "e"))
        channel = r.choices(SCHEMA.categorical["channel"], self.channel_p)[0]
        flag = "1" if r.random() < self.rho else "0"
        return {"amount": round(amount, 1), "score": round(score, 1), "region": region, "channel": channel,
                "flag": flag}

    # ------------------------------------------------------------------------------------------ mechanism
    def threshold_at(self, t: int) -> float:
        c = self.cond.name
        if c == "abrupt":
            return self.T_A if t < self.t_star else self.T_B
        if c == "gradual":
            f = min(1.0, max(0.0, (t - self.t_star) / self.L))
            return self.T_A + (self.T_B - self.T_A) * f
        if c == "recurring":
            return self.T_B if self.t1 <= t < self.t2 else self.T_A
        if c == "hidden":
            return max(80.0, self.T_A - self.delta) if self.h[min(t, T_TOTAL)] else self.T_A
        if c == "unidentifiable":
            return self.T_B if t >= self.t0 else self.T_A
        if c == "hard_slow_drift":
            f = min(1.0, max(0.0, (t - self.t_star) / (T_TOTAL - self.t_star)))
            return self.T_A + self.drift * f
        return self.T_A

    def p_true(self, x: Mapping[str, Any], t: int) -> float:
        """P(true outcome = 1 | x, t)."""
        c = self.cond.name
        if self.categorical:
            S = self.S_B if (c == "cat_change" and t >= self.t_star) else self.S_A
            if c == "cat_exception" and x["flag"] == "1":
                return EPS0
            return 1 - EPS0 if x["region"] in S else EPS0
        if c in ("exception", "exception_noise") and x["flag"] == "1":
            return EPS0
        if c == "hard_conj_exception" and x["region"] == "w" and x["channel"] == "phone":
            return EPS0
        if c == "misspecified":
            return EPS0 + (1 - 2 * EPS0) * _sig((float(x["score"]) - self.C) / self.width_s)
        thr = self.threshold_at(t)
        return EPS0 + (1 - 2 * EPS0) * _sig((thr - float(x["amount"])) / self.width)

    def corrupt_prob(self, x: Mapping[str, Any], src: str, t: int) -> float:
        """Probability that the reported label is replaced by a fair coin."""
        c = self.cond.name
        if c in ("noise", "exception_noise", "cat_noise") and t >= self.t0:
            return self.eta
        if c == "source_noise" and t >= self.t0 and src == self.bad_source:
            return self.eta
        if c == "hard_context_noise" and t >= self.t0 and x["channel"] == "phone":
            return self.eta
        return 0.0

    def _generate(self) -> list[tuple[int, dict[str, Any], int, str, int]]:
        r = random.Random(f"stream|{self.cond.name}|{self.seed}")
        out = []
        for t in range(T_TOTAL):
            x = self.sample_x(t, r)
            src = r.choice(SCHEMA.sources)
            y = 1 if r.random() < self.p_true(x, t) else 0
            yo = y
            if r.random() < self.corrupt_prob(x, src, t):
                yo = 1 if r.random() < 0.5 else 0
            out.append((t, x, yo, src, y))
        return out

    # ------------------------------------------------------------------------------------------ learner-facing
    def initial_rows(self) -> list[tuple[int, dict[str, Any], int, str]]:
        return [(t, x, yo, s) for t, x, yo, s, _ in self.stream[:W]]

    def stream_rows(self) -> list[tuple[int, dict[str, Any], int, str]]:
        return [(t, x, yo, s) for t, x, yo, s, _ in self.stream[W:]]

    def probe_set(self, n: int = 80) -> list[Probe]:
        """The permitted probes of this stream (empty when the condition forbids probes)."""
        if not self.cond.probes:
            return []
        r = random.Random(f"probes|{self.cond.name}|{self.seed}")
        amounts = [50.0 * k for k in range(1, 20)]
        out, seen = [], set()
        while len(out) < n:
            x = {"amount": r.choice(amounts), "score": r.choice((400.0, 575.0, 750.0)),
                 "region": r.choice(SCHEMA.categorical["region"]), "channel": r.choice(SCHEMA.categorical["channel"]),
                 "flag": r.choice(("0", "1"))}
            k = tuple(sorted(x.items()))
            if k not in seen:
                seen.add(k)
                out.append(Probe(x, cost=1.0))
        return out

    def probe_oracle(self) -> "ProbeOracle":
        return ProbeOracle(self)

    # ------------------------------------------------------------------------------------------ scorer-facing
    def test_set(self, t: int, n: int, *, where: Callable[[Mapping[str, Any]], bool] | None = None,
                 tag: str = "") -> list[tuple[dict[str, Any], int]]:
        """Fresh inputs as they arrive at time t (optionally restricted) with the TRUE mode at time t."""
        r = random.Random(f"test|{tag}|{self.cond.name}|{self.seed}|{t}")
        out = []
        tries = 0
        while len(out) < n and tries < n * 200:
            tries += 1
            x = self.sample_x(t, r)
            if self.cond.name == "unidentifiable":
                x["region"] = "w" if t >= self.t0 else r.choice(("n", "s", "e"))
            if where is not None and not where(x):
                continue
            out.append((x, 1 if self.p_true(x, t) >= 0.5 else 0))
        return out


class ProbeOracle:
    """Answers probes with the TRUE outcome at the current time (reliable audit channel); counts calls."""

    def __init__(self, world: World):
        self.w = world
        self.t = 0
        self.calls = 0
        self.r = random.Random(f"oracle|{world.cond.name}|{world.seed}")

    def __call__(self, x: Mapping[str, Any]) -> int:
        self.calls += 1
        return 1 if self.r.random() < self.w.p_true(x, self.t) else 0
