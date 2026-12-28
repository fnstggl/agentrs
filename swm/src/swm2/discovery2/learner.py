"""One interface for all learners, and the integrated agent.

Persistent parts (kept between worlds): representation (network features), inference (its learned prior and shrinking, the habits of the program learner), library (executable abstractions), policy (value network).
Temporary parts (one world): a belief ``b`` = runs, explanations with weights, programs on trial. ``swap`` and ``reset`` exchange single persistent parts, so every claim can be tested by taking the part away.
"""
from __future__ import annotations

import copy
import pickle

import numpy as np
import torch

from . import hybrid as H
from . import induce as I
from . import labs as L
from . import probe
from . import scholar as Z
from .rec import art, rng, stable_seed


class Learner:
    """begin(spec) -> b; observe(b, ob); predict(b, y0, U, T) -> [B,T+1,N]; state(b) -> numbers that describe the belief; choose(b, r) -> action."""

    def begin(self, spec):
        raise NotImplementedError

    def observe(self, b, ob):
        raise NotImplementedError

    def predict(self, b, y0, U, T):
        raise NotImplementedError

    def state(self, b):
        raise NotImplementedError

    def choose(self, b, r):
        return L.filling(b["spec"], b["acts"], r)

    def clone(self):
        return copy.deepcopy(self)


class Programs(Learner):
    """Scholar (prior None) or Hybrid with a library."""

    def __init__(self, library=None, prior=None, make=None):
        self.s = make() if make else H.learner(prior, library or Z.Library(Z.BASE), seed=0)

    def begin(self, spec):
        return {"spec": spec, "acts": [], "b": self.s.begin(spec)}

    def observe(self, b, ob, a=None):
        b["acts"] = b["acts"] + ([a] if a else [])
        self.s.update(b["b"], ob)
        return b

    def predict(self, b, y0, U, T):
        return self.s.predict(b["b"], y0, U, T)

    def state(self, b):
        z = b["b"]
        out = [float(len(z.runs))] + [h["weight"] for h in z.hyps]
        for h in z.hyps[:1]:
            out += np.ravel(h["net"]).tolist() if "net" in h else []
            out += [float(np.sum(v)) for e in h.get("eq", []) for v in (e.get("coef", 0.0),)]
        return np.array(out, float)


class Net(Learner):
    """A neural learner of ``nets`` fed one run at a time."""

    def __init__(self, tag=None, net=None):
        from . import nets
        self.net = net if net is not None else nets.get(tag)
        self.net.eval()

    def begin(self, spec):
        return {"spec": spec, "acts": [], "runs": [], "z": None}

    def _pack(self, b, y0, U, T):
        from .packs import MMAX, NMAX
        s, K, Q = b["spec"], len(b["runs"]), len(y0)
        n, m, sc, To = s["N"], s["M"], np.asarray(s["size"], float), s["T"]
        D = {"y": np.zeros((1, K, To + 1, NMAX), np.float32), "U": np.zeros((1, K, To, MMAX), np.float32), "n": np.zeros((1, K), np.int64), "sig": np.zeros((1, K, NMAX), np.float32), "q": np.zeros((1, Q, T + 1, NMAX), np.float32),
             "V": np.zeros((1, Q, T, MMAX), np.float32), "TL": np.array([T]), "size": np.ones((1, NMAX), np.float32), "N": np.array([n]), "M": np.array([m]), "dt": np.array([s["dt"]], np.float32), "family": np.array(["?"])}
        for k, o in enumerate(b["runs"]):
            t = o["T"]
            D["y"][0, k, :t + 1, :n], D["U"][0, k, :t, :m], D["n"][0, k], D["sig"][0, k, :n] = o["y"] / sc, o["U"], t, o["sigma"] / sc
            D["y"][0, k, t + 1:, :n] = o["y"][-1] / sc
        D["q"][0, :, 0, :n], D["V"][0, :, :, :m] = np.asarray(y0) / sc, U
        return D, sc, n

    def observe(self, b, ob, a=None):
        b["acts"], b["runs"], b["z"] = b["acts"] + ([a] if a else []), b["runs"] + [ob], None
        return b

    def _belief(self, b, y0, U, T):
        from .nets import Ev
        D, sc, n = self._pack(b, y0, U, T)
        ev = Ev(D, np.array([0]), len(b["runs"]), np.arange(len(y0)))
        return ev, self.net.infer(ev, len(b["runs"])), sc, n

    @torch.no_grad()
    def predict(self, b, y0, U, T):
        if not b["runs"]:
            return np.repeat(np.asarray(y0, float)[:, None], T + 1, 1)
        ev, z, sc, n = self._belief(b, y0, U, T)
        return self.net.rollout(z, ev, ev.q[:, :, 0], ev.QU, T)[0, :, :, :n].numpy().astype(float) * sc

    @torch.no_grad()
    def state(self, b):
        if not b["runs"]:
            return np.zeros(1)
        s = b["spec"]
        z = self._belief(b, np.zeros((1, s["N"])), np.zeros((1, 4, s["M"])), 4)[1]
        return np.concatenate([np.ravel(q.numpy()) for q in (z if isinstance(z, tuple) else (z,))])


class Agent(Programs):
    """The integrated system: learned features with exact belief, executable abstractions that it can add when a world surprises it, and a learned value of experiments."""
    PARTS = ("representation", "library", "habits", "policy")

    def __init__(self, net="E4.basis.s0", library=None, habits=None, policy=None, inventing=True, tries=1500, seed=0):
        self.net, self.habits, self.inventing, self.tries, self.seed = net, habits, inventing, tries, seed
        self.library = library if isinstance(library, Z.Library) else Z.Library.load(pickle.load(open(art(f"S_{library}.pkl"), "rb"))["library"]) if library else Z.Library(Z.BASE)
        self.policy = policy
        self._build()

    def _build(self):
        self.s = H.learner(self.net, self.library, self.habits, seed=0)
        self.chooser = probe.chooser(self.policy or "focus", self.seed)

    def initialize(self, public_spec, persistent_state=None):
        if persistent_state:
            self.library = Z.Library.load(persistent_state["library"])
            self.net, self.habits, self.policy = (persistent_state[k] for k in ("net", "habits", "policy"))
            self._build()
        return self.begin(public_spec)

    def predict_distribution(self, b, y0, U, T):
        return self.s.predict_all(b["b"], y0, U, T)

    def propose_explanation(self, b):
        """One invention from what the present explanation leaves over; it is on trial until another world used it."""
        z, n = I.invent(self.s, b["b"], I.Proposer(True), stable_seed("agent", self.seed, len(b["b"].runs)), self.tries)
        b.setdefault("looked", []).append(n)
        return z

    def expand_representation(self, b, proposal):
        k = self.library.add(proposal["program"], "invented", used=0.0, seen=0.0)
        if k is not None:
            self.library.items[k]["trial"] = True
            self.s.update(b["b"])
        return k

    def validate_abstraction(self, b, k):
        """Does the finished explanation of this world use it?"""
        i = self.library.items[k]["id"]
        return any(i in s for s in self.s.used(b["b"]))

    def consolidate(self, b):
        self.library.learn(self.s.used(b["b"]))

    def export_learned_state(self):
        return {"library": self.library.state(), "net": self.net, "habits": self.habits, "policy": self.policy}

    def swap(self, part, other):
        """A copy of this agent with one persistent part of another one."""
        st = self.export_learned_state()
        key = {"representation": "net"}.get(part, part)
        st[key] = other.export_learned_state()[key]
        z = Agent(st["net"], Z.Library.load(st["library"]), st["habits"], st["policy"], self.inventing, self.tries, self.seed)
        return z

    def reset(self, part):
        return self.swap(part, Agent(net=None if part == "representation" else self.net, inventing=self.inventing, tries=self.tries, seed=self.seed))


def live(agent, w, j, runs=8, ks=(1, 2, 3, 4, 6, 8), name="live", policy=True):
    """One world with an agent that chooses its own experiments. The policy sees the closed-form belief of the network; prediction uses programs too."""
    from .lives import score
    r, out, acts = rng("live", name, *w.key), [], []
    m = probe.NetMind(w, j, agent.net, spend=99.0, seed=0)
    s, b, made = m.start(), agent.begin(w.spec()), []
    for k in range(1, runs + 1):
        a = agent.chooser.choose(m, s, r)[0] if policy else L.sample_action(w.spec(), r)
        s0, ob = L.transition(w, s["lab"], a)
        s = m.step(s, a)
        agent.observe(b, ob, a)
        acts.append(a)
        if agent.inventing and k in (4, 8):
            z = agent.propose_explanation(b)
            if z:
                q = agent.expand_representation(b, z)
                made.append({"after": k, "program": I.G.show(z["program"]), "held": round(z["held"], 2), "used": agent.validate_abstraction(b, q) if q is not None else False})
        if k in ks:
            out.append(round(score(j, agent.predict(b, j.y0, j.U, w.T_long)), 4))
    return {"family": w.family, "error": out, "ks": ks, "made": made, "acts": acts}, b
