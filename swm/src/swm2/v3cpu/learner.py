"""The sequential learner over relations (relations.py) behind the four calls of ``v3/fork.py``. All state is in the bytes: rows, coordinates, form and memory of every hypothesis, beliefs, remaining budget.

``update`` with ``allow_structure``: every hypothesis revises which inputs matter, at what scale and in which combination. Without it the forms stay as they are after eight rows; the new rows enter the exact solve
and the beliefs. That is the arm "fixed form, refitted with all rows".

``cut`` removes one part of the process, for attribution: "beliefs" (no reweighing), "swap" (each hypothesis is revised by the failures of the next one), "pool" (all by the mean failure), "flip" (failures with the wrong
sign), "forget" (memory reset before every update), "silent" (derivatives set to zero, the summaries of the failures still arrive). These cuts act from the first row on.

``late`` acts on the messages after row 8 only, on a state whose bytes are those of the intact learner (R000034/F80): ("own" | "donor" | "swap" | "none", tape of another problem or None). A message is everything the
revision learns about its failures: derivatives and summaries. ``lock`` keeps the beliefs of row 8, so that a difference can only come from the revision of the forms."""
import numpy as np
import torch

from ..investigation import episodes as E
from . import coords as CO
from . import state as ST
from . import writer as W
from .relations import FORM

CUTS = (None, "beliefs", "swap", "pool", "flip", "forget", "silent")
DEALS = {"swap": lambda g: tuple(torch.roll(t, 1, 1) for t in g), "pool": lambda g: tuple(t.mean(1, keepdim=True).expand_as(t) for t in g), "flip": lambda g: tuple(-t for t in g),
         "silent": lambda g: tuple(torch.zeros_like(t) for t in g)}


class Sequential:
    def __init__(self, model, k, d, work, op="relate", cut=None, budget=10 ** 7, coords="frozen", late=None, tape=None, lock=False):
        assert cut in CUTS and late in (None, "own", "donor", "swap", "none")
        self.late, self.tape, self.lock, self.heard, self.at = late, tape, lock, [], 0
        self.m, self.k, self.d, self.work, self.op, self.cut, self.budget, self.coords = model, int(k), int(d), work, op, cut, int(budget), coords

    def _pack(self, s):
        return ST.pack({k: (v.detach().numpy() if torch.is_tensor(v) else v) for k, v in s.items()})

    def _open(self, b):
        s = ST.unpack(b)
        return s, {q: torch.as_tensor(s[q]) for q in FORM + ("h", "logw")}

    def _see(self, s, X):
        return torch.as_tensor(CO.apply(X, s["mu"], s["sd"], E.D, np.inf if self.coords == "given" else CO.CLIP))[None]

    def _rows(self, s):
        return self.m.rows(self._see(s, s["raw"]), torch.as_tensor(s["y"])[None], torch.tensor([self.k]))

    def _mail(self, g, fail):
        own = (g, fail)
        i, self.at = self.at, self.at + 1
        if self.late == "donor":
            g, fail = self.tape[i]
        elif self.late == "swap":
            g, fail = tuple(torch.roll(t, 1, 1) for t in g), None if fail is None else torch.roll(fail, 1, 1)
        elif self.late == "none":
            g, fail = tuple(torch.zeros_like(t) for t in g), None if fail is None else torch.zeros_like(fail)
        self.heard.append((own, (g, fail)))
        return g, fail

    def _revise(self, f, R, rounds, late=False):
        for t in range(rounds):
            f = self.m.revise(f, R, False, DEALS.get(self.cut), t, self._mail if late and self.late else None)
        return {q: v.detach() for q, v in f.items()}

    def start(self, xy, seed, fit=None, rounds=None):
        """``fit``: coordinates of the first so many rows (default all given ones); ``rounds`` of revision (default as trained)"""
        X, y = W.Writer._rows(xy)
        mu, sd = CO.given(self.d) if self.coords == "given" else CO.fit(X[:fit])
        s = dict(mu=mu, sd=sd, raw=X, y=y, rng=np.array([seed, 0], np.int64), changes=np.int64(0))
        cost = self.work.of(self.op, len(y), rounds or self.m.first)
        with torch.no_grad():
            f = self._revise(self.m.start(1), self._rows(s), rounds or self.m.first)
        s["left"] = np.int64(self.budget - cost)
        return self._pack(s | {q: v.contiguous() for q, v in f.items()}), cost

    def predict(self, b, xs):
        s, f = self._open(b)
        with torch.no_grad():
            lp = self.m.forecast(f, self._rows(s), self._see(s, np.stack([np.asarray(x, float) for x in xs])))[0].double().numpy()
        return ST.pack({"lp": lp[:, :, :self.k], "logw": s["logw"][0].astype(float)}), self.work.of(self.op + " ahead", len(s["y"]))

    def update(self, b, forecast, xy, allow_structure):
        s, f = self._open(b)
        X, y = W.Writer._rows(xy)
        n0 = len(s["y"])
        s["raw"], s["y"] = np.concatenate([s["raw"], X]), np.concatenate([s["y"], y])
        new, cost = W.Writer._first(s["raw"], s["y"], n0), 1
        if self.cut != "beliefs" and not self.lock:
            own = np.take_along_axis(ST.unpack(forecast)["lp"], y[None, :, None], 2)[..., 0]
            f["logw"] = torch.log_softmax(f["logw"] + self.m.tau.detach().exp() * torch.as_tensor((own * new[n0:]).sum(1), dtype=torch.float32), 1)
        s["raw"], s["y"] = s["raw"][new], s["y"][new]                                        # a repeated row is not a second observation
        if self.cut == "forget":
            f["h"] = self.m.start(1)["h"].detach()
        if allow_structure:
            with torch.no_grad():
                f = self._revise(f, self._rows(s), self.m.again, late=True)
            s["changes"] = s["changes"] + 1
            cost += self.work.of(self.op, len(s["y"]), self.m.again)
        s["left"] = np.int64(s["left"] - cost)
        s["rng"][1] += 1
        return self._pack(s | {q: v.contiguous() for q, v in f.items()}), cost

    def compute(self, b, rounds):
        """Further rounds of revision without a new row"""
        s, f = self._open(b)
        with torch.no_grad():
            f = self._revise(f, self._rows(s), rounds)
        cost = self.work.of(self.op, len(s["y"]), rounds)
        s["left"] = np.int64(s["left"] - cost)
        return self._pack(s | {q: v.contiguous() for q, v in f.items()}), cost
