"""Diagnosis driver: run acceptance H (toy, fake LLMs) with one WM component reverted to the original form.
usage: variant.py {oldweight|oldpred|none} OUT"""
import importlib.util, math, sys
from collections import defaultdict
from pathlib import Path
variant, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, "/home/user/agentrs/swm/src")
import swm2.wm.model as M
from swm2.wm.records import vkey
from swm2.wm.baseline import NEW, HPYBaseline
WM = M.WorldModel

if variant == "oldweight":
    _obs, _amend = WM.observe, WM.amend
    def _kt(self, target, action, value):
        c = self.store.values.get((target, action), {})
        n = sum(c.values()); a = 0.5; k = c.get(vkey(value), 0)
        p = (k + a) / (n + a * (len(c) + 1))
        return math.log(p if k else 0.5 * p)
    def observe(self, tr, prediction=None, propose=True):
        if not hasattr(self, "_oldlp"): self._oldlp = {}
        pre = {k: _kt(self, k, tr.action, v) for k, v in tr.outcome.items() if v is not None}
        i = len(self.store)
        self._oldlp.update({(i, k): v for k, v in pre.items()})
        return _obs(self, tr, prediction, propose)
    def amend(self, tid, fields, prediction=None, propose=True):
        if not hasattr(self, "_oldlp"): self._oldlp = {}
        i = self.store.by_id[tid]; tr = self.store.transitions[i]
        for k, v in fields.items():
            if v is not None and k not in tr.outcome:
                self._oldlp[(i, k)] = _kt(self, k, tr.action, v)
        return _amend(self, tid, fields, prediction, propose)
    def log_weight(self, hid):
        st, h = self.stats[hid], self.hyps[hid]
        if h.action is not None: k = max(2, len(self.store.values.get((h.target, h.action), ())))
        else: k = max([2] + [len(c) for (t, _a), c in self.store.values.items() if t == h.target])
        ml = math.lgamma(st.c + 1) + math.lgamma(st.w + 1) - math.lgamma(st.n + 2) - st.w * math.log(k - 1)
        A, lb, i = st.A, 0.0, 0
        while A:
            if A & 1: lb += getattr(self, "_oldlp", {}).get((i, h.target), 0.0)
            A >>= 1; i += 1
        return ml - lb - self.cfg.lam * h.dl()
    WM.observe, WM.amend, WM.log_weight = observe, amend, log_weight
elif variant == "oldpred":
    # original predictive: KT frequency baseline as the always-awake expert, residual mass spread uniformly
    # over the other known values with a fixed unseen mass; the Bayes-factor weighting stays the new one
    def dist(self, target, action, at=None):
        wm = self._owner
        c = wm.store.values.get((target, action), {})
        if not c:
            return HPYBaseline._orig_dist(self, target, action, at)  # (no data for this action: new fallback)
        n = sum(c.values()); zb = n + 0.5 * (len(c) + 1)
        d = {k: (v + 0.5) / zb for k, v in c.items()}; d[NEW] = 0.5 / zb
        return d
    HPYBaseline._orig_dist = HPYBaseline.dist
    _init = WM.__init__
    def __init__(self, *a, **kw):
        _init(self, *a, **kw); self.baseline._owner = self
    def _spread(self, dist, bdist, k, mass, st):
        if mass <= 0: return
        others = [o for o in bdist if o not in (k, NEW)]
        dist[NEW] += mass * (0.02 if others else 1.0)
        for o in others: dist[o] += mass * 0.98 / len(others)
    HPYBaseline.dist, WM.__init__, WM._spread = dist, __init__, _spread
    _load = WM.load.__func__
    def load(cls, *a, **kw):
        wm = _load(cls, *a, **kw); wm.baseline._owner = wm; return wm
    WM.load = classmethod(load)
spec = importlib.util.spec_from_file_location("acc", "/home/user/agentrs/swm/experiments/p2/acceptance.py")
acc = importlib.util.module_from_spec(spec); sys.modules["acc"] = acc; spec.loader.exec_module(acc)
sys.exit(acc.main(["H", "--env", "toy", "--llm", "fake", "--out", out]))
