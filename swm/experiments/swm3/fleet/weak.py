"""A deliberately weak first editor, for the positive control of the recursion experiment (development only, bank_trial): untrained, and what it writes at first is AdamW with another
step size than START. Only its output bias differs from an ordinary untrained editor, so runner, arms and lessons stay the same. With room to improve, does an evolved editor
get ahead of its frozen ancestor, and of an editor practised by a good fixed rule?     python weak.py NAME STEP_SIZE FIRST_SEED"""
import sys

import torch

from prepare import ALONG, GUARD, START, FEW, editor
from swm2.fleet import records as RD
from swm2.investigation import rule as R

name, lr, first = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
c, seeds = editor(), list(range(first, first + 16))
th = c.fresh(*[("prepare", s) for s in seeds])
c.layout.split(th)[-1].add_((R.inverse(lr=lr, wd=1e-4) - R.inverse(lr=START, wd=1e-4)).to(th))    # a view: the bias of the output
f = torch.randn(16, 6, c.nf, device=th.device) * 0.1
z = c.bind(th)(f)[0].mean((0, 1)).cpu()
assert torch.allclose(z, R.inverse(lr=lr, wd=1e-4).to(z), atol=1e-4), (z, R.inverse(lr=lr, wd=1e-4))
RD.keep(f"prepare_{name}", {"a": 0, "P": th.cpu(), "mean": th.cpu()})
RD.save(f"prepare_{name}", {"rows": [[lr, s] for s in seeds], "shift": first, "planned": 0, "family": "wide", "width": 48, "start": lr, "along": ALONG, "end": 0.0, "untrained": 0.5, "curved": 0.0, "write": False, "each": 1, "length": 16,
                            "early": True, "guard": GUARD, "recipient_B": FEW, "target_steps": 0, "total_updates": 0, "note": "weak on purpose, never practised"})
print("weak editors", th.shape, "write", z.numpy().round(3).tolist())
