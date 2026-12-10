"""Quick in-process learning-rate probe on dev seeds (no evaluator; validation split only). Calibration aid.

    PYTHONPATH=src taskset -c 100 env OMP_NUM_THREADS=1 python dni/teams/R8/probe_lr.py E-B13 small replay 0.03 [k=v ...]
Prints per-task accuracy just after learning (acquisition) and the final row, mean final accuracy, wall time.
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from clr.bench import make  # noqa: E402
from clr.vision import build  # noqa: E402

torch.set_num_threads(1)
fam, preset, key, lr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
extra = {}
for a in sys.argv[5:]:
    k, v = a.split("=", 1)
    extra[k] = json.loads(v)
from clr.bench import FAMILIES  # noqa: E402
cfg = dict(FAMILIES[fam].PRESETS[preset])
cfg.update(extra.pop("config", {}))
ep = make(fam, cfg, 0)
if fam == "E-B14":
    base = dict(x_shape=[784], arch="mlp", hidden=[100, 100], optimizer="sgd", momentum=0.9)
else:
    base = dict(x_shape=[3, 32, 32], widths=[40, 80, 160], optimizer="sgd", momentum=0.9)
base.update(extra)
ps = {"in_dim": ep.in_dim, "out_dim": ep.out_dim, "kind": ep.kind}
L = build(ps, key, seed=0, lr=lr, **base)
bounds = list(ep.boundaries) + [len(ep.train_events)]
caps = ep.capabilities
t0 = time.time()
acq, s = [], 0
for k, b in enumerate(bounds):
    for e in ep.train_events[s:b]:
        L.observe(e["x"], e["y"])
    L.end_task()
    s = b
    x, y = caps[k].splits["sealed"]
    acq.append(float((L.predict(x).argmax(1) == y).mean()))
fin = [float((L.predict(c.splits["sealed"][0]).argmax(1) == c.splits["sealed"][1]).mean()) for c in caps]
print(json.dumps({"fam": fam, "preset": preset, "key": key, "lr": lr, "extra": extra,
                  "acq": [round(a, 3) for a in acq], "final": [round(a, 3) for a in fin],
                  "final_mean": round(float(np.mean(fin)), 4), "acq_mean": round(float(np.mean(acq)), 4),
                  "wall_s": round(time.time() - t0, 1)}), flush=True)
