"""Single-thread throughput of the R8 backbones (train step with SGD momentum at batch 10 / 20, eval forward at 128).

    PYTHONPATH=src taskset -c 100 env OMP_NUM_THREADS=1 python dni/teams/R8/bench_speed.py
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from clr.vision import build  # noqa: E402

torch.set_num_threads(1)
CFGS = {
    "cnn_s_gn(40,80,160)": dict(x_shape=[3, 32, 32], widths=[40, 80, 160], norm="gn"),
    "cnn_s_bn(40,80,160)": dict(x_shape=[3, 32, 32], widths=[40, 80, 160], norm="bn"),
    "cnn_s_none(40,80,160)": dict(x_shape=[3, 32, 32], widths=[40, 80, 160], norm="none"),
    "cnn_xs_gn(16,32,64)": dict(x_shape=[3, 32, 32], widths=[16, 32, 64], norm="gn"),
    "cnn_l_gn(96,192,384)": dict(x_shape=[3, 32, 32], widths=[96, 192, 384], norm="gn"),
    "mlp_s(100,100)": dict(x_shape=[784], arch="mlp", hidden=[100, 100]),
    "mlp_l(1000,1000)": dict(x_shape=[784], arch="mlp", hidden=[1000, 1000]),
}
out = {}
for name, kw in CFGS.items():
    d = int(np.prod(kw["x_shape"]))
    k = 10 if "mlp" in name else 100
    ps = {"in_dim": d, "out_dim": k, "kind": "classification"}
    L = build(ps, "finetune", seed=0, optimizer="sgd", lr=0.01, momentum=0.9, **kw)
    rng = np.random.default_rng(0)
    xs = rng.integers(0, 256, (2000, d)).astype(np.uint8)
    ys = rng.integers(0, k, 2000)
    res = {"params": int(sum(p.numel() for p in L.net.parameters())), "macs": int(L.net.macs())}
    for b in (10, 20):
        n = 400 if "cnn_l" in name else (1500 if "cnn" in name else 20000)
        L.observe(xs[:b], ys[:b])
        t = time.process_time()
        i = 0
        for s in range(0, n, b):
            j = s % 1990
            L.observe(xs[j:j + b], ys[j:j + b])
            i += b
        res[f"train_img_s_b{b}"] = round(i / (time.process_time() - t), 1)
    n = 1000 if "cnn" in name else 20000
    t = time.process_time()
    for s in range(0, n, 128):
        L.predict(xs[s % 1872:s % 1872 + 128])
    res["eval_img_s_b128"] = round(n / (time.process_time() - t), 1)
    out[name] = res
    print(name, json.dumps(res), flush=True)
json.dump(out, open("dni/teams/R8/runs/bench_speed.json", "w"), indent=1)
