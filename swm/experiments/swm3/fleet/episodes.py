"""Training problems of the investigator in bulk: the generator of the reference (episodes.batch, training split only), run in parallel and kept as tensors.
python episodes.py PER_SIZE WORKERS"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

from swm2.investigation import episodes as E
from swm2.investigation.meta import SIZES

OUT = os.path.join(os.environ.get("AGENTRS_POOLS", "/workspace/data/pools"), "investigator")
B, BANK = 512, [None]


def one(a):
    n, i = a
    torch.set_num_threads(1)
    BANK[0] = BANK[0] or E.Bank("train", None)
    e = E.batch(("fleet investigator", n, i), B, n, 64, 0.5, BANK[0], 0)
    return n, i, {k: (e[k].astype(np.float16) if k[0] == "X" else e[k].astype(np.int8)) for k in ("X", "y", "Xq", "yq", "d", "k")}


if __name__ == "__main__":
    per, w, t0 = int(sys.argv[1]) // B, int(sys.argv[2]), time.time()
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context("spawn").Pool(w) as p:
        for n in SIZES:
            got = sorted(p.imap_unordered(one, [(n, i) for i in range(per)], chunksize=4), key=lambda x: x[1])
            torch.save({k: torch.as_tensor(np.concatenate([g[2][k] for g in got])) for k in got[0][2]}, f"{OUT}/train_{n}.pt")
            print(n, per * B, round(time.time() - t0), "s", flush=True)
