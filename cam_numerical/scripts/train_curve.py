"""Training-world learning curve from an AMAGO run's replay buffer (the trajectories its own policy collected, with
exploration): per block of saved lifetimes (in file-time order), the share of objective attempts achieved and the
mean reward per attempt. Attempts are recovered from the ``aux`` observation (decision index 0 marks an attempt
start); an attempt is achieved when its rewards sum to 1.

usage: python train_curve.py RUN_DIR [block]
"""
import glob
import os
import sys

import numpy as np

run = sys.argv[1]
block = int(sys.argv[2]) if len(sys.argv) > 2 else 200
files = sorted(glob.glob(os.path.join(run, "buffer/*/buffer/*/*.npz")), key=os.path.getmtime)
rows = []
for f in files:
    d = np.load(f)
    rew = d["rews"].reshape(-1)               # rews[t]: reward of the action taken at observation t
    aux = d["_OBS_KEY_aux"].reshape(-1, 3)[: len(rew)]   # observations have one more row (the final one)
    starts = np.where(aux[:, 2] > 0.5)[0]     # decisions taken at the first observation of an attempt
    bounds = list(starts) + [len(rew)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = rew[a:b].sum()
        rows.append((r >= 0.999, r))
print(f"{run}: {len(files)} lifetimes, {len(rows)} attempts")
for i in range(0, len(rows), block * 1):
    blk = rows[i:i + block]
    if len(blk) < block // 2:
        break
    print(f"  attempts {i:6d}-{i + len(blk):6d}: achieved {np.mean([x[0] for x in blk]):.3f}  reward {np.mean([x[1] for x in blk]):.3f}")
