import os, sys, time
sys.path.insert(0, "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD")
import numpy as np, torch
from rdlib import Family, feats
torch.set_num_threads(1)
X = np.random.default_rng(0).integers(0, 255, (2000, 3072), dtype=np.uint8)
torch.manual_seed(0)
for c in (45, 16):
    net = Family(c, 2)
    t = time.process_time(); feats(lambda x: net(x)[0], X); print(c, "2000 imgs cpu s", time.process_time() - t, flush=True)
