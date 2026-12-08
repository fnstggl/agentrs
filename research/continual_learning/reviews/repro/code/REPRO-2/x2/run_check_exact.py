"""REPRO-2 wrapper: run the builder's X2 check_exact.main(seed) unchanged, but write the result into the REPRO-2 dir."""
import json, os, sys
sys.path.insert(0, "/workspace/agentrs-wt-clr/research/continual_learning/proposals/X2/proto")
import torch
torch.set_num_threads(1)
import check_exact
seeds = [int(s) for s in sys.argv[1].split(",")]
res = [check_exact.main(s) for s in seeds]
out = sys.argv[2]
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
os.replace(out + ".tmp", out)
