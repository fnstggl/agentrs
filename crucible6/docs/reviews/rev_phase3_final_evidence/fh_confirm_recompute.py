"""WS-REV2 (REV_PHASE3_FINAL): recompute STAT_PHASE3_R5 section 9.3's FH-structure confirmation figures from the
committed evidence (records_fh.npz): per type, 1,000 families x 5 evaluations (checkpoints 0-3 = the 4 claims sharing
worlds and controls; 4 = the fresh confirmation draw); verdict code 2 = VERIFIED.

usage: python fh_confirm_recompute.py <evidence dir>"""
import sys
from pathlib import Path

import numpy as np

z = np.load(Path(sys.argv[1]) / "records_fh.npz")
T = ("intake", "thermal", "ignition", "mixing", "catalysis")
base = np.zeros(1000, bool)
conf = np.zeros(1000, bool)
for t in T:
    bl = sorted({k.split("|")[0] for k in z.files if k.startswith(t + "/")})
    c = np.concatenate([z[b + "|checkpoint"] for b in bl])
    v = np.concatenate([z[b + "|verdict"] for b in bl])
    f = np.concatenate([z[b + "|family"] for b in bl])
    ver = np.zeros((1000, 5), bool)
    ver[f, c] = v == 2
    first = ver[:, :4].any(1)
    cf = first & ver[:, 4]
    base |= first
    conf |= cf
    print(f"{t:10s} per-claim mean {100 * ver[:, :4].mean():.2f}%  first VERIFIED {100 * first.mean():.1f}%  "
          f"confirmed {int(cf.sum())}")
k = int(conf.sum())
print(f"base per arm {100 * base.mean():.1f}%; confirmed per arm {k}/1000 = {100 * k / 1000:.2f}%; "
      f"6-arm independence {100 * (1 - (1 - k / 1000) ** 6):.2f}%")
