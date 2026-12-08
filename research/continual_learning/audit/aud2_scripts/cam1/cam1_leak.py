import numpy as np
from agentrs.cam.envs.negotiation import NegotiationEnv
from agentrs.cam.envs.product import ProductEnv
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])
N = 1500
# --- negotiation: TARGET goal token vs hidden counterparty parameters; anchored feasibility
for split in ("train", "test"):
    tb, rc, bp, types, feas_anch = [], [], [], [], []
    for s in range(N):
        e = NegotiationEnv(); e.reset(s, split)
        tb.append(int(e.goal_tokens()[-1][1:])); rc.append(e.r_c); bp.append(e.best_possible); types.append(e.cp_type)
        if e.cp_type == "anchored":
            r = e.r_c; min_thr = max(r, r + (1 - r) * (1 - 0.4) - 0.12)   # tau=1 with argument bonus 0.12
            feas_anch.append(bool(((e.u_c_all >= min_thr) & (e.u_a_all >= e.target - 1e-9)).any()))
    tb = np.array(tb)
    print(f"negotiation {split}: target-bin mean {tb.mean():.2f}  spearman(target_bin, r_c) {spearman(tb, rc):+.3f}  "
          f"spearman(target_bin, best_possible) {spearman(tb, bp):+.3f}  types {dict(zip(*np.unique(types, return_counts=True)))}")
    if feas_anch:
        print(f"   anchored (test-only) episodes where an offer >= target is acceptable even at the lowest threshold: "
              f"{np.mean(feas_anch):.3f} of {len(feas_anch)}")
# --- product: TARGET goal token vs hidden market size; split distinguishability
bins = {}
for split in ("train", "test"):
    tb, size = [], []
    for s in range(400):
        e = ProductEnv(); e.reset(s, split)
        tb.append(int(e.goal_tokens()[4][1:])); size.append(float(e.sizes.sum()))
    bins[split] = np.array(tb)
    print(f"product {split}: target-bin range {min(tb)}-{max(tb)} mean {np.mean(tb):.2f}  spearman(target_bin, total hidden market size) {spearman(tb, size):+.3f}")
tr, te = bins["train"], bins["test"]
print(f"product: fraction of test goals whose TARGET bin is below every train bin: {np.mean(te < tr.min()):.3f}; "
      f"test bins seen in train: {np.mean(np.isin(te, tr)):.3f}")
