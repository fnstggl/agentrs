import json, sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from dni.lab.scorecard import scorecard
from dni.lab.record import record
cols = ["ncm10", "ncm_full", "ridge10", "ridge_full"]
for s in (0, 1):
    o = json.load(open(f"dni/teams/RD/runs/e3_s{s}.json"))
    A = np.array([[r.get(f"wc-white_{c}", r[f"none_{c}"]) for c in cols] for r in o["rows"]])
    card = scorecard(A, [-1] * 4, initial=A[0], heldout=[0, 1, 2, 3], total_params=0, trainable_params_per_update=0,
                     state_bytes=int(8 * ((o["D"] + 1) ** 2 + (o["D"] + 1) * 100)), feature_dim=o["D"])
    card["intelligence"]["heldout_by_row"] = {c: A[:, i].tolist() for i, c in enumerate(cols)}
    card["intelligence"]["gain_r1_to_r8"] = {c: float(A[-1, i] - A[1, i]) for i, c in enumerate(cols)}
    rid = record(team="RD", hypothesis="H-B4(proposed)", name=f"E3 stat-only learned prior (within-class whitening) on frozen random CNN dictionary, seed {s}",
                 config={"script": "dni/teams/RD/run_e3.py", "dictionary": "random Family c=45 pool2 (720-d)", "stream": "split_cifar100(seed,10): 0-7 stats, 8-9 held out",
                         "metric": "(Sigma_w + eps I)^-1/2 from cumulative (S,B,n) only", "eps": 1e-2, "kshot_draws": 20},
                 card=card, decision="discard",
                 reason="prior learned from statistics alone lifts held-out NCM sharply after the first 10 classes but does not keep improving (r1->r8 ~0); ridge few-shot +0.00-0.02; full-data ridge M-invariant as RD-2 predicts: no compounding",
                 split="validation", seeds=[s], cpu_s=o["cpu_s"], artifacts=[f"dni/teams/RD/runs/e3_s{s}.json"],
                 notes="retrieval-free; exact archive-free; dictionary fixed")
    print(rid)
