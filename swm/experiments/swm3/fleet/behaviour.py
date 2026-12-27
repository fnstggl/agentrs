"""What trained researchers write. For every number of the rule: its course over a training, how much of its variation belongs to the problem at hand (and not to researcher,
time, horizon and depth, which a schedule could know), and which observation it follows. python behaviour.py FAMILY TAG [STEP_SIZE]"""
import json
import sys

import numpy as np
import torch

from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R

FEAT = ("time", "horizon", "is weight", "depth", "size", "probe", "loss change", "loss since start", "momentum/noise", "gradient size", "weight size", "agreement")

if __name__ == "__main__":
    fam, tag, lr = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2
    d, j, P = RD.load(f"learn_{fam}_{tag}"), json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json")), PO.Pool("near")
    i = [k for k, r in enumerate(j["rows"]) if abs(r[1] - lr) < 1e-9][:16]
    c, th, out = F.Controller(j["width"], write=j.get("write", 12) > 12), d["P"][i].cuda(), {}
    for T in (32, 64):
        F.FAMILY["one"] = dict(F.FAMILY[fam], layers=(2,), T=(T,))
        seen, z = [], []

        def spy(f):
            seen.append(f.mean(1).cpu())
            return f
        with torch.no_grad():
            t = F.Targets(P, [("behaviour",)] * len(i), ("behaviour", T), 128, "one", 0.25)
            o, rec = F.research(c.bind(th), t, 0, False, record=True, seen=spy)
        z = torch.stack(rec["rules"], 1).cpu().reshape(len(i), 128, -1, rec["rules"][0].shape[-1])[..., :R.D].numpy()
        x = torch.stack(seen, 1).reshape(len(i), 128, -1, seen[0].shape[-1]).numpy()
        own = z - z.mean(1, keepdims=True)                                                   # what differs between problems for one researcher at one time
        base = z - z.mean((0, 1, 2), keepdims=True)
        print(f"T {T}: loss {o.mean():.4f}; kept state chosen: {np.bincount(rec['chosen'].cpu().numpy(), minlength=len(rec['kept'])).tolist()}")
        for k, n in enumerate(R.NAMES):
            v = float((own[..., k] ** 2).mean() / max((base[..., k] ** 2).mean(), 1e-12))
            cor = []
            for q in range(6, x.shape[-1]):
                a, b = (x[:, :, 1:, q] - x[:, :, 1:, q].mean(1, keepdims=True)).ravel(), own[:, :, 1:, k].ravel()
                cor.append((abs(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0, np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else 0, q))
            s = max(cor)
            print(f"  {n:9s} course {np.round(z[..., k].mean((0, 1)), 2).tolist()}  spread between problems {own[..., k].std():.3f}, share of all variation {v:.2f}, follows {FEAT[s[2]] if s[2] < len(FEAT) else 'kept loss ' + str(s[2])} ({s[1]:+.2f})", flush=True)
            out[f"{T} {n}"] = dict(course=np.round(z[..., k].mean((0, 1)), 3).tolist(), between=float(own[..., k].std()), share=v, follows=[int(s[2]), float(s[1])])
    RD.save(f"behaviour_{fam}_{tag}", out)
