"""REHAB-VERIFY: aggregate the independent fresh-process B5 checks (out/indep_b5/*.json) -> out/indep_b5_summary.json"""
import glob, json, sys
import numpy as np
from scipy import stats


def ci(x):
    a = np.asarray(x, float)
    h = stats.t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return {"n": len(a), "mean": float(a.mean()), "lo": float(a.mean() - h), "hi": float(a.mean() + h), "values": a.tolist()}


rows = [(f.split('/')[-1], json.load(open(f))) for f in sorted(glob.glob('out/indep_b5/*.json'))]
out = {"per_cell": {n: {"byte_equal": all(r['byte_equal_to_process1'].values()), "params": r['n_params_written'],
                        "buffers": r['n_buffers_written'], "kl_init": r['kl_initial_parameters'],
                        "kl_restored": r['kl_restored'], "ulp_detected_without_sidecar": bool(r['ulp_detected_without_sidecar'])}
                    for n, r in rows}}
for sel in ('builder', 'fresh', ''):
    rs = [r for n, r in rows if n.startswith(sel)]
    out[sel or 'pooled'] = {"gain_over_initial": ci([r['kl_gain_over_initial'] for r in rs]),
                            "loss_world_head_reverted": ci([r['kl_loss_world_head_reverted'] for r in rs]),
                            "loss_experiential_reverted": ci([r['kl_experiential_reverted'] - r['kl_restored'] for r in rs])}
json.dump(out, open('out/indep_b5_summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, json.dumps(v)[:600])
