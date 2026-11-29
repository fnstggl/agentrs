import sys, json, time
sys.path.insert(0, "cam_live/src")
import torch; torch.set_num_threads(4)
from cam_live.reward import diagnose as d
t=time.time(); r = d.meta_gradient_check(); print(time.time()-t)
print(json.dumps({K: {k: v for k, v in x.items() if k != "grad_norm_per_tensor"} for K, x in r["K"].items()}, indent=1)); print({k: v for k, v in r.items() if k != "K"})
print(r["K"]["2"]["grad_norm_per_tensor"])
t=time.time(); print(json.dumps(d.psi_isolation_check(), indent=1), time.time()-t)
t=time.time(); print(json.dumps(d.integrity_check(), indent=1), time.time()-t)
