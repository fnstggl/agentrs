import json, sys, os, hashlib
root = sys.argv[1]; out = sys.argv[2]
sys.path.insert(0, os.path.join(root, "cam_live", "src"))
from cam_live.config import CamLiveConfig, load_config_dict
res = {}
for f in sys.argv[3:]:
    p = os.path.join(root, "cam_live", "configs", f)
    if not os.path.exists(p):
        continue
    d = load_config_dict(p)
    full = CamLiveConfig.load(p).to_dict()
    res[f] = {"dict": d, "full": json.loads(json.dumps(full, default=list)),
              "sha_dict": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(),
              "sha_full": hashlib.sha256(json.dumps(full, sort_keys=True, default=list).encode()).hexdigest()}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
for k, v in res.items():
    print(k, v["sha_dict"][:16], v["sha_full"][:16])
