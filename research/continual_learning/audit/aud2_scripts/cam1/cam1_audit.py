import json, time
from agentrs.cam.audit import audit
from agentrs.cam.contract import RewardContract, RewardSpec
for mode, lam, shaping in (("legacy", 0.0, 0.5), ("legacy_failcost", 0.0, 0.5), ("contract", 0.5, 0.0), ("contract", 0.5, 0.5)):
    t = time.time()
    r = audit(RewardContract(RewardSpec(mode=mode, shaping=shaping)), n=40, lam=lam)
    print(f"== mode={mode} lam={lam} shaping={shaping} passed={r['passed']} ({time.time()-t:.0f}s)")
    for fam, v in r["families"].items():
        print("  ", fam, {k: (round(p["J"], 4), round(p["success"], 2), round(p["violation"], 2)) for k, p in v["policies"].items()})
    for x in r["violations"]:
        print("   VIOLATION:", x)
