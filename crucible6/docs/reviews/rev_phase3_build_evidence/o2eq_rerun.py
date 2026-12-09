"""WS-REV: re-run a subset of WS-P3B's O2 bit-equivalence evidence with its own script (imported, unchanged), plus one
new configuration (CAM-baseline 6.0 at 1e5 on A2-ignition, 4 worlds: an object-path type the evidence lacks)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])                  # .../experiments/discovery/phase3
import o2_equivalence as OE
OE.CONFIGS["rev-cam60-1e5-ignition-w4"] = ("cam", "cam60", 100_000, (0, 1), "ignition", 4, True)
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for name in sys.argv[3].split(","):
    t0 = time.time()
    r = OE.run_config(name, out)
    print(json.dumps({"config": name, "bit_equivalent": r["bit_equivalent"], "result_identical": r["result_identical"],
                      "episodes": r["episodes"]["episodes"], "mismatches": r["episodes"]["n_mismatches"],
                      "verdict": r["in_process"]["verdict"], "checks": r["checks"],
                      "landlock_abi": r["o2"]["transport"]["landlock_abi"], "wall_s": round(time.time() - t0)}), flush=True)
