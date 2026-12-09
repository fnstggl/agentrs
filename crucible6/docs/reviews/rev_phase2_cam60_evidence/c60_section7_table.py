"""WS-REV3: check PHASE2_PILOT.md section 7's upper-bound table (added by the review fixes) against summary.json.
Usage: python -I c60_section7_table.py <docs/PHASE2_PILOT.md> <results/summary.json>"""
import json, re, sys
doc = open(sys.argv[1]).read().split("## 7. Does the discovery engine")[1].split("## 8.")[0]
S = json.load(open(sys.argv[2]))
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
ARMS = {"frozen @1e6": "frozen@1000000", "ppo @1e6": "ppo@1000000", "ppo @1e7": "ppo@10000000",
        "cam (adapter 5.0) @1e6": "cam@1000000", "wm_dreamer_frozen @1e6": "wm_dreamer_frozen@1000000",
        "wm_dreamer @1e6": "wm_dreamer@1000000", "ppo_icm @1e6": "ppo_icm@1000000",
        "cam60 (adapter 6.0) @1e6": "cam60@1000000"}
num = r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]"
bad, n = 0, 0
for label, key in ARMS.items():
    line = next(l for l in doc.splitlines() if l.startswith(f"| {label} |"))
    cells = re.findall(num, line)
    assert len(cells) == 5, (label, line)
    ubs = []
    for mt, (d, lo, hi) in zip(TYPES, cells):
        vr = S["comparisons_headline"][key]["heldout"][f"caused/{mt}"]["vs_random"]
        want = (vr["delta"], vr["ci95"][0], vr["ci95"][1])
        ok = all(abs(float(a) - b) <= 0.0005 + 1e-12 for a, b in zip((d, lo, hi), want))
        n += 1
        bad += not ok
        ubs.append(vr["ci95"][1])
        if not ok:
            print("MISMATCH", label, mt, (d, lo, hi), [round(x, 4) for x in want])
    stated = float(line.rstrip(" |").split("|")[-1].strip().split()[0])
    print(f"{label:26s} max upper bound: stated {stated:.3f}, summary {max(ubs):.4f}")
print(f"{n} cells checked against summary.json comparisons_headline (tolerance: 3-decimal rounding): {bad} mismatches")
