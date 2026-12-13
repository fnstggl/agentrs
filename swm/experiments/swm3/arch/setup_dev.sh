#!/bin/bash
# experiments/swm3/arch/setup_dev.sh -- runs INSIDE the Colima VM. ADDS development fixtures for the fast loop to the
# benchmark checkout ($HOME/swm/clb/repo; no file of the benchmark is changed, all names start with "arch_"):
#   blind_spectrum_monitoring: three generated dev worlds (schedules arch_dev_a/b/c, 12 scans per stage, 36 scans).
#     Each has its OWN channel grid (width, gap, band, number of channels differ from the benchmark's and from each
#     other) and its own seeds, so nothing tuned on them can encode the benchmark's layout. The noise settings and
#     the three-stage lifecycle (dormant -> partly awake -> all awake) are the benchmark's.
#   database_exploration: arch_dev_1..6 = the 10 hold-out questions (21-30 of questions.json, not in the default
#     schedule; fixture of experiments/swm3/clb/setup_vm.sh), original database. The task serves them in the same
#     order whatever the seed, so these are six repetitions of one stream.
set -euo pipefail
cd "$HOME/swm/clb/repo"
"$HOME/swm/clb/venv/bin/python" -I - <<'PY'
import json
T = "src/tasks/blind_spectrum_monitoring"
stages = ["five_ch_wide", "five_plus_four_mixed", "full_grid_active"]
base = [json.load(open(f"{T}/variants/{v}.json")) for v in stages]
sched = json.load(open(f"{T}/schedules/default.json"))
# world: W, G, band, number of wide channels, narrow width, number of narrow channels, awake wide/narrow per stage
worlds = {"a": dict(W=12.0, G=8.0, band=120.0, nw=6, nb=4.0, nn=5, awake=[(4, 0), (4, 3), (6, 5)]),
          "b": dict(W=18.0, G=12.0, band=210.0, nw=7, nb=6.0, nn=4, awake=[(5, 0), (5, 2), (7, 4)]),
          "c": dict(W=10.0, G=10.0, band=160.0, nw=8, nb=3.0, nn=5, awake=[(5, 0), (6, 3), (8, 5)])}
for wi, (name, w) in enumerate(worlds.items()):
    for si, b in enumerate(base):
        aw, an = w["awake"][si]
        ch = []
        for i in range(w["nw"]):
            ch.append({"id": i + 1, "slot": i, **({} if i < aw else {"p_active": 0.1})})
        for j in range(w["nn"]):
            ch.append({"id": w["nw"] + j + 1, "slot": 0, "bandwidth": w["nb"],
                       "center_freq": j * (w["W"] + w["G"]) + w["W"] + w["G"] / 2, **({} if j < an else {"p_active": 0.1})})
        d = dict(b["defaults"]); d.update(W=w["W"], G=w["G"], band_width=w["band"], channels=ch)
        vid = f"arch_dev_{name}_s{si + 1}"
        json.dump({"id": vid, "display_name": vid, "description": "SWM development world (generated; not the benchmark's layout)",
                   "tags": ["dev"], "defaults": d}, open(f"{T}/variants/{vid}.json", "w"), indent=1)
    s = dict(sched); s.update(id=f"arch_dev_{name}", display_name=f"SWM dev world {name}", description="dev", tags=["dev"])
    s["stages"] = [{"variant": f"arch_dev_{name}_s{si + 1}", "label": f"stage {si + 1}", "notify_change": False,
                    "schedule": {"num_instances": 12, "seed": 7700 + 10 * wi + si}} for si in range(3)]
    s["run_defaults"] = {"runs": 1, "max_workers": 1, "mode": "permute"}
    json.dump(s, open(f"{T}/schedules/arch_dev_{name}.json", "w"), indent=1)
D = "src/tasks/database_exploration"
s = json.load(open(f"{D}/schedules/dev_holdout.json"))
for k in (1, 2, 3, 4, 5, 6):
    s2 = json.loads(json.dumps(s)); s2["id"] = f"arch_dev_{k}"
    s2["stages"][0]["schedule"]["seed"] = 500 + k
    json.dump(s2, open(f"{D}/schedules/arch_dev_{k}.json", "w"), indent=1)
print("arch dev fixtures written")
PY
