"""Steady-state throughput of the WS-WM dedicated throughput runs (crucible6.learn.wm.sanity outputs with chunk-end
`process_cpu_s`): updates after the first (compiling) chunk. DEVELOPMENT measurement.

    python scripts/wm_throughput.py /workspace/crucible6-runs/wm/pilots-r1/tp-*
"""
import json
import sys
from pathlib import Path


def steady(run_dir: Path) -> dict:
    curve = json.loads((run_dir / "curve.json").read_text())
    man = json.loads((run_dir / "manifest.json").read_text())
    acct = man["accounting"]
    ends = [r for r in curve if "process_cpu_s" in r]
    a, b = ends[0], ends[-1]                       # end of the first (compiling) chunk, end of the run
    rows = [r for r in curve if a["update"] < r["update"] <= b["update"]]
    per_update = man["budget"]["steps_per_update"]
    real = sum(round(r["valid_frac"] * per_update) for r in rows)
    wall = b["wall_s"] - a["wall_s"]
    cpu = b["process_cpu_s"] - a["process_cpu_s"]
    n_up = man["budget"]["n_updates"]
    imag_per_update = acct["imagined_model_transitions"] / n_up
    out = {"learner": man["learner"], "hp_overrides": man["argv"][man["argv"].index("--hp") + 1:]
           if "--hp" in man["argv"] else [], "affinity": man["hardware"]["affinity"], "updates_measured": len(rows),
           "real_transitions": real, "wall_s": wall, "process_cpu_s": cpu,
           "real_per_s": real / wall, "imagined_per_s": imag_per_update * len(rows) / wall,
           "cpu_s_per_1e5_real": cpu / real * 1e5, "wall_s_per_1e6_real": wall / real * 1e6,
           "cpu_h_per_1e6_real": cpu / real * 1e6 / 3600, "first_chunk_wall_s_incl_compile": a["wall_s"],
           "training_flops_per_real": acct["training_flops"] / max(acct["agent_environment_transitions"], 1),
           "planning_flops_per_real": acct["planning_flops"] / max(acct["agent_environment_transitions"], 1),
           "inference_flops_per_real": acct["inference_flops"] / max(acct["agent_environment_transitions"], 1),
           "param_count": man["param_count"], "peak_rss_bytes": man.get("peak_rss_bytes"),
           "commit": man["commit"], "worktree_dirty": man["worktree_dirty"]}
    return out


if __name__ == "__main__":
    res = {Path(d).name: steady(Path(d)) for d in sys.argv[1:] if (Path(d) / "manifest.json").exists()
           and (Path(d) / "curve.json").exists()}
    print(json.dumps(res, indent=1))
