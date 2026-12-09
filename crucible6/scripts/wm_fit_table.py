"""Table of the WS-WM offline world-model fits (scripts/wm_diagnose.py fit) and checkpoint evaluations (wm):
held-out one-step prediction against persistence; reward at events. DEVELOPMENT diagnostics."""
import json
import sys
from pathlib import Path


def row(name, m):
    v = m["vec_per_dim"]
    r = m["reward"]
    return {"name": name, "grid_model": m["grid"]["model_mse"], "grid_persist": m["grid"]["persistence_mse"],
            "grid_changed_model": m["grid"]["changed_model_mse"], "grid_changed_persist":
            m["grid"]["changed_persistence_mse"], "vec_model": m["vec"]["model_mse"],
            "vec_persist": m["vec"]["persistence_mse"], "energy_model": v["energy"]["model_mse"],
            "energy_persist": v["energy"]["persistence_mse"], "carry_total_model": v["carry_total"]["model_mse"],
            "carry_total_persist": v["carry_total"]["persistence_mse"], "denergy_model": v["denergy"]["model_mse"],
            "denergy_persist": v["denergy"]["persistence_mse"], "rew_pred_pos": r["mean_pred_nonzero_pos"],
            "rew_true_pos": r["mean_true_nonzero_pos"], "rew_pred_neg": r["mean_pred_nonzero_neg"],
            "rew_true_neg": r["mean_true_nonzero_neg"], "rew_corr_events": r["corr_nonzero"],
            "rew_mse_events": r["mse_nonzero"], "rew_mse_events_zero": r["zero_predictor_mse_nonzero"],
            "done_recall": m["continuation"]["recall_done"]}


def main(d):
    out = []
    for f in sorted(Path(d).glob("fit_*.json")):
        out.append(row(f.stem[4:], json.loads(f.read_text())["heldout"]))
    for f in sorted(Path(d).glob("wm_heldout_*.json")):
        out.append(row("ckpt:" + f.stem[11:], json.loads(f.read_text())))
    keys = list(out[0])
    print(" | ".join(keys))
    for r in out:
        print(" | ".join(r["name"] if k == "name" else ("-" if r[k] is None else f"{r[k]:.4g}") for k in keys))


if __name__ == "__main__":
    main(sys.argv[1])
