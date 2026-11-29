"""EU section 8: held-out AUCs of the consequence head (arm ro_kd_lin) with the content-match temperature fixed at 1
(epochs by p(ok) NLL: the earlier recipe; or by p(ok) + p(new) NLL: the control) and fitted on the inner validation
split (grid), per backbone; mean over seeds, chosen temperatures, paired bootstrap grid - control.

usage: eu_simtemp_report.py DIR  (reads rotate_live_{qwen,orn}.json, st_ctrl_*.json, st_grid_*.json)"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def rows(p, arm="ro_kd_lin"):
    return [r for r in json.load(open(p)) if r["arm"] == arm] if os.path.exists(p) else []


def main():
    d = sys.argv[1]
    out = {}
    print("| backbone | held out | p(ok): fixed 1 (old) / ctrl / fitted | refusal | novelty | temps chosen |")
    print("|---|---|---|---|---|---|")
    for bb in ("qwen", "orn"):
        sets = {"old": rows(os.path.join(d, f"rotate_live_{bb}.json")), "ctrl": rows(os.path.join(d, f"st_ctrl_{bb}.json")),
                "grid": rows(os.path.join(d, f"st_grid_{bb}.json"))}
        for T in sorted({r["test"] for r in sets["old"]}):
            cell = {}
            for k, rs in sets.items():
                rr = [r for r in rs if r["test"] == T]
                cell[k] = {m: (sum(r[m] for r in rr) / len(rr) if rr else None)
                           for m in ("ok_auc:model", "refused_auc:model", "new_auc:model")}
                if k == "grid":
                    cell["temps"] = [r.get("sim_temp") for r in rr]
            out[f"{bb}|{T}"] = cell

            def f(m):
                return " / ".join("-" if cell[k][m] is None else f"{cell[k][m]:.3f}" for k in ("old", "ctrl", "grid"))
            print(f"| {bb} | {T} | {f('ok_auc:model')} | {f('refused_auc:model')} | {f('new_auc:model')} | "
                  f"{cell.get('temps')} |")
    json.dump(out, open(os.path.join(d, "simtemp_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
