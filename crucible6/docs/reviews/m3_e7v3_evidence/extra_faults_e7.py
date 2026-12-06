"""Reviewer's extra fault injections for E7/v3 checkers that C7 does not exercise: the observation-placement check of
C1(iii) (e7oracle.check_message_obs on env.observe v3) and C9's compare_observations (ref vs jaxb). Replays recorded
units from a raw run on the reference backend; at ticks with delivered messages, the unperturbed observation must give
0 mismatches and each perturbation must be reported. Usage: python extra_faults_e7.py <raw_dir> <out.json>"""
import json, os, sys
import numpy as np
from crucible6.evalx import proc_e7 as V2
from crucible6.evalx.common import load_world
from crucible6.evalx.comm import e7oracle as O

def main(raw, out_path, n_units=6, max_events=4):
    B = V2.detect_backends(jax=True)
    units = [json.loads(l) for l in open(os.path.join(raw, "units.jsonl"))]
    units = [u for u in units if u["config"] in ("E7-A", "E7-B", "E7-C")][:n_units]
    res = {"events": 0, "baseline_obs_mismatches": 0, "faults": {}, "c9": {}}
    def rec(kind, detected):
        d = res["faults"].setdefault(kind, {"injected": 0, "detected": 0}); d["injected"] += 1; d["detected"] += int(bool(detected))
    def recc9(kind, failed):
        d = res["c9"].setdefault(kind, {"trials": 0, "reported": 0}); d["trials"] += 1; d["reported"] += int(bool(failed))
    for u in units:
        cfg = V2.build_cfg(u["config"])
        params, s = load_world(os.path.join(raw, u["world_file"]), cfg)
        tr = np.load(os.path.join(raw, u["trajectory_file"]))
        gn, vn = B.obs_names(cfg)
        gi = {n: k for k, n in enumerate(gn)}
        done = 0
        for t in range(tr["actions"].shape[0]):
            s1, ev = B.step_ref(cfg, params, s, tr["actions"][t], tr["utter"][t])
            msg, heard = O.expected_message_obs(cfg, params, s1)
            hits = np.argwhere(msg > 0)                     # [agent, y, x, b, sym]
            if len(hits) and done < max_events:
                o = B.observe_ref(cfg, params, s1)
                base = O.check_message_obs(cfg, params, s1, o["grid"], o["vec"], gn, vn)["mismatches"]
                res["events"] += 1; res["baseline_obs_mismatches"] += base
                a, y, x, b, sym = (int(v) for v in hits[0])
                S = msg.shape[4]; V = cfg.view
                # F1 symbol altered in the observation
                g = o["grid"].copy(); src = gi[f"msg_{b}_{sym}"]; dst = gi[f"msg_{b}_{(sym + 1) % S}"]
                g[a, y, x, dst], g[a, y, x, src] = g[a, y, x, src], 0.0
                rec("obs_symbol_altered", O.check_message_obs(cfg, params, s1, g, o["vec"], gn, vn)["mismatches"] > 0)
                # F2 delivered message dropped from the observation
                g = o["grid"].copy(); g[a, y, x, src] = 0.0
                rec("obs_message_dropped", O.check_message_obs(cfg, params, s1, g, o["vec"], gn, vn)["mismatches"] > 0)
                # F3 message shown at the wrong (adjacent) window cell
                g = o["grid"].copy(); v = g[a, y, x, src]; g[a, y, x, src] = 0.0; g[a, (y + 1) % V, x, src] += v
                rec("obs_message_misplaced", O.check_message_obs(cfg, params, s1, g, o["vec"], gn, vn)["mismatches"] > 0)
                # F4 spurious message for a receiver that got nothing at that cell
                emp = np.argwhere(msg[..., b, :].sum(axis=-1) == 0)
                if len(emp):
                    a2, y2, x2 = (int(v) for v in emp[0]); g = o["grid"].copy(); g[a2, y2, x2, src] = 1.0
                    rec("obs_spurious_message", O.check_message_obs(cfg, params, s1, g, o["vec"], gn, vn)["mismatches"] > 0)
                # F5 heard-far summary perturbed (when the profile has it)
                if heard is not None:
                    vi = {n: k for k, n in enumerate(vn)}
                    names = [n for n in vn if n.startswith("heard_")]
                    if names:
                        vv = o["vec"].copy(); vv[a, vi[names[0]]] += 1.0
                        rec("obs_heard_far_perturbed", O.check_message_obs(cfg, params, s1, o["grid"], vv, gn, vn)["mismatches"] > 0)
                # C9: compare_observations ref vs jaxb, then perturbations above and below the 1e-6 tolerance
                if B.observe_jax is not None:
                    oj = B.observe_jax(cfg, params, s1)
                    recc9("baseline_reported_as_failure", not O.compare_observations(o, oj)["pass"])
                    for kind, eps in (("perturb_1e-5", 1e-5), ("perturb_5e-7_below_tol", 5e-7)):
                        pj = {"grid": oj["grid"].copy(), "vec": oj["vec"].copy()}; pj["grid"][a, y, x, src] += eps
                        recc9(kind, not O.compare_observations(o, pj)["pass"])
                    pj = {"grid": oj["grid"].copy(), "vec": oj["vec"].copy()}; z = np.argwhere(pj["grid"] == 0)
                    if len(z):
                        pj["grid"][tuple(z[0])] = 1e-9                      # support change (zero -> tiny nonzero)
                        recc9("support_change_1e-9", not O.compare_observations(o, pj)["pass"])
                done += 1
            s = s1
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
