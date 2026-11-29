"""BB: per-decision anatomy of a CAM-on-Ornith run (OC / OBp): who wrote the chosen action (provenance), its prior
pi0 and the top prior, the exploration floor, how many valid actions the generator wrote and the best prior logp
among them - by objective and decision index (EU / LA's question: does the stronger model's generation degrade with
its own history, as Qwen3-4B's does?).   python bb_cam_decisions.py RUN_DIR [OUT.json]"""
import glob
import json
import os
import sys


def rows(run_dir):
    out = []
    for od in sorted(glob.glob(os.path.join(run_dir, "obj0*"))):
        for i, ln in enumerate(open(os.path.join(od, "decisions.jsonl"))):
            x = json.loads(ln)["data"]["decision"]
            dg = x.get("diagnostics") or {}
            g = dg.get("generation") or {}
            sel = (dg.get("selection") or {})
            la = sel.get("la") or {}
            pi0 = la.get("pi0") or []
            plp = la.get("prior_logp") or []
            if not pi0:          # rule backbone_prior: the executed distribution is the prior (+ the residual's share)
                import math
                pi0 = list(x.get("probabilities") or [])
                plp = [math.log(p) if p > 0 else -99.0 for p in pi0]
            cands = x.get("candidates") or []
            prov = [(c.get("action") or {}).get("provenance") for c in cands]
            ci = x.get("chosen_index")
            bb = [j for j, p in enumerate(prov) if p == "backbone"]
            out.append({"objective": os.path.basename(od), "i": i, "rule": x.get("exploration"),
                        "chosen_op": (x.get("chosen") or {}).get("operation"),
                        "chosen_prov": prov[ci] if ci is not None and ci < len(prov) else None,
                        "chosen_pi0": pi0[ci] if ci is not None and ci < len(pi0) else None,
                        "top_pi0": max(pi0) if pi0 else None, "eps_floor": dg.get("eps_floor"),
                        "chosen_prob": (x.get("probabilities") or [None] * (ci + 1))[ci] if ci is not None else None,
                        "n_candidates": len(cands), "n_backbone_valid": g.get("n_backbone_valid"),
                        "n_backbone_candidates": len(bb),
                        "best_backbone_prior_logp": max([plp[j] for j in bb if j < len(plp)], default=None),
                        "prompt_tokens": g.get("prompt_tokens")})
    return out


if __name__ == "__main__":
    r = rows(sys.argv[1])
    if len(sys.argv) > 2:
        json.dump(r, open(sys.argv[2], "w"), indent=1)
    for x in r:
        f = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
        print(x["objective"], x["i"], x["chosen_op"], x["chosen_prov"], "pi0", f(x["chosen_pi0"]), "top", f(x["top_pi0"]),
              "p", f(x["chosen_prob"]), "eps", f(x["eps_floor"]), "gen", x["n_backbone_valid"], "bbc",
              x["n_backbone_candidates"], "bestlp", f(x["best_backbone_prior_logp"]), "tok", x["prompt_tokens"])
