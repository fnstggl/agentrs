"""Evaluation only. Per objective directory of a competence run: what the backbone proposed (backbone-written
candidates of every decision) and how often a proposal was identical to an action already executed in the same
objective (re-proposal), plus the run's slow (adapter) steps: proposal-learning loss, guard verdict."""
import glob, json, os, sys, collections
sys.path.insert(0, os.environ.get("CB_SRC", ""))

def canon(a):
    return json.dumps({"op": a.get("operation"), "args": a.get("arguments"), "steps": [
        (s.get("operation"), s.get("arguments")) for s in a.get("steps", []) or []]}, sort_keys=True, default=str)

def objective(d):
    rows = []
    for line in open(os.path.join(d, "decisions.jsonl")):
        try:
            rows.append(json.loads(line)["data"]["decision"])
        except Exception:
            pass
    executed, n_prop, n_re, ops, dup_chosen = set(), 0, 0, collections.Counter(), 0
    per_half = [[0, 0], [0, 0]]
    for t, r in enumerate(rows):
        bb = [c["action"] for c in r["candidates"] if "backbone" in c["action"].get("provenance", "").split("+")]
        h = 0 if t < len(rows) / 2 else 1
        for a in bb:
            n_prop += 1
            ops[a.get("operation")] += 1
            re_ = canon(a) in executed
            n_re += int(re_)
            per_half[h][0] += 1
            per_half[h][1] += int(re_)
        k = canon(r["chosen"])
        dup_chosen += int(k in executed)
        executed.add(k)
    return {"decisions": len(rows), "backbone_proposals": n_prop, "re_proposals_of_executed": n_re,
            "re_proposal_rate": round(n_re / n_prop, 3) if n_prop else None,
            "re_proposal_rate_first_half": round(per_half[0][1] / per_half[0][0], 3) if per_half[0][0] else None,
            "re_proposal_rate_second_half": round(per_half[1][1] / per_half[1][0], 3) if per_half[1][0] else None,
            "chosen_identical_to_executed": dup_chosen, "distinct_proposed_operations": len(ops),
            "proposed_operations": dict(ops.most_common(8))}

def slow_steps(agent_dir):
    out = []
    p = os.path.join(agent_dir, "learner", "learner_updates.jsonl")
    if not os.path.exists(p):
        return out
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if str(r.get("timescale", "")).startswith("slow"):
            notes = json.loads(r.get("notes") or "{}") if isinstance(r.get("notes"), str) else {}
            g = notes.get("guard") or {}
            pl = (g.get("by_provider") or {}).get("proposal_learning") or {}
            out.append({"ts": r.get("ts"), "losses": {k: round(v, 4) for k, v in (r.get("losses") or {}).items()},
                        "accepted": g.get("accepted"), "binding_provider": g.get("binding_provider"),
                        "proposal_learning_validation": [pl.get("validation_before"), pl.get("validation_after")],
                        "behaviour_changed": notes.get("behaviour_changed"),
                        "grad_by_loss": {k: round(v, 3) for k, v in (notes.get("adapter_grad_norm_by_loss") or {}).items()}})
    return out

res = {}
for run in sys.argv[2:]:
    run = run.rstrip("/")
    res[os.path.basename(run)] = {"objectives": {os.path.basename(d): objective(d) for d in sorted(glob.glob(run + "/obj*"))
                                                 if os.path.exists(os.path.join(d, "decisions.jsonl"))},
                                  "slow_steps": slow_steps(os.path.join(run, "agent"))}
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res, indent=1)[:6000])
