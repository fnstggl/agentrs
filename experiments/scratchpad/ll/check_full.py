"""Summarise a full-size warm-started run (LL check): init report, provenance, decisions, checkpoints."""
import json, os, sys
R = sys.argv[1]
rep = json.load(open(f"{R}/learner/init_from.json"))
print("init:", {k: rep.get(k) for k in ("mode", "checkpoint_id", "weights", "tensors_at_start", "optimizer_tensors_at_start", "signature_notes")})
print("learner:", rep.get("learner"), "providers:", rep.get("providers"))
ck = sorted(d for d in os.listdir(f"{R}/checkpoints") if d.startswith("ckpt_"))
m = json.load(open(f"{R}/checkpoints/{ck[-1]}/MANIFEST.json"))
print("checkpoints:", ck, "| last parent:", m["parent"], "| manifest init_from:", {k: m["init_from"][k] for k in ("mode", "checkpoint_id")})
print("run.json init_from:", {k: json.load(open(f"{R}/run.json"))["init_from"][k] for k in ("mode", "checkpoint_id", "staged")})
st = json.load(open(f"{R}/state.json"))
print("status:", st["status"], "| decisions:", st.get("lifetime", {}).get("decisions"))
ops = [json.loads(l)["data"]["decision"] for l in open(f"{R}/decisions.jsonl") if '"decision"' in l]
print("decisions:", [(d["chosen"]["operation"], d["model_version"], d["diagnostics"].get("lifetime")) for d in ops])
led = f"{R}/learner/outcome_ledger.jsonl"
print("own ledger entries:", sum(1 for _ in open(led)) if os.path.exists(led) else 0)
ups = f"{R}/learner/learner_updates.jsonl"
print("learning updates in this run:", sum(1 for _ in open(ups)) if os.path.exists(ups) else 0)
