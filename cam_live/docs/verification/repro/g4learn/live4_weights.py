"""G4-learn: do attempt 4's continual-learning updates really change the stored weights? Read-only.
1. recompute nn.model.group_hashes (sha256 of name + float32 bytes, name-sorted) from the checkpoints' safetensors and
   compare with the hashes the learner logged in learning_updates.jsonl (hash_before of the first update = the
   initial weights; hash_after of the last = what the checkpoint should hold);
2. check the logged hash chain (each learner update starts from the previous one's weights, or a live policy update
   lies in between);
3. tensor-level differences between the promoted checkpoint (00:50 UTC) and the final one (01:06 UTC), relative to
   the weight norms.
Usage: python -I live4_weights.py <run_dir> > out.json"""
import hashlib, json, sys, os
import torch
from safetensors import safe_open
R = sys.argv[1]
GROUPS = ["experiential", "heads", "semantic_adapters", "reward"]

def load(ck):
    out = {}
    for g in GROUPS:
        with safe_open(os.path.join(ck, "weights", f"{g}.safetensors"), "pt") as f:
            out[g] = {k: f.get_tensor(k) for k in f.keys()}
    return out

def ghash(ts):
    h = hashlib.sha256()
    for k in sorted(ts):
        h.update(k.encode()); h.update(memoryview(ts[k].to(torch.float32).contiguous().numpy()).cast("B"))
    return h.hexdigest()

rows = [json.loads(l)["data"] for l in open(os.path.join(R, "learning_updates.jsonl"))]
learner = [r for r in rows if r["timescale"] in ("frequent", "slow_adapters") and r["notes"].startswith("{")]
policy = [r for r in rows if r["timescale"] == "frequent" and not r["notes"].startswith("{")]
res = {"n_learner_weight_updates": len(learner), "n_live_policy_updates": len(policy)}
first, last = learner[0], learner[-1]
res["initial_hashes_logged"] = first["hash_before"]
res["final_hashes_logged"] = last["hash_after"]
# chain: consecutive learner updates
breaks, explained = 0, 0
order = sorted(rows, key=lambda r: r["ts"])
prev = None
for r in order:
    if r in learner:
        if prev is not None:
            for g in ("experiential", "heads", "semantic_adapters"):
                if r["hash_before"].get(g) != prev["hash_after"].get(g):
                    breaks += 1
                    between = [p for p in policy if prev["ts"] < p["ts"] < r["ts"] and g in p.get("param_groups", [])]
                    explained += int(bool(between))
        prev = r
res["hash_chain"] = {"breaks": breaks, "explained_by_a_live_policy_update_in_between": explained}
# groups changed per update
res["updates_changing"] = {g: sum(1 for r in learner if r["hash_before"].get(g) != r["hash_after"].get(g)) for g in GROUPS}
res["reward_changed_by_any_learner_update"] = any(r["hash_before"].get("reward") != r["hash_after"].get("reward") for r in learner)
ck93 = os.path.join(R, "checkpoints", "ckpt_00000093")
prom = os.path.join(R, "learner", "promoted", "ckpt_000001_13beedd9")
W93, WP = load(ck93), load(prom)
res["recomputed_hash_ckpt93"] = {g: ghash(W93[g]) for g in GROUPS}
res["ckpt93_equals_final_logged"] = {g: res["recomputed_hash_ckpt93"][g] == last["hash_after"].get(g) for g in GROUPS}
res["ckpt93_equals_initial_logged"] = {g: res["recomputed_hash_ckpt93"][g] == first["hash_before"].get(g) for g in GROUPS}
res["recomputed_hash_promoted"] = {g: ghash(WP[g]) for g in GROUPS}
# which logged state does the promoted checkpoint match?
hits = {}
for g in GROUPS:
    hits[g] = [r["update_id"] for r in learner if r["hash_after"].get(g) == res["recomputed_hash_promoted"][g]][-1:]
res["promoted_matches_logged_hash_after_of"] = hits
diff = {}
for g in GROUPS:
    a, b = WP[g], W93[g]
    num = sum(float(((b[k].float() - a[k].float()) ** 2).sum()) for k in b if k in a)
    den = sum(float((a[k].float() ** 2).sum()) for k in a)
    nchg = sum(int(not torch.equal(a[k], b[k])) for k in b if k in a)
    diff[g] = {"tensors": len(b), "tensors_changed": nchg, "delta_norm": num ** 0.5, "weight_norm": den ** 0.5,
               "relative": (num / den) ** 0.5 if den else None}
res["promoted_0050_to_final_0106"] = diff
# logged delta norms between the two times
tp = json.load(open(os.path.join(prom, "MANIFEST.json"))).get("created_at")
res["promoted_created_at"] = tp
sums = {}
for r in learner + policy:
    if tp and r["ts"] > tp:
        for g, v in (r.get("weight_delta") or {}).items():
            sums[g] = sums.get(g, 0.0) + float(v)
res["logged_delta_norm_sum_after_promotion"] = sums
print(json.dumps(res, indent=1))
