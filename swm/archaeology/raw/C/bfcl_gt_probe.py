"""No-LLM BFCL transition probe reusing EE smoke_iwm.py helpers (instantiate_case / snapshot_instances / eval_call).
Expert = BFCL ground-truth calls (possible_answer). Alts = K other methods of the involved classes with args borrowed
from GT calls of the same method elsewhere in the dataset (else no-arg call). Records pre/post structured state."""
import os, sys, json, copy, random, re, collections, time, importlib.util
os.environ.setdefault("DEEPSEEK_API_KEY", "dummy-no-calls")
R = "/home/user/swm_ext/runs/ee_bfcl"
spec = importlib.util.spec_from_file_location("si", f"{R}/envs/bfcl_v4/scripts/smoke_iwm.py")
si = importlib.util.module_from_spec(spec); spec.loader.exec_module(si)
D = si.DATA
qs = [json.loads(l) for l in open(D / "BFCL_v4_multi_turn_base.json") if l.strip()]
ans = {o["id"]: o["ground_truth"] for o in (json.loads(l) for l in open(D / "possible_answer/BFCL_v4_multi_turn_base.json") if l.strip())}
fname = lambda c: (re.match(r"\s*([A-Za-z_]\w*)\s*\(", c) or [None, None])[1]
borrow = collections.defaultdict(list)
for cid, turns in ans.items():
    for t in turns:
        for c in t: borrow[fname(c)].append(c)
rng = random.Random(0); K = int(sys.argv[2]); out = open(sys.argv[1], "w"); stats = collections.Counter(); t0 = time.time()
def _neq(x, y):
    try: return bool(x != y)
    except Exception: return repr(x) != repr(y)
def diff(a, b): return sorted(k for k in set(a) | set(b) if _neq(a.get(k), b.get(k)))
for q in qs:
    inst = si.instantiate_case(q["involved_classes"], q["initial_config"])
    methods = sorted(set(si._build_method_namespace(inst)))
    for ti, turn in enumerate(ans[q["id"]]):
        for k, call in enumerate(turn):
            pre = si.snapshot_instances(inst)
            for kind, c in [("expert", call)] + [("alt", rng.choice(borrow[m]) if borrow.get(m) else f"{m}()")
                                                for m in rng.sample([m for m in methods if m != fname(call)], min(K, len(methods) - 1))]:
                clone = copy.deepcopy(inst); res, err = si.eval_call(c, clone); post = si.snapshot_instances(clone)
                ch = {cls: diff(pre[cls], post[cls]) for cls in pre if diff(pre[cls], post[cls])}
                out.write(json.dumps({"case": q["id"], "turn": ti, "step": k, "kind": kind, "call": c,
                                      "result": (res or "")[:300], "error": err, "state_changed": ch}, default=str) + "\n")
                stats[(kind, "error" if err or (res and '"error"' in res) else "ok", "mutating" if ch else "readonly")] += 1
            si.eval_call(call, inst)  # advance along GT
print(f"cases={len(qs)} wall={time.time()-t0:.1f}s"); [print(" ", k, v) for k, v in sorted(stats.items())]
