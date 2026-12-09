"""WS-REV: obvious bypasses of the Phase 3 launcher / mint guards, against temporary roots only (the real sealed root is
never touched: PR.SEALED_ROOT is replaced by a temporary stand-in before any call)."""
import json, os, subprocess, sys, tempfile, time
P3 = sys.argv[1]; base = sys.argv[2]; dummy = sys.argv[3]
sys.path.insert(0, P3)
import protocol as PR
real = tempfile.mkdtemp(prefix="standin-real-", dir=base)
PR.SEALED_ROOT = real                                        # stand-in for the real root in every guard call below
import guards as G
out = {}
exp = PR.EXPERIMENT_ID
T = tempfile.mkdtemp(prefix="root-", dir=base)
rp = G.receipt_path(G.sealed_dir(T, exp), "eval"); rp.parent.mkdir(parents=True); rp.write_text("{}")
out["1 receipt present, same root -> refused"] = G.training_refusals(T, exp, "primary", 50, False)
T2 = tempfile.mkdtemp(prefix="other-", dir=base)
out["2 receipt present, registered run pointed at another sealed root -> refusals"] = G.training_refusals(T2, exp, "primary", 50, False)
link = os.path.join(base, "link-to-real"); os.path.islink(link) and os.unlink(link); os.symlink(real, link)
out["3 smoke run via a symlink to the (stand-in) real root: is_real_root"] = G.is_real_root(link)
out["3b same via the real path"] = G.is_real_root(real)
os.environ["P3_EVAL_KEY"] = "0" * 64
out["4 salt held in a variable not named *SALT*: refusals"] = G.training_refusals(T2, exp, "primary", 50, False)
del os.environ["P3_EVAL_KEY"]
procs = {}
for name, argv in {"--role primary": ["--role", "primary"], "--role=primary": ["--role=primary"]}.items():
    p = subprocess.Popen([sys.executable, dummy, "train", "--arm", "ppo", "--seed", "50"] + argv + ["20"])
    procs[name] = p
time.sleep(1.0)
live = G.running_training_processes("primary", smoke=False)
out["5 mint's live-training scan sees"] = {n: (p.pid in live) for n, p in procs.items()}
out["5b mint_refusals('eval')"] = G.mint_refusals("eval", smoke=False)
for p in procs.values(): p.kill()
print(json.dumps(out, indent=1, default=str))
