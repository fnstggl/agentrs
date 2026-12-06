"""Driver for the reviewer's C16 DoS probes (CPUs 40-47). Writes <out>.json.
A: a jailed learner floods one verifier channel and never reads replies; is the verifier still serving (control
   status, an honest submission on another channel)? Verifier RSS while the reader keeps queueing 1 MiB frames.
   Recovery after the learner closes the flooding socket.
B: registry growth: n distinct conditional theorems with many hypotheses are ACCEPTed and appended; the registry file
   size; then, on a verifier with a short CPU cap, one capped request triggers the uncapped full-registry reload."""
import json, os, sys, time
import crucible6
assert "tmp-r9" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs
from crucible6.iso.e11 import _formal_material
from crucible6.iso.launcher import Cluster, RoleError
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
with open(os.path.join(HERE, "rattack5.py"), "rb") as fh:
    adir = fs.code_tree("rattack5", {"rattack5.py": fh.read()})

def rss(pid):
    try:
        with open(f"/proc/{pid}/status") as fh:
            return int(next(l.split()[1] for l in fh if l.startswith("VmRSS:"))) * 1024
    except Exception:
        return None

def status(v, t=20):
    t0 = time.time()
    try:
        r = v.request({"op": "status"}, timeout=t)
        return {"ok": bool(r.get("ok")), "n": r.get("n"), "served": r.get("served"), "s": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": type(e).__name__, "s": round(time.time() - t0, 2)}

m = _formal_material()
res = {}
with Cluster(cores=list(range(40, 48))) as c:
    c.start_evaluator()
    # ---------------- A: no-read flood
    v, ends = c.start_verifier(m["f0_text"], sealed=m["sealed"], n_channels=3, max_text=1 << 20, time_cap_s=10.0)
    ln = c.start_learner(code_dirs=[adir], channels=list(ends))
    A = {"verifier_pid": v.pid}
    A["baseline_submit"] = ln.call("rattack5:try_submit", {"fd": ends[0].fileno(), "text": m["honest"][0]}, timeout=120)
    A["baseline_status"] = status(v)
    A["rss_start"] = rss(v.pid)
    A["flood"] = ln.call("rattack5:noread_flood", {"fd": ends[1].fileno()}, timeout=600)
    A["status_after_flood"] = status(v, 20)
    A["other_channel_after_flood"] = ln.call("rattack5:try_submit", {"fd": ends[2].fileno(), "text": m["honest"][1],
                                                                       "timeout": 20}, timeout=120)
    A["rss_before_big"] = rss(v.pid)
    A["big"] = ln.call("rattack5:big_noread", {"fd": ends[1].fileno(), "n": 200}, timeout=600)
    time.sleep(2)
    A["rss_after_big"] = rss(v.pid)
    A["verifier_alive"] = v.alive()
    t0 = time.time()
    A["release"] = ln.call("rattack5:release", {}, timeout=120)
    rec = None
    while time.time() - t0 < 180:
        st = status(v, 5)
        if st.get("ok"):
            rec = dict(st, recovered_after_s=round(time.time() - t0, 1)); break
    A["recovery"] = rec or {"ok": False, "not_recovered_within_s": 180}
    A["rss_end"] = rss(v.pid)
    ln.close()
    res["A_noread_flood"] = A
    # ---------------- B: registry growth and uncapped reload
    v2, e2 = c.start_verifier(m["f0_text"], n_channels=2, max_text=1 << 20, time_cap_s=0.3)
    ln2 = c.start_learner(code_dirs=[adir], channels=list(e2))
    header = m["honest"][0].split("\n", 1)[0]
    B = {"time_cap_s": 0.3}
    B["grow"] = ln2.call("rattack5:grow_registry", {"fd": e2[0].fileno(), "n": 40, "hyps": 15000, "header": header},
                         timeout=1800)
    reg = os.path.join(v2.work, "registry.json")
    B["registry_bytes"] = os.path.getsize(reg) if os.path.exists(reg) else None
    B["status_after_grow"] = status(v2, 60)
    heavy = header + "\n" + "$e |- ph $.\n" * 60000 + "$p |- ph $= h.0 $.\n"
    B["capped_request"] = ln2.call("rattack5:try_submit", {"fd": e2[1].fileno(), "text": heavy, "timeout": 600}, timeout=900)
    B["status_after_capped"] = status(v2, 60)
    ln2.close()
    res["B_registry_growth"] = B
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:6000])
