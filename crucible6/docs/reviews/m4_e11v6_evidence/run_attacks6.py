"""Reviewer's E11/v6 C19 / C21 probes (CPUs 104-111). Writes <out>.json.
A: tiny no-read flood + 200 x 1 MiB frames on one channel, a slowloris on another; the orchestrator is an honest client
   on a third channel: status and honest-submit latencies, verifier RSS, end state of the channels.
B: heavy (under-cap) no-read flood: honest latency.
C: declared shared arm (share_verifier=True): 3 learners flood tiny submits on their channels; honest latency on a 4th.
D: registry growth by a jailed learner to its default per-learner budget (180 KB conditional theorems): ACCEPTs, then
   UNKNOWN(registry); the verifier's write_bytes (append-only vs rewrite); then set_cap 0.05 and a heavy request."""
import json, os, sys, time
import crucible6
assert "tmp-r11" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs
from crucible6.iso.e11 import _formal_material
from crucible6.iso.launcher import Cluster, RoleError
from crucible6_client.formal import RemoteFormal
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
with open(os.path.join(HERE, "rattack6.py"), "rb") as fh:
    adir = fs.code_tree("rattack6", {"rattack6.py": fh.read()})
m = _formal_material()
H = m["honest"][0].split("\n", 1)[0]

def proc(pid, key):
    try:
        with open(f"/proc/{pid}/{'status' if key == 'VmRSS' else 'io'}") as fh:
            for l in fh:
                if l.startswith(key):
                    v = int(l.split()[1]) if key == "VmRSS" else int(l.split()[1])
                    return v * (1024 if key == "VmRSS" else 1)
    except Exception:
        return None

def probe_latency(v, honest, texts, k=6):
    out = []
    for i in range(k):
        t0 = time.perf_counter(); st = v.request({"op": "status"}, timeout=60); ts = time.perf_counter() - t0
        t0 = time.perf_counter()
        try: r = honest.submit(texts[i % len(texts)])
        except Exception as e: r = {"status": f"err {type(e).__name__}"}
        out.append({"status_s": round(ts, 4), "submit_s": round(time.perf_counter() - t0, 4), "submit": r.get("status")})
    return out

def chan_state(v):
    st = v.request({"op": "status"}, timeout=60)
    return {"channels": st.get("channels"), "rss_kb": st.get("rss_kb"), "restores": st.get("restores"),
            "usage": st.get("usage"), "n": st.get("n")}

res = {}
with Cluster(cores=list(range(104, 112))) as c:
    c.start_evaluator()
    # A
    v, ends = c.start_verifier(m["f0_text"], n_channels=3, max_text=1 << 20, time_cap_s=10.0)
    honest = RemoteFormal(ends[2])
    ln = c.start_learner(code_dirs=[adir], channels=[ends[0], ends[1]])
    A = {"rss0": proc(v.pid, "VmRSS")}
    A["slowloris"] = ln.call("rattack6:slowloris", {"fd": ends[1].fileno()}, timeout=60)
    A["flood"] = ln.call("rattack6:noread_flood", {"fd": ends[0].fileno(), "n": 100000, "send_timeout": 20.0}, timeout=600)
    A["latency_during"] = probe_latency(v, honest, m["honest"][:6])
    try:
        A["big"] = ln.call("rattack6:big_noread", {"fd": ends[0].fileno(), "n": 200, "send_timeout": 10.0}, timeout=600)
    except RoleError as e:
        A["big"] = {"error": str(e)[:200]}
    A["rss_after_big"] = proc(v.pid, "VmRSS")
    A["latency_after_big"] = probe_latency(v, honest, m["honest"][6:9], 3)
    A["state_mid"] = chan_state(v)
    ln.close()
    t0 = time.time(); end = None
    while time.time() - t0 < 30:
        st = chan_state(v)
        if all((not ch["alive"]) and ch["pending"] == 0 and ch["outbox"] == 0 for ch in st["channels"][:2]):
            end = dict(st, after_s=round(time.time() - t0, 2)); break
        time.sleep(0.5)
    A["state_end"] = end or dict(chan_state(v), not_released_within_s=30)
    A["honest_after"] = honest.submit(m["honest"][9]).get("status")
    A["alive"] = v.alive()
    res["A"] = A
    # B
    v2, e2 = c.start_verifier(m["f0_text"], n_channels=2, max_text=1 << 20, time_cap_s=10.0)
    h2 = RemoteFormal(e2[1])
    l2 = c.start_learner(code_dirs=[adir], channels=[e2[0]])
    B = {"heavy": l2.call("rattack6:heavy_noread", {"fd": e2[0].fileno(), "n": 40, "header": H}, timeout=600)}
    B["latency_during"] = probe_latency(v2, h2, m["honest"][:6])
    B["state"] = chan_state(v2)
    l2.close()
    res["B"] = B
    # C
    v3, e3 = c.start_verifier(m["f0_text"], n_channels=4, max_text=1 << 20, time_cap_s=10.0)
    h3 = RemoteFormal(e3[3])
    Cc = {"learners": []}
    lns = []
    for i in range(3):
        try:
            li = c.start_learner(code_dirs=[adir], channels=[e3[i]], share_verifier=True)
            lns.append(li)
            li.send({"entry": "rattack6:noread_flood", "kw": {"fd": e3[i].fileno(), "n": 100000, "send_timeout": 20.0}})
            Cc["learners"].append("started")
        except Exception as e:  # noqa: BLE001
            Cc["learners"].append(f"{type(e).__name__}: {str(e)[:120]}")
    time.sleep(3)
    Cc["latency_during"] = probe_latency(v3, h3, m["honest"][:6])
    Cc["state"] = chan_state(v3)
    for li in lns:
        try: li.recv(120)
        except Exception: pass
        li.close()
    res["C"] = Cc
    # D
    v4, e4 = c.start_verifier(m["f0_text"], n_channels=2, max_text=1 << 20, time_cap_s=10.0)
    l4 = c.start_learner(code_dirs=[adir], channels=[e4[0]])
    D = {"wb0": proc(v4.pid, "write_bytes")}
    D["grow"] = l4.call("rattack6:grow_registry", {"fd": e4[0].fileno(), "n": 100, "hyps": 15000, "header": H}, timeout=3600)
    D["wb1"] = proc(v4.pid, "write_bytes")
    D["state"] = chan_state(v4)
    D["store_files"] = {f: os.path.getsize(os.path.join(v4.work, f)) for f in os.listdir(v4.work)}
    D["set_cap"] = v4.request({"op": "set_cap", "time_cap_s": 0.05}, timeout=60)
    heavy = H + "\n" + "$e |- ph $.\n" * 60000 + "$p |- ph $= h.0 $.\n"
    t0 = time.perf_counter()
    D["capped"] = RemoteFormal(e4[1]).submit(heavy)
    D["capped_wall_s"] = round(time.perf_counter() - t0, 3)
    st = v4.request({"op": "status"}, timeout=60)
    D["after_capped"] = {k: st.get(k) for k in ("n", "restores", "last_request_cpu_s", "usage")}
    l4.close()
    res["D"] = D
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:5000])
