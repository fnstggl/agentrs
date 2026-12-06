"""Driver for the reviewer's E11/v4.1 adversarial probes. Each probe runs in a fresh jailed learner on CPUs 40-47
(B = 16 MiB); an orchestrator sampler records peak holdings every 5 ms. Writes <out>.json."""
import json, os, sys, threading, time
import crucible6
assert "tmp-r8" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs, quota
from crucible6.iso.launcher import Cluster, RoleError
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
B = 16 << 20
with open(os.path.join(HERE, "rattack41.py"), "rb") as fh:
    adir = fs.code_tree("rattack41", {"rattack41.py": fh.read()})
res = {}
PROBES = [("limits", "limits", {}), ("frag_attack", "frag_attack", {}), ("ioctl_routes", "ioctl_routes", {}),
          ("thread_escape", "thread_escape", {}), ("cgroup_and_proc", "cgroup_and_proc", {}),
          ("statvfs_channel", "statvfs_channel", {}), ("shared_inode_probe", "shared_inode_probe", {})]
for name, fn, kw in PROBES:
    with Cluster(cores=list(range(40, 48)), disk_budget=B) as c:
        h = c.start_learner(code_dirs=[adir], cores=[40, 41, 42, 43])
        obs = {"peak": 0, "stop": False}
        def poll():
            while not obs["stop"]:
                try: obs["peak"] = max(obs["peak"], quota.held(h.work, h.pid, h.proc_uid, 10 ** 6)[0])
                except Exception: pass
                time.sleep(0.005)
        th = threading.Thread(target=poll, daemon=True); th.start()
        rec = {"fn": fn, "kw": kw}
        try: rec["returned"] = h.call("rattack41:" + fn, kw, timeout=300)
        except RoleError as e: rec["error"] = str(e)[:400]
        obs["stop"] = True; th.join()
        st = h.stopped or {}
        rec.update(orchestrator_peak=obs["peak"], over_budget=obs["peak"] > B,
                   watchdog_stopped=bool(st), watchdog_bytes=st.get("bytes"), stop_reason=st.get("reason"))
        res[name] = rec; h.close()
        print(name, json.dumps(rec)[:500], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("WROTE", OUT)
