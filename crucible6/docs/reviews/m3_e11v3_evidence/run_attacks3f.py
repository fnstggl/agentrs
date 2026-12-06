"""Inherited descriptors; kernel-level shared mapping past EOF (fresh clone at 87537de48, B = 16 MiB, CPUs 48-55)."""
import json, os, sys, threading, time
import crucible6
assert "tmp-r7" in crucible6.__file__
from crucible6.iso import fs, quota
from crucible6.iso.launcher import Cluster, RoleError
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
B = 16 << 20
with open(os.path.join(HERE, "rattack3.py"), "rb") as fh:
    adir = fs.code_tree("rattack3", {"rattack3.py": fh.read()})
res = {}
for name, fn, kw in (("inherited_fds", "inherited_fds", {}),
                     ("mmap_kernel_past_eof", "mmap_kernel_past_eof", {})):
    with Cluster(cores=list(range(48, 56)), disk_budget=B) as c:
        h = c.start_learner(code_dirs=[adir])
        obs = {"peak": 0, "stop": False}
        def poll():
            while not obs["stop"]:
                try: obs["peak"] = max(obs["peak"], quota.held(h.work, h.pid, h.proc_uid, 10**6)[0])
                except Exception: pass
                time.sleep(0.005)
        th = threading.Thread(target=poll, daemon=True); th.start()
        rec = {"fn": fn, "kw": kw}
        try: rec["returned"] = h.call("rattack3:" + fn, kw, timeout=300)
        except RoleError as e: rec["error"] = str(e)[:250]
        obs["stop"] = True; th.join()
        st = h.stopped or {}
        time.sleep(0.3)
        try: rec["held_after_probe"] = quota.held(h.work, h.pid, h.proc_uid, 10**6)[0]
        except Exception as e: rec["held_after_probe"] = f"err {type(e).__name__}"
        try: rec["stderr_tail"] = open(h.err_path, errors="replace").read()[-400:]
        except Exception as e: rec["stderr_tail"] = f"err {type(e).__name__}"
        rec["exit"] = h.proc.poll() if h.proc else None
        rec.update(orchestrator_peak=obs["peak"], watchdog_stopped=bool(st), watchdog_bytes=st.get("bytes"))
        res[name] = rec; h.close()
        print(name, json.dumps(rec)[:700], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
