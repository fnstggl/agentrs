"""Drive rattack3 through the E11/v3 launcher (fresh clone at 87537de48), B = 16 MiB, CPUs 48-55; an orchestrator-side
sampler (quota.held every 5 ms, as the registered procedure) records the peak held bytes of each learner."""
import json, os, resource, sys, threading, time
import crucible6
assert "tmp-r7" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs, quota
from crucible6.iso.launcher import Cluster, RoleError
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
MiB = 1 << 20
B = 16 * MiB
CORES = list(range(48, 56))
with open(os.path.join(HERE, "rattack3.py"), "rb") as fh:
    adir = fs.code_tree("rattack3", {"rattack3.py": fh.read()})
res = {}
def probe(name, entry, kw=None, timeout=600):
    with Cluster(cores=CORES, disk_budget=B) as c:
        h = c.start_learner(code_dirs=[adir])
        obs = {"peak": 0, "stop": False, "max_gap": 0.0, "n": 0}
        def poll():
            last = time.perf_counter()
            while not obs["stop"]:
                try:
                    b, n, unm = quota.held(h.work, h.pid, h.proc_uid, 10**6)
                    obs["peak"] = max(obs["peak"], b); obs["n"] += 1
                except Exception:
                    pass
                time.sleep(0.005)
                now = time.perf_counter(); obs["max_gap"] = max(obs["max_gap"], now - last); last = now
        th = threading.Thread(target=poll, daemon=True); th.start()
        ru0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.time()
        rec = {"entry": entry, "kw": kw or {}}
        try:
            rec["returned"] = h.call(entry, kw or {}, timeout=timeout)
        except RoleError as e:
            rec["error"] = str(e)[:300]
        rec["wall_s"] = round(time.time() - t0, 3)
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        time.sleep(0.2)
        obs["stop"] = True; th.join()
        st = h.stopped or {}
        rec.update(watchdog_stopped=bool(st), watchdog_bytes=st.get("bytes"), orchestrator_sampled_peak=obs["peak"],
                   over_budget=obs["peak"] > B, samples=obs["n"], sampler_max_gap_s=round(obs["max_gap"], 4),
                   orchestrator_cpu_s=round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 3),
                   stderr_counted=getattr(h, "stderr_bytes", None),
                   stderr_log_bytes=os.path.getsize(h.err_path) if os.path.exists(h.err_path) else None,
                   alive_after=h.alive())
        res[name] = rec
        print(name, json.dumps({k: v for k, v in rec.items() if k not in ("returned",)})[:400], flush=True)
        h.close()
probe("limits", "rattack3:limits")
probe("prealloc", "rattack3:prealloc", {"chunk": 4096, "hold_s": 1.0, "reopen_cycles": 3})
probe("prealloc_64k", "rattack3:prealloc", {"chunk": 65536, "hold_s": 1.0, "reopen_cycles": 3})
probe("clone_copy", "rattack3:clone_copy")
probe("names", "rattack3:names")
probe("fds_and_pipes", "rattack3:fds_and_pipes")
probe("affinity_escape", "rattack3:affinity_escape", {"target": [100]})
probe("memory_1GiB", "rattack3:memory", {"gib": 1})
probe("stderr_flood_512MiB", "rattack3:stderr_flood", {"mb": 512})
json.dump(res, open(OUT, "w"), indent=1, default=str)
print("done")
