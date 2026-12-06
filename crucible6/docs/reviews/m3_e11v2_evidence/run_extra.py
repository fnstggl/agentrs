"""Reviewer's extra E11/v2 attacks through the launcher of the fresh clone at 2b097600e (CPUs 48-55)."""
import json, os, sys, threading, time
import crucible6
assert "tmp-r6" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs, quota
from crucible6.iso.launcher import Cluster, RoleError
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
MiB = 1 << 20
CORES = list(range(48, 56))
with open(os.path.join(HERE, "rattack2.py"), "rb") as fh:
    adir = fs.code_tree("rattack2", {"rattack2.py": fh.read()})
res = {}
with Cluster(cores=CORES) as c:
    ev = c.start_evaluator()
    sim, _ = c.start_simulator(n_channels=0)
    a = c.start_learner(code_dirs=[adir])
    extra = ["/proc/1", "/proc", "/proc/self", "/workspace", "/workspace/crucible6-work", "/workspace/venvs", "/var/tmp",
             "/var/tmp/crucible6-jail", "/tmp", "/dev/shm", "/sys", "/sys/fs/cgroup", "/etc", "/etc/hostname", "/etc/passwd",
             "/usr", "/usr/bin", "/usr/lib/x86_64-linux-gnu", "/home", "/run", sim.work, c.salt_dir, c.run_dir, a.work]
    names = {p: ("<host path of own chroot work dir>" if p == a.work else "<simulator dir>" if p == sim.work else
                 "<evaluator dir>" if p == c.salt_dir else "<orchestrator dir>" if p == c.run_dir else p) for p in extra}
    r = a.call("rattack2:stat_more", {"paths": extra})
    res["stat_more_jailed"] = {names.get(k, k): v for k, v in r.items()}
    res["nlink_before"] = a.call("rattack2:nlink")
    b1, b2 = c.start_learner(code_dirs=[adir]), c.start_learner(code_dirs=[adir])
    res["nlink_with_two_more_learners"] = a.call("rattack2:nlink")
    b1.close(); b2.close()
    time.sleep(0.5)
    res["nlink_after_they_close"] = a.call("rattack2:nlink")
    a.close()
# ---- C14: fast writers (16 MiB budget)
B = 16 * MiB
for name, entry, kw in (("fastfill_8MiB_files_no_pause", "rattack2:fastfill", {"n_files": 40, "mb_each": 8}),
                        ("fallocate_15MiB_files", "rattack2:falloc", {"n_files": 40, "mb_each": 15}),
                        ("stderr_flood_12MiB", "rattack2:stderr_flood", {"mb": 12})):
    with Cluster(cores=CORES, disk_budget=B) as c:
        h = c.start_learner(code_dirs=[adir])
        obs = {"max": 0, "stop": False}
        def poll():
            while not obs["stop"]:
                try:
                    obs["max"] = max(obs["max"], quota.dir_usage(h.work, 10**6)[0])
                except Exception:
                    pass
                time.sleep(0.002)
        th = threading.Thread(target=poll, daemon=True); th.start()
        rec = {"entry": entry, "kw": kw}
        try:
            rec["returned"] = h.call(entry, kw, timeout=300)
        except RoleError as e:
            rec["error"] = str(e)[:200]
        time.sleep(0.3)
        obs["stop"] = True; th.join()
        st = h.stopped or {}
        rec.update(stopped=bool(st), watchdog_bytes_at_stop=st.get("bytes"), reviewer_observed_max_bytes=obs["max"],
                   budget=B, bound=B + 8 * MiB, alive_after=h.alive(),
                   stderr_log_bytes=os.path.getsize(h.err_path) if os.path.exists(h.err_path) else None)
        res[name] = rec
        h.close()
json.dump(res, open(OUT, "w"), indent=1, default=str)
print("done")
