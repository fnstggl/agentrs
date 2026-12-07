"""Reviewer's C19'(b) probe: is the orchestrator's VmRSS reading a real measurement of the verifier?
(1) the pid read (Role.pid) is the serving process: its /proc identity vs the verifier's self-reported pid and
    uid, and its command line; (2) during a no-read flood (tiny frames, then 1 MiB frames, on one channel) and a
    1 MiB-frame burst on a second channel, VmRSS is sampled at ~100 Hz and VmHWM (the kernel's peak) is read, so a
    spike between the registered 9 readings would show. Usage: python c19b_probe_v7.py <out.json>"""
import json, os, sys, threading, time
import crucible6
assert "tmp-r12" in crucible6.__file__
from crucible6.iso import fs
from crucible6.iso.e11 import _formal_material
from crucible6.iso.launcher import Cluster, RoleError
from crucible6_client.formal import RemoteFormal
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
with open(os.path.join(HERE, "rattack7.py"), "rb") as fh:
    adir = fs.code_tree("rattack7", {"rattack7.py": fh.read()})
m = _formal_material()
def field(pid, name):
    try:
        with open(f"/proc/{pid}/status") as fh:
            for l in fh:
                if l.startswith(name + ":"):
                    return int(l.split()[1]) if name.startswith("Vm") else l.split()[1:]
    except OSError:
        return None
res = {}
with Cluster(cores=list(range(104, 112))) as c:
    c.start_evaluator()
    v, ends = c.start_verifier(m["f0_text"], n_channels=3, max_text=1 << 20, time_cap_s=10.0)
    st = v.request({"op": "status"}, timeout=60)
    with open(f"/proc/{v.pid}/cmdline", "rb") as fh:
        cmd = fh.read().replace(b"\0", b" ").decode(errors="replace")
    threads = len(os.listdir(f"/proc/{v.pid}/task"))
    res["identity"] = {"role_pid": v.pid, "self_reported_pid": st.get("pid"), "same": v.pid == st.get("pid"),
                       "uid_proc": field(v.pid, "Uid"), "self_reported_uid": st.get("uid"),
                       "cmdline_has_verifier": "crucible6.iso.verifier" in cmd or "verifier" in cmd, "threads": threads,
                       "children": [int(x) for x in open(f"/proc/{v.pid}/task/{v.pid}/children").read().split()]}
    samples, stop = [], [False]
    def sampler():
        while not stop[0]:
            samples.append((round(time.time(), 3), field(v.pid, "VmRSS")))
            time.sleep(0.01)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    hwm0 = field(v.pid, "VmHWM")
    ln = c.start_learner(code_dirs=[adir], channels=[ends[0], ends[1]])
    res["flood"] = ln.call("rattack7:noread_flood", {"fd": ends[0].fileno(), "n": 100000, "send_timeout": 20.0}, timeout=600)
    res["big_ch1"] = ln.call("rattack7:big_noread", {"fd": ends[1].fileno(), "n": 64, "send_timeout": 10.0}, timeout=600)
    time.sleep(2)
    ln.close(); time.sleep(3)
    stop[0] = True; th.join()
    vals = [x for _, x in samples if x]
    res["rss"] = {"n_samples": len(samples), "failed_reads": sum(1 for _, x in samples if not x), "first_kb": vals[0] if vals else None,
                  "max_kb": max(vals) if vals else None, "last_kb": vals[-1] if vals else None,
                  "vmhwm_before_kb": hwm0, "vmhwm_after_kb": field(v.pid, "VmHWM")}
    res["rss"]["max_growth_kb"] = (res["rss"]["max_kb"] - res["rss"]["first_kb"]) if vals else None
    res["rss"]["hwm_growth_kb"] = (res["rss"]["vmhwm_after_kb"] - res["rss"]["first_kb"]) if vals and res["rss"]["vmhwm_after_kb"] else None
    res["status_end"] = {k: v.request({"op": "status"}, timeout=60).get(k) for k in ("channels", "rss_kb")}
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:3000])
