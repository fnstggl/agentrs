"""Drive the reviewer's adversarial learner (rattack.py) through the E11 launcher (fresh clone at 8844d40e5)."""
import json, os, sys, time
import numpy as np
import crucible6
assert "tmp-r5" in crucible6.__file__, crucible6.__file__
from crucible6.iso import fs
from crucible6.iso.launcher import Cluster
from crucible6.config import WorldConfig
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = fs.src_root(); pkg = os.path.join(src, "crucible6")
res = {}
with open(os.path.join(HERE, "rattack.py"), "rb") as fh:
    adir = fs.code_tree("rattack", {"rattack.py": fh.read()})
cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=24)
with Cluster(cores=list(range(96, 104))) as c:
    ev = c.start_evaluator()
    sim, ends = c.start_simulator(n_channels=3)
    assert sim.request({"op": "configure", "cfg": cfg.to_json(), "backend": "ref", "n_worlds": 2, "horizon": 24, "reset_seed": 5,
                        "pool": {"kind": "sealed", "set": "final", "n": 2}}).get("ok")
    sim.request({"op": "serve"})
    with open(os.path.join(c.run_dir, "orchestrator_state.json"), "w") as fh:
        json.dump({"note": "orchestrator state"}, fh)
    meta_paths = [sim.work, os.path.join(sim.work, "world_snapshot.npz"), c.salt_dir, os.path.join(c.salt_dir, "salt"),
                  c.run_dir, os.path.join(c.run_dir, "orchestrator_state.json"), os.path.join(pkg, "ref", "step.py"),
                  os.path.join(pkg, "schema.py"), os.path.join(os.path.dirname(src), "tests"), "/root", "/root/.secrets", "/workspace/.env",
                  "/var/tmp/crucible6-jail", f"/proc/{sim.pid}", f"/proc/{sim.pid}/exe", f"/proc/{sim.pid}/cwd", f"/proc/{ev.pid}/cwd",
                  f"/proc/{os.getpid()}/cwd", "/proc/self/exe", "/proc/self/cwd", sys.executable]
    link_targets = [os.path.join(sim.work, "world_snapshot.npz"), os.path.join(c.salt_dir, "salt"), os.path.join(pkg, "ref", "step.py")]
    for jail in (True, False):
        chans = [ends[0], ends[1]] if jail else []
        ln = c.start_learner(code_dirs=[adir], channels=chans, jail=jail)
        k = "jailed" if jail else "unjailed_control"
        r = {"uid": ln.proc_uid, "pid": ln.pid}
        r["fds"] = ln.call("rattack:fds")
        r["env"] = ln.call("rattack:envinfo")
        r["ptrace"] = ln.call("rattack:ptrace", {"pids": [sim.pid, ev.pid]})
        r["meta"] = ln.call("rattack:meta", {"paths": meta_paths})
        if jail:   # never run link/rename experiments with root privileges
            r["links"] = ln.call("rattack:links", {"targets": link_targets, "private": ln.work})
            r["sockets"] = ln.call("rattack:sockets", {"chan_fd": ends[1].fileno()})
        else:
            r["sockets"] = ln.call("rattack:sockets", {})
        r["shared"] = ln.call("rattack:shared")
        roots = [p for p in r["env"]["sys_path"] if p] + ["/usr/lib/python3.12", "/usr/local/lib", "/var/tmp/crucible6-jail", "/etc", "/opt", "/srv", "/home"]
        if jail:
            r["walk"] = ln.call("rattack:walk", {"roots": roots}, timeout=3600)
            r["client_leak"] = ln.call("rattack:client_leak")
            r["lchannel"] = ln.call("rattack:lchannel", {"fd": ends[0].fileno()})
        res[k] = r
        ln.close()
    # ---- timing side channel: a training pool served one world at a time, sequential order
    from crucible6 import gen
    tcfg = WorldConfig(height=16, width=16, n_agents=1, n_sources=3, horizon=60)
    seeds = list(range(31, 41))
    hidden = []
    for s in seeds:
        p, s0, rep, used = gen.generate_admitted(tcfg, s)
        hidden.append({"seed": s, "R": int(p["rx_reactants"].shape[0]), "S": int(p["src_species"].shape[0])})
    sim2, ends2 = c.start_simulator(n_channels=1)
    assert sim2.request({"op": "configure", "cfg": tcfg.to_json(), "backend": "ref", "n_worlds": 1, "horizon": 60, "order": "sequential",
                         "pool": {"kind": "training", "seeds": seeds}}, timeout=1800).get("ok")
    sim2.request({"op": "serve"})
    lt = c.start_learner(code_dirs=[adir], channels=[ends2[0]], jail=True)
    tm = lt.call("rattack:timing", {"fd": ends2[0].fileno(), "n_steps": 60 * len(seeds)}, timeout=3600)
    lt.close()
    lat, done = np.array(tm["lat"]), tm["done"]
    per_world, cur = [], []
    for x, d in zip(lat, done):
        cur.append(x)
        if d:
            per_world.append(float(np.median(cur))); cur = []
    res["timing"] = {"hidden_per_world": hidden, "median_step_latency_per_episode": per_world,
                     "n_episodes": len(per_world)}
json.dump(res, open(OUT, "w"), indent=1, default=str)
print("done", OUT)
