"""Learner process that can import ONLY crucible6_client (+numpy); the world runs in a child simulator process.
usage: boundary_demo.py   (PYTHONPATH must contain ./learner_path only, NOT the C6 src tree)"""
import json, os, socket, subprocess, sys, time
import numpy as np
try:
    import crucible6  # noqa: F401
    print("LEAK: learner can import crucible6"); sys.exit(1)
except ImportError:
    print("learner: crucible6 is NOT importable (good)")
from crucible6_client import RemoteVecEnv

C6 = "/tmp/claude-0/clr-repos/c6-e44b251e/crucible6/src"
PY = sys.executable
cfg_json = sys.argv[1]
mine, theirs = socket.socketpair()
env = dict(os.environ, PYTHONPATH=C6)
sim = subprocess.Popen([PY, "sim_server.py", str(theirs.fileno()), "sim_store"], stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE, pass_fds=[theirs.fileno()], env=env, text=True)
theirs.close()
def req(obj):
    sim.stdin.write(json.dumps(obj) + "\n"); sim.stdin.flush()
    return json.loads(sim.stdout.readline())
print("sim hello:", req.__name__ and json.loads(sim.stdout.readline()))
t0 = time.perf_counter()
r = req({"op": "configure", "cfg": cfg_json, "backend": "ref", "n_worlds": 3, "mode": "viability", "horizon": 128,
         "order": "sequential", "pool": {"kind": "training", "seeds": [0, 1, 2]}})
print("configure:", {k: r[k] for k in ("ok", "spec", "sealed")}, f"{time.perf_counter()-t0:.1f} s (pool build in the simulator)")
print("serve:", req({"op": "serve"}))
L = RemoteVecEnv(mine)
print("learner spec:", L.spec.to_dict())
obs = L.reset()
rng = np.random.default_rng(0)
t0 = time.perf_counter(); n = 0
for t in range(128):
    obs, rew, done, info = L.step(rng.integers(0, L.n_actions, (L.n_worlds, L.n_agents)))
    n += 1
dt = time.perf_counter() - t0
print(f"learner: {n} remote steps x {L.n_worlds} worlds: {dt/n*1e3:.2f} ms/step ({dt/n/L.n_worlds*1e3:.2f} ms per world-step); "
      f"obs {obs['grid'].shape} {obs['vec'].shape}; reward {rew.shape}; info keys {sorted(info)}")
aud = req({"op": "audit"})["audit"]
ops = sorted({(a["op"], tuple(a["keys"]), tuple(sorted(a["arrays"]))) for a in aud})
print("every frame header sent to the learner (op, header keys, arrays):", ops)
L.close(); print("close:", req({"op": "close"})); sim.wait(timeout=10)
