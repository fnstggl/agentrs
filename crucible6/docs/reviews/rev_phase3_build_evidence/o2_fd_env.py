"""WS-REV: start a real LearnerProcess (random arm) while the evaluator holds an INHERITABLE fd to an evaluator file and
a salt-like variable; list the learner process's fds, environment and cwd from the outside."""
import json, os, sys
sys.path.insert(0, sys.argv[1] + "/src"); sys.path.insert(0, sys.argv[1] + "/experiments/discovery/phase3")
import protocol as PR
from crucible6.gen import disc
from crucible6.discovery import o2
secret = os.path.join(sys.argv[2], "evaluator-secret.txt")
with open(secret, "w") as f: f.write("mechanism record")
fd = os.open(secret, os.O_RDONLY); os.set_inheritable(fd, True)
os.environ["P3_EVAL_SALT"] = "deadbeef"; os.environ["MECH_TYPE"] = "thermal"
cfg = disc.family_config("A2-intake")
spec = PR.ARM_SPECS.get("random") or {"arm": "random"}
with o2.LearnerProcess(cfg, spec, scratch_root=sys.argv[2]) as proc:
    pid = proc.proc.pid
    fds = {n: os.readlink(f"/proc/{pid}/fd/{n}") for n in os.listdir(f"/proc/{pid}/fd")}
    env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
    print(json.dumps({"evaluator_inheritable_fd": fd, "learner_fds": fds,
                      "learner_env_keys": sorted(e.split(b"=")[0].decode() for e in env if e),
                      "learner_cwd": os.readlink(f"/proc/{pid}/cwd"), "landlock_abi": proc.landlock_abi,
                      "home_mode": oct(os.stat(proc.home).st_mode & 0o777)}, indent=1))
