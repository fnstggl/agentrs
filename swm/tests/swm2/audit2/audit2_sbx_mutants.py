# runs INSIDE the VM; copies src to the VM's own disk (outside the mounted repo), mutates the copy, runs the
# sandbox's own tests (self-test + src/swm2/sandbox/tests) against the copy
import os, shutil, subprocess, sys, json
SRC = sys.argv[1]; DST = "/tmp/audit2_mut_sbx"
MUT = [
 ("nsbox.py", "            _prctl(PR_SET_NO_NEW_PRIVS, 1)\n", "            pass\n", "no_new_privs not set"),
 ("nsbox.py", 'values = {"memory.oom.group": "1", "memory.swap.max": "0"}', 'values = {"memory.oom.group": "0", "memory.swap.max": "max"}', "swap allowed, oom.group off"),
 ("nsbox.py", "            if spec.get(\"new_session\"):\n                os.setsid()\n", "", "no setsid for the command"),
 ("nsbox.py", "            _capset_zero()\n", "", "capset(0) skipped"),
 ("nsbox.py", "    _prctl(PR_SET_DUMPABLE, 0)\n", "", "pid1 stays dumpable"),
 ("nsbox.py", "            if str(pid) not in _cg_read(f\"{self.v2}/{CG_LEAF}/cgroup.procs\").split():", "            if False:", "cgroup membership not verified"),
 ("nsbox.py", "        if strict and cg.missing:\n            os.kill(child, signal.SIGKILL)", "        if False:\n            os.kill(child, signal.SIGKILL)", "strict not re-checked after cg.add"),
 ("nsbox.py", "    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n", "", "core dumps allowed"),
 ("nsbox.py", 'shm = "mode=1777,size=64m"', 'shm = "mode=1777,size=4g"', "/dev/shm 4g"),
 ("nsbox.py", "        flags = MOUNT_ATTR_NOSUID | (0 if devices else MOUNT_ATTR_NODEV) | (MOUNT_ATTR_RDONLY if readonly else 0)", "        flags = (MOUNT_ATTR_RDONLY if readonly else 0)", "binds without nosuid/nodev"),
 ("nsbox.py", "        _prctl(PR_SET_PDEATHSIG, signal.SIGKILL)\n        if os.read(go_r, 1) != b\"g\":", "        if os.read(go_r, 1) != b\"g\":", "pid1 has no parent-death signal"),
 ("nsbox.py", "        flags |= CLONE_NEWIPC if u.get(\"ipc\") else 0\n", "", "ipc namespace not unshared"),
 ("nsbox.py", "        flags |= CLONE_NEWUTS if u.get(\"uts\") else 0\n", "", "uts namespace not unshared"),
 ("skills.py", "        if self.executed >= self.max_actions:", "        if self.executed > self.max_actions:", "action budget off by one (sandbox.skills.Broker)"),
 ("runner.py", 'env={"LANG": "C.UTF-8", **extra_env}', 'env={**os.environ, "LANG": "C.UTF-8", **extra_env}', "engine inherits the agent environment"),
 ("nsbox.py", "            if hard != resource.RLIM_INFINITY:\n                value = min(value, hard)\n            resource.setrlimit(which, (value, value))", "            if hard != resource.RLIM_INFINITY:\n                value = min(value, hard)\n            resource.setrlimit(which, (value, hard))", "rlimits soft only (hard left raisable)"),
]
out = []
only = [int(x) for x in sys.argv[2:]]
for i, (fn, old, new, desc) in enumerate(MUT):
    if only and i not in only: continue
    shutil.rmtree(DST, ignore_errors=True)
    shutil.copytree(SRC, DST + "/src", ignore=shutil.ignore_patterns("__pycache__", "bin"))
    shutil.copytree(os.path.join(os.path.dirname(SRC), "archaeology/raw/P2_audit"), DST + "/archaeology/raw/P2_audit")
    p = f"{DST}/src/swm2/sandbox/{fn}"
    s = open(p).read()
    if s.count(old) != 1:
        out.append({"i": i, "desc": desc, "status": f"NOT APPLIED (count {s.count(old)})"}); continue
    open(p, "w").write(s.replace(old, new))
    env = dict(os.environ, PYTHONPATH=DST + "/src", PYTHONDONTWRITEBYTECODE="1")
    st = subprocess.run([sys.executable, "-m", "swm2.sandbox.selftest"], capture_output=True, text=True, env=env, cwd=DST, timeout=300)
    miss = [l for l in st.stdout.splitlines() if l.startswith(("FAIL", "MISSING"))]
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", DST + "/src/swm2/sandbox/tests"], capture_output=True, text=True, env=env, cwd=DST, timeout=600)
    tail = pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else pt.stderr[-200:]
    killed = st.returncode != 0 or pt.returncode != 0
    out.append({"i": i, "file": fn, "desc": desc, "status": "killed" if killed else "SURVIVED", "selftest_rc": st.returncode,
                "selftest_fail": [m[:60] for m in miss][:3], "pytest": tail[-80:]})
    print(json.dumps(out[-1]), flush=True)
shutil.rmtree(DST, ignore_errors=True)
