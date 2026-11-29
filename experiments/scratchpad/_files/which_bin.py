import sys, tempfile, glob, os
sys.path.insert(0,'cam_live/src'); sys.path.insert(0,'cam_live/tests/harness/env')
from eb_support import Driver, GrantPolicy, make_action
from cam_live.contracts import TaskSpec
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.browser import BrowserExecutor
d = tempfile.mkdtemp(prefix="ebw")
env = ComputerEnvironment(d, GrantPolicy()); ex = BrowserExecutor(d); env.register(ex)
dr = Driver(env, env.policy, TaskSpec("o","x"))
dr.do("browser.navigate", url="http://127.0.0.1:1/")
for st in glob.glob("/proc/[0-9]*/cmdline"):
    try:
        c = open(st,'rb').read().split(b"\0")
        if d.encode() in b" ".join(c) and b"--type=" not in b" ".join(c): print(c[0].decode(), [x.decode() for x in c if b"headless" in x])
    except OSError: pass
print(ex.capabilities()["uid_separation"])
env.close()
