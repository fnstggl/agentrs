import sys, tempfile, json
sys.path.insert(0,'cam_live/src'); sys.path.insert(0,'cam_live/tests/harness/env')
from eb_support import Driver, make_action
from cam_live.contracts import TaskSpec, Limits
from cam_live.harness.auth.policy import PolicyService
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.browser import BrowserExecutor
from cam_live.harness.internal import InternalExecutor
from cam_live.harness.staging import StagingSites
d = tempfile.mkdtemp(prefix="ebea")
with StagingSites() as s:
    pol = PolicyService(d)
    task = TaskSpec("obj_smoke", "smoke", mode="staging", resources={"sites": list(s.urls.values()), "destinations": list(s.urls.values())},
                    interfaces=["structured_browser", "internal"], limits=Limits(duration_s=3600, max_external_actions=100, max_decisions=100))
    env = ComputerEnvironment(d + "/run", pol)
    env.register(InternalExecutor(d + "/run")); env.register(BrowserExecutor(d + "/run"))
    dr = Driver(env, pol, task)
    for op, kw in [("browser.navigate", dict(url=s.urls["structured"] + "/items")),
                   ("browser.fill", dict(role="textbox", name="Filter by name", text="beta")),
                   ("browser.click", dict(role="button", name="Apply filter")),
                   ("browser.inspect", {}), ("wait", dict(seconds=1)),
                   ("browser.navigate", dict(url="http://127.0.0.1:9/elsewhere"))]:
        a = make_action(op, **kw)
        dec = pol.authorize(a, task, {})
        r = env.execute(a, dec)
        print(op, "| auth:", dec.verdict, dec.reasons[:2], "| result:", r.status, r.failure_class, r.failure_detail[:160])
    env.close()
