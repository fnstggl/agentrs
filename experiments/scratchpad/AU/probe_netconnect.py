import sys, tempfile, os
sys.path.insert(0, "/workspace/camlive/cam_live/src"); sys.path.insert(0, "/workspace/camlive/cam_live/tests/harness/auth")
from cam_live import contracts as C
from cam_live.harness.auth import PolicyService
from ea_helpers import act, live_task, authorize_live, prim
tmp = tempfile.mkdtemp(dir="."); run = os.path.join(tmp, "run"); os.makedirs(run)
clock = C.SimClock()
svc = PolicyService(run, clock=clock, fsync=False)
t = live_task(resources={})
authorize_live(svc, tmp, t, clock, read=["pypi.org", "files.pythonhosted.org", "*"])
a = act("sandbox.shell", arguments=dict(command="pip download x", network="scoped", hosts=["pypi.org", "files.pythonhosted.org"]))
d = svc.authorize(a, t, {})
print("authorize:", d.verdict, d.reasons, d.approval_id)
if d.approval_id:
    svc.resolve_approval(d.approval_id, True, "operator")
    d = svc.authorize(a, t, {})
    print("after approval:", d.verdict, d.reasons)
if d.verdict == "allow":
    print("grant ok", svc.check_grant(a, d))
    p = C.PrimitiveOp(op="sandbox.shell", modality="code", arguments={"network": "scoped"})
    dp = svc.check_primitive(p, a); print("prim run:", dp.verdict, dp.reasons)
    p = C.PrimitiveOp(op="net.connect", modality="code", arguments={"host": "pypi.org", "port": 443, "ip": "", "private": False, "url": "tcp://pypi.org:443", "from": "sandbox.shell"})
    dd = svc.check_primitive(p, a); print("net.connect:", dd.verdict, dd.reasons)
