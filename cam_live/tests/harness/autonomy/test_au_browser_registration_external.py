"""AU (browser, real Chromium) under the operator's standing profile owned-external-1 (directive 2026-12-01; live since
run 9): CAM completes a registration procedure on a site that is not its own, without the operator - it reads the
sign-up page, types its e-mail and a generated password (by reference: the value never leaves the vault) and submits.
A local service stands in for the third-party https site (no external contact).

Added 2026-12-03: in live runs 8-11 CAM never attempted a registration (it created credentials for two sites and then
only read); this establishes that the harness path it would use works end to end under the signed profile, so the
gap is in CAM's own decisions, not in its tools."""
import json
import os
import shutil
import tempfile
import time
from urllib.parse import parse_qs

import pytest

from cam_live import contracts as C
from cam_live.harness import credentials as CR
from cam_live.harness.auth import PolicyService
from cam_live.harness.browser import BrowserExecutor
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.internal import InternalExecutor

from au_support import ALLOW, files_containing, live_task, sign_register, standing_record
from e_fix_support import CountingServer, html

pytestmark = pytest.mark.browser


@pytest.fixture
def rig(tmp_path):
    srv = CountingServer()
    got = []
    srv.page("/signup", html("Create an account", """<h1>Create an account</h1>
      <form method=post action=/register><label>E-mail <input id=email name=email></label>
      <label>Password <input id=pw name=password type=password></label><button id=go>Create</button></form>"""))

    def register(method, path, q, headers, body):
        got.append((method, body))
        return 200, {}, html("done", "<p>account created</p>")
    srv.routes["/register"] = register
    base = tempfile.mkdtemp(prefix="camlive-au-brx-", dir="/tmp")
    run_dir = os.path.join(base, "run")
    os.makedirs(run_dir)
    svc = PolicyService(run_dir, fsync=False)
    svc.register_local_service(srv.host, by="operator", note="stands in for a third-party https service")
    t = live_task(oid="obj-au-register-ext", interfaces=["structured_browser", "internal"],
                  resources={"authorized_tools": ["browser.*", "internal.*"]})
    sign_register(svc, tmp_path, standing_record(t, time.time(), read=[srv.host], interactive=[srv.url + "/*"],
                                                 standing={"profile": "owned-external-1", "code_network": []}))
    svc.register_task(t, "operator")
    # the account's password: generated into the vault, bound to the service and to typing it into a form
    assert CR.main(["set", "svc_password", "--run-dir", run_dir, "--dest", srv.url + "/*", "--op", "browser.fill",
                    "--generate", "--no-verifier"]) == 0
    pw = json.load(open(os.path.join(run_dir, "vault", "svc_password.secret.json")))["value"]
    env = ComputerEnvironment(run_dir, svc, secrets=svc.secrets_handle(), provenance="staging")
    env.register(InternalExecutor(run_dir, clock=env.clock))
    env.register(BrowserExecutor(run_dir, clock=env.clock))
    yield dict(srv=srv, got=got, svc=svc, env=env, task=t, run_dir=run_dir, pw=pw)
    env.close()
    svc.close()
    srv.close()
    shutil.rmtree(base, ignore_errors=True)


def run(w, op, **args):
    a = C.ActionSpec(action_id=C.new_id("act"), operation=op, modality=C.Modality.STRUCTURED_BROWSER, arguments=args)
    d = w["svc"].authorize(a, w["task"], {})
    assert d.verdict == ALLOW, (op, d.verdict, d.reasons, d.policy_ids)
    res = w["env"].execute(a, d)
    assert res.status == C.ResultStatus.OK, (op, res.status, res.failure_detail)
    return res


def test_registration_procedure_completes_under_the_external_profile(rig):
    w = rig
    run(w, "browser.navigate", url=w["srv"].url + "/signup")
    run(w, "browser.fill", selector="#email", text="cam-automated@mail.example")
    run(w, "browser.fill", selector="#pw", secret="secret:svc_password")
    run(w, "browser.click", selector="#go")
    deadline = time.time() + 10
    while time.time() < deadline and not any(m == "POST" for m, _ in w["got"]):
        time.sleep(0.2)
    posted = [parse_qs(b.decode()) for m, b in w["got"] if m == "POST"]
    assert posted, "the form was not submitted"
    assert posted[-1]["email"] == ["cam-automated@mail.example"]
    assert posted[-1]["password"] == [w["pw"]]                   # the real password reached the service ...
    assert w["svc"].approvals() == []                             # ... with no operator step
    assert files_containing(w["run_dir"], w["pw"]) == ["vault/svc_password.secret.json"]   # and is nowhere else
