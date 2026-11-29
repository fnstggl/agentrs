import sys, tempfile, json
sys.path.insert(0,'cam_live/src'); sys.path.insert(0,'cam_live/tests/harness/env')
from conftest import *
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.browser import BrowserExecutor
class Br:
    VALUE="vault-value-5d41402abc4b"
    def get(self, name): return self.VALUE
    def scrub(self, t): return t.replace(self.VALUE, "[secret]")
d=tempfile.mkdtemp(); pol=GrantPolicy(); env=ComputerEnvironment(d,pol,secrets=Br()); ex=BrowserExecutor(d); env.register(ex)
dr=Driver(env,pol,TaskSpec("o","x"))
with StagingSites() as s:
    dr.ok("browser.navigate", url=s.urls["structured"]+"/login")
    ex.screen()._run(lambda p: p.evaluate("() => { const i = document.getElementById('handle'); i.type = 'password'; i.setAttribute('aria-label', 'Passphrase'); }"))
    res = dr.do("browser.fill", role="textbox", name="Passphrase", secret="portal")
    print(res.status, res.failure_detail)
    seen = dr.inspect()
    for label, blob in (("res", res.to_dict()), ("seen", seen.to_dict())):
        def walk(o, path=""):
            if isinstance(o, dict):
                for k,v in o.items(): walk(v, path+"."+str(k))
            elif isinstance(o, list):
                for i,v in enumerate(o): walk(v, path+f"[{i}]")
            elif isinstance(o, str) and Br.VALUE in o: print(label, path, o[:200])
        walk(blob)
env.close()
