import sys, tempfile, json
sys.path.insert(0, '/workspace/camlive/cam_live/src'); sys.path.insert(0, '/workspace/camlive/cam_live/tests/harness/skills')
from support import *
from cam_live.harness.http_api import HttpApiExecutor
from cam_live.harness.skills import *
from cam_live.contracts import *
app = NotesApp(); srv = AppServer(app); U = srv.url
pol = ScopedPolicy(); ctx = make_ctx(pol)
http = HttpApiExecutor()
def run(a):
    r = http.execute(a, ctx); return r
def episode(title, body):
    b = run(act("http.get", {"url": U + "/api/items"}))
    a1 = act("http.request", {"method": "POST", "url": U + "/api/items", "json": {"title": title, "body": body}})
    r1 = run(a1)
    iid = r1.observations[0].data["json"]["id"]
    a2 = act("http.request", {"method": "POST", "url": f"{U}/api/items/{iid}/publish"})
    r2 = run(a2)
    af = run(act("http.get", {"url": U + "/api/items"}))
    return Trace.from_pairs([(a1, r1), (a2, r2)], inputs={}, before=b.observations, after=af.observations)
t1 = episode("alpha note", "first body"); t2 = episode("beta memo", "second text")
lib = SkillLibrary(tempfile.mkdtemp(), WallClock())
ex = SkillExecutor(lib, [http])
probe = act("http.get", {"url": U + "/api/items"})
sk = ex.inducer.induce([t1, t2], probe=probe)
print(json.dumps([s.arguments for s in sk.steps], indent=1))
print(json.dumps(sk.arg_schema)); 
for c in sk.preconditions: print("PRE", c.kind, c.spec)
for c in sk.postconditions: print("POST", c.kind, c.spec)
print(sk.required_scopes, sk.expected_cost)
skill, rep = ex.induce_validate_register([t1, t2], ctx, probe=probe)
print(rep["passed"], rep["reason"], [ (r["ok"], r["termination"], r.get("verified")) for r in rep["runs"]])
res = ex.execute(act("skill.run", {"skill_id": skill.skill_id, "arguments": {"title": "gamma thing", "body": "xyz body"}}, modality="skill"), ctx)
print(res.status, res.verified, res.artifacts, len(res.ops), res.observations[0].text, res.observations[0].data.get("postconditions"))
print(app.items[-1])
# single trace
t3 = episode("delta doc", "third words"); t3.inputs = {"title": "delta doc", "body": "third words"}
sk1 = ex.inducer.induce([t3], probe=probe)
print(json.dumps([s.arguments for s in sk1.steps])); print(sk1.arg_schema["required"])
for c in sk1.postconditions: print("POST1", c.kind, c.spec)
srv.close()
