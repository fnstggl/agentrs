import sys, time
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.contracts import *
cfg = CamLiveConfig.debug()
t=time.time(); m = build_model(cfg); print("build", time.time()-t)
c = m.count_parameters(); print({k:v for k,v in c.items() if k not in ("by_group",)})
items = [ExperienceItem(kind=ItemKind.OBSERVATION, text="page loaded ok", ts=100.0, quantities=[Quantity("visits", 100.0), Quantity("signups", 3.0)]),
         ExperienceItem(kind=ItemKind.ACTION, text="click button", ts=160.0),
         ExperienceItem(kind=ItemKind.OUTCOME, text="members", ts=4000.0, quantities=[Quantity("members", -1.0)])]
tb = m.tokenize([items, items[:2]])
print(tb.x.shape, tb.x.dtype, tb.values[0,0], tb.pad_mask)
out = m.core_forward(tb)
print(out.h.shape, out.b.shape, out.state.slots.shape, out.state.last_time, out.aux)
acts = [[ActionSpec("a1","browser.click", arguments={"ref": 3}), ActionSpec("a2","wait")],[ActionSpec("a3","lab.probe")]]
e_a, am = m.encode_actions(acts); e_g = m.encode_goals(["reach 30","other"])
qs = [[OutcomeQuery("q1","members", kind="count", horizon_s=86400.0)],[OutcomeQuery("q2","x"), OutcomeQuery("q3","y", kind="binary")]]
e_q, qm, kid, hz = m.encode_queries(qs)
z = m.decision_latent(out.b, e_a, e_g); phi = m.features(z, e_q)
print(e_a.shape, am, e_g.shape, e_q.shape, z.shape, phi.shape, phi.norm(dim=-1)[0,0], phi[0,0,0,-1])
print(m.generate(["hello world"], max_new_tokens=5, seed=1), m.generate(["hello world"], latent=out.b[:1], max_new_tokens=5, seed=1))
lp = m.generation_logprob(["hello world", "a b"], ["foo bar", "baz"], latent=out.b)
print(lp)
lp.sum().backward()
print(m.grad_norms())
print(m.group_hashes())
st = m.trainable_state(); print(len(st), sum(v.numel() for v in st.values()))
print(m.load_trainable_state(st))
print(m.arch_signature()["backbone"])
fs = m.new_fast_state()
print(fs.predict(phi[0,0,0], "count"), fs.update(phi[0,0,0].detach(), 3.0, "count"), fs.predict(phi[0,0,0], "count"))
