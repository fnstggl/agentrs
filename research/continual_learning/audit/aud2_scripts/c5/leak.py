import json, sys, time
from crucible.research import tasks as T
from crucible.experience.tier1 import MechExperienceEnv
from crucible.mechanisms.base import make_mechanism, build_engine
T._ensure()
t0=time.process_time()
task = T.make_task("scm_regime", 123, validate=False)
env = MechExperienceEnv(task, reward_mode="observation_only", tick_s=3600)
print('construct_cpu_s', round(time.process_time()-t0,3))
o = env.observe("p:agent")
d = o if isinstance(o, dict) else (o.to_dict() if hasattr(o,"to_dict") else vars(o))
s = json.dumps(d, default=str)
print('task id in observation:', task.id in s)
for e in (d.get('events') or []):
    print('event', e['type'], json.dumps(e['payload'])[:200])
print('text', d.get('text'))
print('objective', d.get('objective'))
# can a learner in-process rebuild hidden truth from the leaked id?
fam, seed = task.id.split(':')
m = make_mechanism(fam, int(seed))
eng = build_engine(m)
print('rebuilt config identical to env engine config:', m['config'] == env.sims.engine.config)
tr = eng.truth()
print('truth regimes:', tr.get('regimes'), 'n_edges', len(tr.get('edges',[])))
# tools a learner sees
print('tools', [t['name'] for t in env.tools('p:agent')])
r = env.execute('p:agent', {'tool':'rig.spec','args':{'rig':'r1'}})
print('rig.spec result keys', list((r.get('result') or {}).keys()) if r.get('ok') else r)
print(json.dumps(r.get('result'))[:600])
