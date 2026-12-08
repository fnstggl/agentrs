import time, sys, numpy as np
from crucible.research import tasks as T, envs as E
from crucible.mechanisms import MECH_FAMILIES
from crucible.research.learner import EnvSpec
fams = [n for n,f in sorted(MECH_FAMILIES.items()) if f.seats==1] if len(sys.argv)<2 else sys.argv[1].split(',')
T._ensure()
fams = [n for n,f in sorted(MECH_FAMILIES.items()) if f.seats==1] if len(sys.argv)<2 else sys.argv[1].split(',')
for fam in fams:
    c0=time.process_time(); w0=time.perf_counter()
    t = T.make_task(fam, 7, validate=False)
    c_make=time.process_time()-c0
    env = E.MechVecEnv([t])
    rng=np.random.default_rng(0)
    c0=time.process_time()
    obs=env.reset()
    steps=0
    while not env.done.all():
        obs,r,d,_=env.step(rng.uniform(-1,1,(1,env.spec.max_levers))); steps+=1
    c_ep=time.process_time()-c0
    rec=env.drain()[0]
    # determinism: same task, same actions
    env2=E.MechVecEnv([T.make_task(fam,7,validate=False)]); rng=np.random.default_rng(0); env2.reset()
    while not env2.done.all(): env2.step(rng.uniform(-1,1,(1,env2.spec.max_levers)))
    rec2=env2.drain()[0]
    nl=int(env._lmask[0].sum()); ng=int(env._gmask[0].sum())
    print(f"{fam:18s} horizon={t.horizon:4d} levers={nl:2d} gauges={ng:2d} make_cpu_s={c_make:.3f} ep_cpu_s={c_ep:.3f} per_tick_ms={1000*c_ep/max(1,steps):.2f} net={rec['net_cents']:.0f} det={rec['net_cents']==rec2['net_cents']}")
