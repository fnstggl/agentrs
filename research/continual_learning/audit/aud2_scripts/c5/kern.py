import time, numpy as np, crucible
from crucible.research import tasks as T, envs as E
from crucible.research.bridge import KernelMechEnv
crucible.load_all_modules()
T._ensure()
for fam in ("scm_additive","abm_utility","tech_pipeline"):
    t=T.make_task(fam, 11, validate=False)
    acts=[np.random.default_rng(5).uniform(-1,1,(1,12)) for _ in range(t.horizon)]
    v=E.MechVecEnv([t]); o1=[v.reset()]; r1=[]
    for a in acts:
        o,r,d,_=v.step(a); o1.append(o); r1.append(r[0])
    c0=time.process_time()
    k=KernelMechEnv(t); o2=[k.reset()]; r2=[]
    for a in acts:
        out=k.step(a); o2.append(out[0]); r2.append(out[1][0] if np.ndim(out[1]) else out[1])
    ck=time.process_time()-c0
    same_obs=all(np.array_equal(np.asarray(x).reshape(-1),np.asarray(y).reshape(-1)) for x,y in zip(o1,o2))
    print(f"{fam}: kernel episode cpu_s={ck:.2f} ticks={t.horizon} obs_identical={same_obs} reward_identical={np.allclose(r1,r2)} net_sim={v.drain()[0]['net_cents']:.0f}")
