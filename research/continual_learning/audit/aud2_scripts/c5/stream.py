import time, itertools, numpy as np, collections
from crucible.research import tasks as T, envs as E
from crucible.research.learners import make
from crucible.research.learner import EnvSpec
fams = T.families_by(seats=1)
print('single-seat families', len(fams), 'train', T.families_by(split='train'), )
c0=time.process_time()
stream = T.train_stream(fams, start=0, shuffle_seed=0)
tasks = list(itertools.islice(stream, 100))
c_make=time.process_time()-c0
lr = make('probe_exploit', EnvSpec(), seed=0)
env = E.MechVecEnv(tasks[:1])
c0=time.process_time(); nets=[]; motifs=collections.Counter(); edges=0
for t in tasks:
    env.reset(which=[0], tasks=[t]); lr.reset_context(1)
    obs=env._obs.copy()
    while not env.done.all():
        obs,_,_,_ = env.step(lr.act(obs, explore=False))
    nets.append(env.drain()[0]['net_cents'])
    tr = t.sim(money=False).engine.truth(); motifs.update(tr.get('motifs',[])); edges += len(tr.get('edges',[]))
c_ep=time.process_time()-c0
print(f"100 tasks: make_cpu_s={c_make:.2f} run+truth_cpu_s={c_ep:.2f} families={collections.Counter(t.family for t in tasks).most_common(3)}...")
print('distinct lever-name sets', len({tuple(lv.name for lv in t.sim(money=False).engine.levers(0)) for t in tasks}))
print('motif counts over 100 truth() graphs', dict(motifs.most_common(12)), 'mean edges', edges/100)
