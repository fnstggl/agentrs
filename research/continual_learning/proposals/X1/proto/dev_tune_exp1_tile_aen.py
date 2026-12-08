import sys, time, numpy as np
sys.path.insert(0, '/workspace/agentrs-wt-clr/research/continual_learning/proposals/X1/proto')
from aen import AEN, TilingFamily, joint_ridge_reference
from streams import stream_lowdim
from common import run_stream, metrics
S = stream_lowdim(100)
tasks=S['tasks']; d=S['d']
yvar=np.var(np.concatenate([t['ytr'] for t in tasks]))
print('yvar',yvar)
for widths in [[0.5,0.25,0.125],[0.5,0.25,0.125,0.0625]]:
  for lam in [0.3,1.0,3.0]:
    fam=TilingFamily('base', np.eye(d), np.zeros(d), np.ones(d), widths, 4, seed=1)
    m=AEN([fam], lam=lam)
    R,dt=run_stream(m, tasks, eval_every=10)
    print(widths, lam, {k:round(v,4) for k,v in metrics(R,yvar).items() if v is not None}, m.memory(), m.last_solve_info, round(dt,1))
