import sys, json, time, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,'/workspace/agentrs-wt-clr/research/continual_learning/src')
from slotmem import SlotMemLearner
from tracker import Tracked
from exp_general import make_stream
from clr.core import run_stream, RunConfig, BOUNDARIES
from clr.metrics import summarize
stream = sys.argv[1]; T = int(sys.argv[2])
st, held = make_stream(stream, 100, T)
cls = st.kind == 'classification'
base = dict(n_sub=64, heads=4, k=8, tau=0.1, lam=1e-2, refit_sweeps=2, verify_tol=0.0) if cls else dict(n_sub=128, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2, verify_tol=0.25)
for name, over in [('sig_b4', dict(gate='sig', protect_budget=4)),
                   ('sigwm0.5_se5_b4', dict(gate='sigwm', wm_theta=0.5, seal_every=5, protect_budget=4)),
                   ('sigwm0.3_se5_b4', dict(gate='sigwm', wm_theta=0.3, seal_every=5, protect_budget=4)),
                   ('sigwm0.5_se2_b4', dict(gate='sigwm', wm_theta=0.5, seal_every=2, protect_budget=4))]:
    t0=time.time()
    L = SlotMemLearner(st.in_dim, st.out_dim, classification=cls, mode='bitwise', grow=True, rho_seal=0.5, max_banks=64, seed=100, protect_policy='verified', **{**base, **over})
    tr = Tracked(L)
    r = run_stream(tr, st, BOUNDARIES, RunConfig(eval_every=len(st.tasks), curve_points=1, seed=100), on_row=lambda t,row: tr.check(t))
    s = summarize(r)
    cert = float(np.mean([L.certified(t.x_test).mean() for t in st.tasks]))
    ho = float(np.mean([t.score(L.predict(t.x_test)) for t in held])) if held else None
    print(json.dumps({'name':name,'acc_final':round(s['acc_final'],4),'learning_acc':round(s['learning_acc'],4),'forgetting_mean':round(s['forgetting_mean'],4),'heldout':ho,'banks':len(L.banks),'cert':cert,'bit':tr.log[-1].get('frac_bit_identical'),'bytes_sparse':L.resources()['persistent_bytes_sparse'],'wall':round(time.time()-t0,1)}), flush=True)
