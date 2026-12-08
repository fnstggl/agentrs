"""Supplement to R2-ROUTE_on_H3_duality.py: per-task just-trained accuracy and protected rank of the exact closed-form
admissible head update (lam = 1) on H3's class-incremental stream, seed 0, 40 tasks, 10 and 2 probes per task."""
import importlib.util
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
spec = importlib.util.spec_from_file_location('d', os.path.join(HERE, 'R2-ROUTE_on_H3_duality.py'))
d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
from clr import streams as S  # noqa: E402
from clr.analytic import FeatureMap  # noqa: E402

for n_probe in (10, 2):
    st = S.gaussian_class_incremental(100, 2, 32, seed=0); tasks = st.tasks[:40]
    body = FeatureMap("relu", 32, 256, seed=1, scale=1.0, bias=True); dd = body.dim; C = 200
    rng = np.random.default_rng(3); W = np.zeros((C, dd)); Q = np.zeros((dd, 0)); jt = []; ranks = []
    for t, task in enumerate(tasks):
        H = body(task.x_train); Y = np.eye(C)[task.y_train]
        Rm = H - (H @ Q) @ Q.T; E = Y - H @ W.T
        W = W + (np.linalg.solve(Rm @ Rm.T + 1.0 * np.eye(len(H)), E)).T @ Rm
        jt.append(float((np.argmax(body(task.x_test) @ W.T, 1) == task.y_test).mean()))
        Xu = np.unique(task.x_train, axis=0)
        Q = d.basis_add(Q, body(Xu[rng.choice(len(Xu), min(n_probe, len(Xu)), replace=False)])); ranks.append(Q.shape[1])
    print('n_probe', n_probe, 'just-trained per task', np.round(jt, 2).tolist())
    print('   rank after task', ranks)
