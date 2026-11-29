"""EU D-EU-1: the binary fast layer on top of a held-out head, in the order the records occurred, with the real
FastBeliefState and the Predictor's combination rule: head alone / + fast without offset (before EU) / + fast with the
head's logit as offset (predict.fast_binary_offset). Head = the consequence head's held-out p(ok) (rotate_v1.json,
seed 0, trained on the other two live runs); phi = one shared feature (the collinear phi measured in attempt 4) and,
as a second case, a one-hot of the operation (discriminative phi)."""
import json, math, pickle, sys
import torch
sys.path.insert(0, 'scripts')
from eu_common import auc, brier, nll_bin
from cam_live.contracts import OutcomeKind
from cam_live.nn.fast import FastBeliefState, FastPrior

R = [r for r in json.load(open('out/rotate_v1.json')) if r['arm'] == 'ro_kd_lin' and r['seed'] == 0]
out = {}
lg = lambda p: math.log(min(max(p, 1e-6), 1 - 1e-6) / (1 - min(max(p, 1e-6), 1 - 1e-6)))
for r in R:
    T = r['test']
    rows = [x for x in pickle.load(open(f'ds/{T}.pkl', 'rb'))['rows'] if x['status'] != 'needs_approval']
    ops = sorted({x['chosen']['operation'] for x in rows})
    res = {}
    for phi_mode in ('shared', 'operation'):
        for mode in ('head', 'no_offset', 'offset'):
            fs = FastBeliefState(FastPrior(128), forgetting=0.999)
            ref = fs.clone(); ref.reset()
            pairs = []
            for x in rows:
                phi = torch.zeros(128, dtype=torch.float64)
                if phi_mode == 'shared':
                    phi[-1] = 1.0
                else:
                    phi[ops.index(x['chosen']['operation']) % 127] = 1.0
                h = lg(r['pred'][x['exp_id']]['ok'])
                y = 1.0 if x['status'] == 'ok' else 0.0
                lin = float(fs.linear(phi, OutcomeKind.BINARY)[0])
                shift = 0.0 if mode == 'head' else (lin if mode == 'offset' else lin - float(ref.linear(phi, OutcomeKind.BINARY)[0]))
                pairs.append((1 / (1 + math.exp(-(h + shift))), int(y)))
                if mode == 'no_offset':
                    fs.update(phi, y, OutcomeKind.BINARY)
                elif mode == 'offset':
                    fs.update(phi, y, OutcomeKind.BINARY, offset=h)
            res[f'{phi_mode}:{mode}'] = {'auc': auc(pairs), 'brier': brier(pairs), 'nll': nll_bin(pairs),
                                         'mean_p': sum(p for p, _ in pairs) / len(pairs)}
    res['base_rate'] = sum(1 for x in rows if x['status'] == 'ok') / len(rows)
    out[T] = res
    print(T, json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 3)) for k, v in res.items()}))
json.dump(out, open('out/offset.json', 'w'), indent=1)
