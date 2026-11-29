"""AUC of saved probe predictions on subsets of the test store: writes, records whose operation ran before."""
import json, pickle, sys
sys.path.insert(0, 'scripts')
from eu_heur import auc, history_features, is_write
res = json.load(open(sys.argv[1]))
d = pickle.load(open('ds/live_223555Z.pkl', 'rb')) if len(sys.argv) < 3 else pickle.load(open(f'ds/{sys.argv[2]}.pkl', 'rb'))
rows = [r for r in d['rows'] if r['status'] != 'needs_approval']
h = history_features(d['rows'])
byid = {r['exp_id']: (r, hh) for r, hh in zip(rows, h)}
for arm in res:
    for ev in arm['history'][-3:]:
        pred = list(ev['eval'].values())[0]['pred']
        W = [(pred[e]['ok'], hh['y']) for e, (r, hh) in byid.items() if hh['write'] and e in pred]
        WH = [(hh['op_last'], hh['y']) for e, (r, hh) in byid.items() if hh['write']]
        WR = [(hh['rule'], hh['y']) for e, (r, hh) in byid.items() if hh['write']]
        print(arm['arm'], ev['epoch'], 'writes n=%d model %.3f op_last %.3f rule %.3f' % (len(W), auc(W), auc(WH), auc(WR)))
