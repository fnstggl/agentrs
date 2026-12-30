"""Exact conditional practice gains at the question choices already recorded."""
import base64
from fractions import Fraction
import json
import lzma
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .question_replay import (conditioned,digest,identity,initial,initialize,
                                   measure,records,sample,support)
else:
    from question_replay import (conditioned,digest,identity,initial,initialize,
                                 measure,records,sample,support)

ARMS = ('credit','plan','zero','early','blind','entropy','shifted')


def agreements(values, key):
    """Sum of the largest total goal matches in each equal-answer cell."""
    _,cell = np.unique(key,return_inverse=True)
    cell = cell.ravel()
    labels = values.astype(np.int64) + 49*np.arange(values.shape[1])
    locations = labels + (49*values.shape[1])*cell[:,None]
    freq = np.bincount(locations.ravel())
    score = freq[locations].sum(axis=1)
    high = np.zeros(int(cell.max())+1,dtype=np.int64)
    np.maximum.at(high,cell,score)
    return int(high.sum())


def gains(q,y):
    assert q.shape[0]==len(y)>0 and y.shape[1]==16
    assert np.all(q[:,0]==0)
    scores = []
    for anchor in (np.zeros(len(q),np.int16),33*q[:,1]):
        base = agreements(y,anchor)
        scores.append([agreements(y,anchor+col)-base for col in q[:,2:].T])
    return np.array(scores,dtype=np.int64).T


def challenge(root,h):
    files = {Path(name).name:sig for sig,name in
             (line.split() for line in (root/'course.sha256').read_text().splitlines())}
    for stem in ('lessons','challenge'):
        name = f'{stem}-{h}.xz.b64'
        encoded = (root/name).read_bytes()
        assert digest(encoded)==files[name]
    data = json.loads(lzma.decompress(base64.b64decode(encoded.strip(),validate=True)))
    _,logs = records(root,h)
    assert data['h']==h and len(data['rows'])==100
    assert data['weights']==dict(zero=logs[0]['initial'][0],early=logs[0]['digests'][0],
            credit=logs[1]['digests'][0],shifted=logs[1]['digests'][1],blind=logs[1]['digests'][2])
    return data,logs


def local_models(root,h,data,logs):
    """Optional replay using the original local state. No updates or reselection."""
    import io
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = dict(zero=initialize(h)[0])
    for note,names in zip(logs,(('early',),('credit','shifted','blind'))):
        raw = (root/'.cache'/f"criterion-{h}-{note['stop']}.pt").read_bytes()
        assert digest(raw)==note['state']
        saved = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        for name,(state,_) in zip(names,saved):
            model = initialize(h)[0]
            model.load_state_dict(state)
            models[name] = model
    assert {k:identity(m) for k,m in models.items()}==data['weights']
    def predict(x):
        features = torch.from_numpy(x.copy())
        hidden = features.clone()
        hidden[:,12:] = 0
        with torch.no_grad():
            return {k:(m.net(hidden if k=='blind' else features)/5).numpy()
                    for k,m in models.items()}
    return predict


def evaluate(h,j,record,predict):
    example,log,detail = sample(h,j,True)
    assert log==record['log']
    x,observed = example[:,:45],example[:,45:47]
    assert digest(observed)==record['targets']
    assert observed.mean(0).tolist()==record['average']
    assert observed.max(0).tolist()==record['best']
    a,b,_,goals,_,words,anchor,*_ = detail
    stored = record['results']
    assert set(stored)==set(ARMS)
    pred = dict(plan=x[:,[18,32]]-x[:,[25,39]],entropy=x[:,[12,12]])
    if predict:
        pred.update(predict(x))
    for name,v in pred.items():
        assert digest(v)==stored[name]['forecast'],(h,j,name,'forecast')
        assert v.argmax(0).tolist()==stored[name]['pick']
        assert np.array_equal(((v-observed)**2).mean(0),stored[name]['mse']), (h,j,name,'mse')
    picks = np.array([stored[k]['pick'] for k in ARMS])
    assert picks.dtype.kind in 'iu' and picks.shape==(7,2) and 0<=picks.min()<=picks.max()<48
    original = np.array([stored[k]['gain'] for k in ARMS])
    assert np.array_equal(original,observed[picks,[0,1]])
    chosen,index = np.unique(picks,return_inverse=True)
    index = index.reshape(picks.shape)
    # Check sampled credit by explicit integer counts on the same chosen offers.
    prior_q = a[:,np.r_[0,1,chosen+2]]
    old = gains(prior_q,b)[index,[0,1]]
    assert np.array_equal(old/(16*128),original)

    opening,replies = initial(np.random.default_rng([741183,h,j]))
    assert digest(opening,replies)==log['opening']
    ids,mode = conditioned(opening,replies)
    n = len(ids)
    assert n==log['compatible']
    worlds = support()[:,ids]
    design = np.vstack([np.full(32,192),anchor,words[chosen]])
    q = measure(worlds,mode,design)
    y = measure(worlds,mode,goals)
    fresh = gains(q,y)[index,[0,1]]
    return [picks.tolist(),n,old.tolist(),fresh.tolist()]


def rounded(x):
    return round(float(x),12)


def mean(v):
    return sum(v)/len(v)


def compare(rows):
    names = {'sample':2,'full':3}
    stats = {}
    diff = {}
    for label,at in names.items():
        def gain(r,k,d):
            return Fraction(r[at][k][d],16*(128 if at==2 else r[1]))
        stats[label] = {arm:[rounded(mean([gain(r,k,d) for r in rows])) for d in range(2)]
                          for k,arm in enumerate(ARMS)}
        gaps = [[gain(r,0,d)-gain(r,1,d) for d in range(2)] for r in rows]
        stats[label+'_signs'] = [[sum(t>0 for t in v),sum(t==0 for t in v),sum(t<0 for t in v)]
                                 for v in zip(*gaps)]
        diff[label] = [mean(v) for v in zip(*gaps)]
        stats[label+'_gap'] = list(map(rounded,diff[label]))
    stats['sample_minus_full_gap'] = [rounded(x-y) for x,y in zip(diff['sample'],diff['full'])]
    stats['same_pick'] = [sum(r[0][0][d]==r[0][1][d] for r in rows) for d in range(2)]
    return stats


def run(root,local=False,ledger=None):
    histories = []
    all_rows = []
    for h in range(8):
        data,logs = challenge(root,h)
        predict = local_models(root,h,data,logs) if local else None
        rows = [evaluate(h,j,record,predict) for j,record in enumerate(data['rows'],1000)]
        stamp = digest(json.dumps(rows,separators=(',',':')).encode())
        if ledger is not None:
            ledger.append(rows)
        histories.append(dict(h=h,rows=stamp,**compare(rows)))
        all_rows.extend(rows)
        print(h,histories[-1]['full_gap'],file=sys.stderr,flush=True)
    total = compare(all_rows)
    return dict(order=['immediate','companion'],arms=list(ARMS),histories=histories,mean=total,
                lessons=len(all_rows),atoms=sum(r[1] for r in all_rows),
                selected=sum(len(set(sum(r[0],[]))) for r in all_rows),
                projected_offers=sum(r[1]*len(set(sum(r[0],[]))) for r in all_rows))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    root = Path(__file__).resolve().parent
    if root.name=='review':
        root=root.parent
    args = [v for v in sys.argv[1:] if v not in ('--local','--rows')]
    if args:
        root=Path(args[0])
    ledger = [] if '--rows' in sys.argv else None
    result = run(root,'--local' in sys.argv,ledger)
    if ledger is not None:
        checked = json.loads(Path(__file__).with_name('full_reward.json').read_bytes())
        assert result==checked
        raw = json.dumps(ledger,separators=(',',':')).encode()
        print(base64.b64encode(lzma.compress(raw)).decode())
    else:
        print(json.dumps(result,sort_keys=True,separators=(',',':')))
