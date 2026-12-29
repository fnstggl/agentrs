"""Read public predictions and paired losses. No fitting or simulator imports."""
import numpy as np
import json
from pathlib import Path

def load():
    return [json.loads(s) for i in range(24) for s in Path(f'polarity_{i}.jsonl').read_text().splitlines()]

def read(rows):
    assert [r['id'] for r in rows] == list(range(9100,9196))
    group = np.array([r['type'] for r in rows])
    ix = [np.flatnonzero(group==i) for i in range(4)]
    assert all(len(a)==24 for a in ix)
    rng=np.random.default_rng(737)
    sample=np.hstack([rng.choice(a,(10000,24)) for a in ix])
    def stats(x):
        assert np.isfinite(x).all()
        lo,hi=np.percentile(x[sample].mean(axis=1),[2.5,97.5])
        return dict(mean=round(float(x.mean()),8),interval=[round(float(v),8) for v in [lo,hi]],
             by_type=[round(float(x[a].mean()),7) for a in ix],wins=int((x>1e-10).sum()),
             losses=int((x< -1e-10).sum()),drop_best=round(float((x.sum()-x.max())/95),7))
    def loss(k,n):
        if isinstance(n,int):
            return np.array([r['arms'][k]['probe'][n] for r in rows])
        return np.array([r['arms'][k][n] for r in rows])
    out={'n':len(rows),'arms':{},'contrasts':{},'probe':{},'odds':{}}
    for k,v in rows[0]['arms'].items():
        out['arms'][k]={n:stats(loss(k,n)) for n in ['16','32'] if n in v}
        out['arms'][k].update({n:sum(int(r['arms'][k][n]) for r in rows) for n in ['tree','site','keep']})
        if 'probe' in v:
            assert np.max(np.abs(loss(k,0)-loss('full',0))) < 1e-10
            out['probe'][k]=dict(acc=stats(np.array([r['acc'][k] for r in rows])),
                           mse=[stats(loss(k,i)) for i in range(3)],
                           gain_over_mixed=[stats(loss('mixed',i)-loss(k,i)) for i in range(3)])
    for a,controls in {
       'ownSelect':'mixedSelect ownBlind fourSelect sixteenSelect earlySelect onceSelect spectralSelect fixedSelect upfrontSelect crossSelect replay restart active',
       'awaySelect':'awayBlind foreignActive spectralReject mixedReject',
       'active':'full upfront earlyActive spectralActive onceActive mixedActive cross replay restart',
       'full':'early single spectral once mixed blank scratch',
       'spectralSelect':'mixedSelect ownBlind',
       'earlySelect':'sixteenSelect','sixteenSelect':'fourSelect'
       }.items():
        for b in controls.split():
            out['contrasts'][a+' vs '+b]={n:stats(loss(b,n)-loss(a,n)) for n in ['16','32'] if b!='restart' or n=='32'}
    for k in ['own','away','fixed','upfront','cross']:
        out['odds'][k]=sum(int(r[k+'Odds']>0) for r in rows)
    out['work']={'seconds_all_arms_sum':sum(r['ms'] for r in rows)/1000,
                 'min_max_active_search_fits':[f(r['work'] for r in rows) for f in [min,max]],
                 'min_max_terms':[f(len(r['rule']) for r in rows) for f in [min,max]]}
    return out

if __name__=='__main__':
    print(json.dumps(read(load()),indent=1,allow_nan=False))
