"""Check aggregate-fit joint commitments, bank choices, D01 links and hindsight support."""
import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path
import json
import numpy as np
if __package__:
    from . import read_rival as rr
    from .read_samples import BUYERS
    from .read_tapes import archive,check,eligible,goals,tally,sha,verify,weights
else:
    import read_rival as rr
    from read_samples import BUYERS
    from read_tapes import archive,check,eligible,goals,tally,sha,verify,weights

METHODS=('first','mean','medoid','ratio','zero','swap','learned','identity')


def pages():
    g=np.random.default_rng(773182)
    masks=[int((1<<g.choice(8,int(g.integers(2,5)),replace=False)).sum()) for _ in range(288)]
    return np.r_[np.asarray(masks).reshape(48,6),g.integers(1,256,(48,6))]


def objective(counts):
    # Collapse the empirical distribution of a bin to a histogram over 0..6.
    n=counts.shape[1]
    raw=counts.transpose(1,0,2).reshape(n,-1).astype('i8')
    d=raw.shape[1]
    freq=np.bincount((raw+7*np.arange(d)).ravel(),minlength=7*d).reshape(d,7)
    differences=np.abs(np.arange(7)[:,None]-np.arange(7))
    dist=freq@differences
    medoid=dist[np.arange(d),raw].sum(axis=1)
    mean=np.abs(raw*n-raw.sum(0)).sum(axis=1)
    return {'first':np.zeros(n,int),'mean':mean,'medoid':medoid}


def acquire(path):
    rows=json.loads(gzip.decompress(path.read_bytes()))
    cache={}
    for r in rows:
        key=tuple(r[z] for z in ('b','g','k','n'))
        data=bytes.fromhex(r['bank'])
        check(key not in cache and sha(data)==r['sha'])
        cache[key]=np.frombuffer(data,dtype='<u2').reshape(1024,6)
    return cache


def audit(cache,root,b):
    result=Counter()
    cells=defaultdict(Counter)
    seals=[]
    roster={m+s for m in METHODS for s in ('','-cold')}
    synth=pages()
    sources=('buy','joint','grade-joint','proposal')
    for t,f,g,parent in zip(*(archive(root,k+'-'+b) for k in sources)):
        check(t['sha']==f['sha']==g['sha']==parent['sha'])
        check(set(f['arms'])==roster and f['audit']=='learned')
        verify(b,t)
        mode,y=rr.registered(t)
        spec,h=weights(t['g'],t['k'])
        check(mode==spec[0] and h==t['y'][0].index(6))
        x=goals(t['g'])
        gold=tally(spec,x)[:,-1]
        for n,suffix in ((16,''),(32,'-cold')):
            v={m:f['arms'][m+suffix] for m in METHODS}
            logs={m:z['work'] for m,z in v.items()}
            l=logs['learned']
            for k,r in logs.items():
                check(r['common']==l['common'])
                if k!='identity':
                    check(r['generator']==l['generator'])
                eligible(r['generator'],r['selection'])
                bill=v[k]['cost']
                for stamp in ('cpu','wall'):
                    check(bill[stamp]>=r['generator'][stamp]+r['selection'][stamp])
                check(bill['kib']>=max(r['generator']['kib'],r['selection']['kib']))
                check(v[k]['spec'][0]==mode)
            check(v['identity']['raw']==v['learned']['raw'])
            check(all(logs['identity'][z]==a for z,a in l.items() if z not in ('generator','selection')))
            result['releases']+=len(v)
            key=(b,t['g'],t['k'],n)
            prev=parent['arms']['learned'+suffix]
            check(l['common']==prev['work']['common'])
            if l['common']:
                check(key not in cache and all(z['raw']==prev['raw'] for z in v.values()))
                result['bypass']+=1
                continue
            bank=cache.pop(key)
            check(sha(bank.tobytes())==l['bank'])
            paid=rr.unpack(rr.histogram(t['x'][:n],mode,bank))
            hits=np.minimum(paid,y[:n,None,:]).sum((0,2))
            check(np.all(hits==6*n))
            check(l['peak']==6*n and l['exact']==1024)
            check(sha(hits.astype('<u2').tobytes())==l['paid'])
            check(l['distinct']==len(np.unique(bank,axis=0)))
            pred=rr.unpack(rr.histogram(synth,mode,bank))
            check(sha(pred.tobytes())==l['synthetic'])
            losses=objective(pred)
            for m,r in logs.items():
                check(all(l[z]==r[z] for z in ('work','bank','paid','peak','exact','distinct','synthetic','exhausted')))
                j=r['choice']
                check(0<=j<1024 and v[m]['spec']==[mode,rr.P[bank[j]].tolist()])
                if m in losses:
                    check(sha(losses[m].astype('<i8').tobytes())==r['loss'])
                    check(j==int(np.argmin(losses[m])) and int(losses[m][j])==r['best'])
                else:
                    base=parent['arms'][m+suffix]['work']
                    check(r['estimate']==base['estimate'] and r['tape']==base['quantiles'])
                    check(all(z==base[k] for k,z in r['correction'].items()))
            # All 1,024 candidates are exact on calibration and all fitting observations.
            # A singleton in row zero forces the unique head h at the contemporaneous deadline.
            unique,index=np.unique(bank,axis=0,return_inverse=True)
            field=rr.unpack(rr.histogram(x,mode,unique))
            hits=np.minimum(field,gold[:,None,:]).sum((0,2))[index.ravel()]
            for m,r in logs.items():
                actual=g['arms'][m+suffix][str(n)]
                check(hits[r['choice']]==sum(actual['strata']) and actual['head']==h)
            seals.append(sha(hits.astype('<u2').tobytes()))
            cell=cells[f"{t['k']} {n}"]
            cell['perfect_bank']+=int(hits.max()==1536)
            cell['peak']+=int(hits.max())
            cell['worst']+=int(hits.min())
            for m in METHODS[:-1]:
                cell[m]+=int(hits[logs[m]['choice']])
            result['complete' if l['exhausted'] else 'chain']+=1
            result['draws']+=len(bank)
            result['distinct']+=len(unique)
    return dict(totals=dict(result),cells={k:dict(w) for k,w in sorted(cells.items())},seal=sha(seals))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    opts=p.parse_args()
    cache=acquire(opts.bank)
    results={b:audit(cache,opts.root,b) for b in BUYERS}
    check(not cache)
    print(json.dumps(results,indent=2,sort_keys=True))
