"""Reconcile candidate exports, fresh calibration and aggregate pilot grades."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_reading as r,check_traces as t
else:
    import check_reading as r,check_traces as t

check=t.check
CAPS=('16','frozen','cold')
METHODS=dict(inverse=('base','static','random','spectral','nonlinear','extended','protected'),
             star=('star',))
PAIRS=('inverse-passive','inverse-coverage','inverse-variance','inverse-star','star-coverage','star-star')


def export(m,words):
    raw=r.build(m)
    check(t.sha(raw)==m['sha'] and len(raw)==m['bytes'],'graph bytes')
    computed,c=r.execute(raw,words)
    check(c['nodes']==m['ops'] and c['cells']==m['cells'],'graph size')
    check(computed==r.channels(m,words),'interpreted displacements')
    return computed,c


def case(row,f,g,buyer,names):
    x,y=t.evidence(row,buyer)
    check(set(f['caps'])=={'16','32'} and set(g['caps'])==set(CAPS),'fits')
    check(all(set(p['models'])==set(names) for p in f['caps'].values()) and
          all(set(p)==set(names) for p in g['caps'].values()),'methods')
    paid=t.allowed(row['cost'])
    t.allowed(g['cost'],float('inf'))
    _,goals,target=r.targets(row['g'],row['k'])
    records=[]
    prices=[]
    for n in (16,32):
        part=f['caps'][str(n)]
        check(part['sha']==t.sha([x[:n],y[:n]]),'evidence digest')
        ok=t.allowed(part['cost']) and paid
        for name in names:
            model=part['models'][name]
            values,c=export(model,x+goals)
            prices.append(c)
            for cap in (CAPS[:2] if n==16 else CAPS[2:]):
                score=g['caps'][cap][name]
                ay=y[:16] if cap=='16' else y
                diffs=r.assess(score,model['sha'],values,ay,target)
                check(score['eligible'] is ok and score['credit']==(score['hits'] if ok else 0),
                      'budgeted grade')
                records.append((name,cap,score,*diffs))
    return records,prices


def summarize(group):
    a=np.array([[member[q]['credit'] for q in CAPS] for member in group])
    e=np.array([[member[q]['absolute'] for q in CAPS] for member in group])
    ok=a>=104
    first=np.where(ok[:,0,None],16,np.where(ok[:,1:],32,0))
    return dict(hits=a.sum(0).tolist(),minimum=a.min(0).tolist(),
                solved=ok.sum(0).tolist(),mean_absolute=np.round(e.sum(0)/1024,10).tolist(),
                censored=(first==0).sum(0).tolist(),mean_capped=np.where(first,first,32).mean(0).tolist(),
                first_sha=t.sha(first.tolist()),groups_sha=t.sha(a.tolist()))


def audit(folder,pair):
    arm,buyer=pair.split('-',1)
    rows=t.archive(folder,'tapes',buyer)
    fits=t.archive(folder,arm,buyer)
    scores=t.archive(folder,'grade-'+arm,buyer)
    names=METHODS.get(arm,tuple(fits[0]['caps']['16']['models']))
    tables={k:{name:[] for name in names} for k in t.LAWS}
    errs=[]
    price=Counter()
    volume=Counter()
    for row,f,g in zip(rows,fits,scores,strict=True):
        out,sizes=case(row,f,g,buyer,names)
        for name in names:
            tables[row['k']][name].append({})
        for name,q,score,a,b,m in out:
            tables[row['k']][name][-1][q]=score
            errs.append((a,b,m))
            volume.update(refits=1,forecasts=128,over=int(not score['eligible']))
        for c in sizes:
            volume.update(exports=1,terminals=160)
            for key,count in c.items():
                price[key]=max(price[key],count)
    z=np.array(errs)
    clocks={'16':t.clock([v['caps']['16']['cost'] for v in fits]),
            '32':t.clock([v['caps']['32']['cost'] for v in fits]),
            'acquire':t.clock([v['cost'] for v in rows]),
            'grade':t.clock([v['cost'] for v in scores])}
    return dict(caps=CAPS,archives=list(map(t.sha,(rows,fits,scores))),volume=volume,
                clock=clocks,max_graph=price,max_head=float(z[:,0].max()),
                max_pred=float(z[:,1].max()),min_boundary=float(z[:,2].min()),
                laws={k:{name:summarize(v) for name,v in table.items()} for k,table in tables.items()})


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical({k:audit(folder,k) for k in sys.argv[2:] or PAIRS}).decode())
