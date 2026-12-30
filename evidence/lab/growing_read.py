"""Regrade from the purchased rows and exported programs, including cold posterior checks."""
from collections import defaultdict
import json,sys
import numpy as np
from .layer_check import grade,truth
from .graph import check
from .growing import Belief
from .layer_summary import stats


def assess(data,head):
    v=data['live']
    h,j,k=v['h'],v['j'],v['kind']
    y,true=truth(h,j,k)
    out=dict(h=h,j=j,kind=k)
    for mode,r in data.items():
        old=mode=='old'
        rows=r['calls' if old else 'rows']
        check(len(rows)==32 and all(y[x]==b for x,b in rows))
        check(rows[:8]==v['rows'][:8] and rows[16:]==v['rows'][16:])
        check(r['read']['16']['arms']['live']['tree']==r['read']['32']['arms']['live']['tree'])
        if not old:
            check([x for x,b in rows[8:16]]==[e['test'] for e in r['trace']])
            if mode=='blind':
                check(head['blind']==[x for x,b in rows[8:16]])
            if mode=='live':
                # Sequential marginal likelihood factorization checks the
                # forecasts against separate batch reconstruction AFTER observing.
                for i,event in enumerate(r['trace'],8):
                    z,p=event['evidence'],event['p']
                    d=Belief.batch(rows[:i+1])
                    after=d.compute(head['prior'])[0]
                    check(abs(z*(p if rows[i][1] else 1-p)-after)<1e-7*after)
        for m in ('16','32'):
            bank=r['read'][m]['arms']
            check(bank['live']==bank['restore'])
            if m=='16':
                check(bank['restart']==bank['live'])
            for key,a in bank.items():
                if mode!='live' and key!='live':
                    continue
                score,upper=grade(a['tree'],a,rows[:int(m)],y)
                label=('buy_cut' if mode=='cut' else mode) if mode!='live' else key
                check(label+m not in out)
                out[label+m]=score/4096
                if key=='expanded':
                    check(a['tree']==r['read']['16']['arms']['expanded']['tree'])
                    out['upper_expanded'+m]=upper/4096
                if key==mode=='live':
                    out['ceiling'+m]=upper/4096
                    out['nodes'+m]=a['nodes']
    return out


def read(path):
    with open(path) as f:
        head,*data,bill=map(json.loads,f)
    check(len(data)==20)
    records=[]
    for i,d in enumerate(data):
        if d['live']['kind']=='command':
            check(data[i-1]['live']['kind']=='config' and data[i-1]['live']['trace'][0]==d['live']['trace'][0])
        records.append(assess(d,head))
    return records,dict(h=head['h'],prior=head['prior'],training=head['training'],
                     online=sum(r['live']['cpu'] for r in data),
                     batch16=sum(r['live']['read']['16']['cold'] for r in data),
                     batch32=sum(r['live']['read']['32']['cold'] for r in data),**bill)


def report(paths):
    data=[]
    cost=[]
    for path in paths:
        rows,bill=read(path)
        data.extend(rows)
        cost.append(bill)
    result={}
    draws=np.random.default_rng(862).integers(len(paths),size=(20000,len(paths)))
    for kind in sorted(set(x['kind'] for x in data)):
        group=[x for x in data if x['kind']==kind]
        check(len(group)==4*len(paths))
        get=lambda key: np.array([x[key] for x in group])
        res={k:stats(get(k),draws) for k in group[0] if k not in ('h','j','kind')}
        for m in ('16','32'):
            for b in ('old','subset','shortest','restart','cut','buy_cut','neutral','untaught','blind','freeze8'):
                res['live minus '+b+m]=stats(get('live'+m)-get(b+m),draws)
            if 'expanded'+m in group[0]:
                for b in ('live','expanded_flat','expanded_cold','restart'):
                    res['expanded minus '+b+m]=stats(get('expanded'+m)-get(b+m),draws)
            for b in ('old','live','restart','shortest','blind'):
                res[b+m+' exact']=int(sum(get(b+m)==1))
        result[kind]=res
    return dict(stats=result,cost=cost,rows=data)


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1:]),separators=(',',':')))
