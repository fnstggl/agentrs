import json,sys
from pathlib import Path
import numpy as np
from .graph import check


def stats(values,seeds):
    h=values.reshape(len(seeds[0]),-1).mean(1)
    lo,hi=np.quantile(h[seeds].mean(1),[.025,.975])
    return [round(float(z),6) for z in (h.mean(),lo,hi,h.min())]


def summary(root):
    data=[]
    bills=[]
    for i in range(86101,86109):
        with open(Path(root)/f'{i}.jsonl') as f:
            meta,*raw,bill=map(json.loads,f)
        with open(Path(root)/f'{i}.checked') as f:
            rows=list(map(json.loads,f))
        check(len(rows)==20 and len(raw)==60)
        for r,t in zip(rows,raw[::3]):
            check(all(r[k]==t[k] for k in ('h','j','kind')))
        data+=rows
        bills.append(dict(**bill,training=meta['training_s'],
                     live_s=sum(r['live_s'] for r in raw if r['mode']=='live'),
                     restart_s=sum(r['read']['16']['cold_s'] for r in raw if r['mode']=='live'),
                     attempted=sum(r['branches'] for r in raw if r['mode']=='live'),
                     states=sum(w['dp_visits'] for r in raw if r['mode']=='live' for w in r['read'].values()),
                     failed=sum(w['dp_failed'] for r in raw for w in r['read'].values())))
    out={}
    seeds=np.random.default_rng(861).integers(8,size=(20000,8))
    for kind in ('keep','invert','config','command','both'):
        panel=[r for r in data if r['kind']==kind]
        get=lambda key:np.array([r[key] for r in panel],float)
        res={k:stats(get(k),seeds) for k in panel[0] if k not in ('mask','selected','h','kind','j')}
        for k in ('16','32'):
            for key in ('shortest','restart','library','cut','buy_blind','buy_cut','unmerged','freeze8'):
                res[key+' minus live at '+k]=stats(get(key+k)-get('live'+k),seeds)
            res['exact'+k]=int(sum(get('live'+k)==1))
        out[kind]=res
    return dict(results=out,cost=bills)


if __name__=='__main__':
    print(json.dumps(summary(sys.argv[1]),indent=1))
