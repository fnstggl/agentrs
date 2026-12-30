"""Read completed trials only. Execute stored graphs and measure coverage after fitting."""
import json,sys
from pathlib import Path
import numpy as np
from .pairing_check import solve,deploy,fit,Program
from .pairing_switch import spaces
from .worlds.pairing import problem
from .pairing import Space

def judge(row):
    seed,i=row['seed'],row['i']
    (a,b,sale,q,one),target,(kind,u,v)=problem(seed,i)
    panel=spaces(a,b)
    lib=Space(a,b,'library')
    space=panel['mix']
    col=np.arange(len(space.cells))
    out,side,odds,bill={}, {}, {}, {}
    def grade(label,pred):
        out[label]=int(np.sum(pred[q]==target[q]))
        side[label]=int(np.sum(pred[one]==target[one]))
    assert len({a['root'] for a in row['arms'].values()})==1
    jobs=[]
    for mode,r in row['arms'].items():
        bill[mode]=r['ns']
        x,y=np.asarray(r['x']),np.asarray(r['y'])
        assert x.shape==(32,) and np.array_equal(x[:8],sale[:8]) and len(set(x))==32
        assert set(x)<=set(sale) and np.array_equal(y,target[x])
        assert [j[0] for j in r['trace']]==list(x[8:16])
        odds[mode]=r['trace'][-1][-1]
        for n in (16,32):
            suffix=str(n)
            left=mode+'/'
            for name,raw in r['graphs'].items():
                g=Program.load(raw)
                c=np.array(g.run(list(range(256))))
                if name!='cut':
                    assert np.array_equal(c,space.cells[r['selections'][name+'16']])
                pred=solve(c,x[:n],y[:n])
                jobs.append((fit(g,x[:n],y[:n]),pred))
                grade(left+name+suffix,pred)
            c=space.cells[r['selections']['mix'+suffix]]
            grade(left+'cold'+suffix,solve(c,x[:n],y[:n]))
            ls=lib.start()
            for xx,yy in zip(x[:n],y[:n]):
                lib.update(ls,xx,yy)
            grade(left+'library'+suffix,solve(lib.cells[lib.choose(ls,q)[0]],x[:n],y[:n]))
            # How much was available after readout fitting? This selection sees the test
            # labels. It never enters practice, choice, or the ranking comparison.
            d=np.zeros((len(col),16),int)
            for xx,yy in zip(x[:n],y[:n]):
                d[col,space.cells[:,xx]]+=2*yy-1
            allpred=d[col[:,None],space.cells[:,q]]>=0
            out[left+'best'+suffix]=int((allpred==target[q]).sum(1).max())
            truecode=(np.array(u)[:,None]*4+v).ravel()
            grade(left+'true'+suffix,solve(truecode,x[:n],y[:n]))
    for (_,pred),actual in zip(jobs,deploy([z for z,p in jobs]),strict=True):
        assert np.array_equal(pred,actual)
    return dict(seed=seed,i=i,kind=kind,quality=out,one=side,seen=len(jobs),old_weight_before_last=odds,ns=bill)

def read(rows):
    assert [(r['seed'],r['i']) for r in rows]==[(k,i) for k in range(83011,83019) for i in range(16)]
    result={'checked':sum(r['seen'] for r in rows),'cpu_s':{k:round(sum(r['ns'][k] for r in rows)/1e9,3) for k in rows[0]['ns']}}
    ix=np.random.default_rng(111).integers(0,8,(20000,8))
    for kind in ('aligned','crossed','keep','relabel'):
        q=[r for r in rows if r['kind']==kind]
        def a(key):
            return np.array([r['quality'][key] for r in q]).reshape(8,-1).mean(1)/16
        gain={}
        for n in ('16','32'):
            top=a('balanced/mix'+n)
            for name in ('old/mix','flat/mix','blind/mix','mix/mix','balanced/old','balanced/flat','balanced/cold','balanced/library','balanced/cut','old/old','flat/flat'):
                d=top-a(name+n)
                gain[name+n]=np.round(np.r_[d.mean(),np.quantile(d[ix].mean(1),[.025,.975])],6).tolist()
        result[kind]=dict(quality={k:round(a(k).mean(),6) for k in q[0]['quality']},
            old_weight={k:round(np.mean([r['old_weight_before_last'][k] for r in q]),4) for k in rows[0]['ns']},
            gain=gain)
    return result

if __name__=='__main__':
    if len(sys.argv)==1:
        print(json.dumps(read([json.loads(x) for x in sys.stdin]),indent=1))
    else:
        for name in sorted(sys.argv[1:]):
            for line in Path(name).read_text().splitlines():
                print(json.dumps(judge(json.loads(line)),separators=(',',':')),flush=True)
