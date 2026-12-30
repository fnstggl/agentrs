"""Post hoc falsifiers using only the frozen records. Never buy extra evidence."""
from audit import *
from service import pooled,graph,refit,transplant
from quotient import Space
from prepare import load
from panel import grade
from memory import Evidence,apply
from totals import exact

def lists(t):
    if isinstance(t,int):
        return t
    j,l,r=t
    return (j,lists(l),lists(r))

def compare(blocks):
    editor=load()[0]
    # Freeze both active discoveries from the first prior-value system.
    # No later source label informs selection or the order of attempts.
    saved=[lists(blocks[0]['rows'][i]['trees']['cover']) for i in (2,3)]
    counter=Counter()
    logs=[]
    for b in blocks:
        for rec in b['rows']:
            if 'recipient' not in rec:
                continue
            tape=rec['prefix']+[[x,y] for e,x,y in rec['logs']['cover']['events']]
            obs=Evidence(tape[:8])
            for w,v in tape[8:]:
                obs.observe(w,v)
            live=lists(rec['trees']['cover'])
            rng=np.random.default_rng(rec['seed'])
            rng.choice(10,5,replace=False)
            rng.choice(1024,8,replace=False)
            rng.integers(1024,size=(24,7))
            rows=rng.integers(1024,size=(96,12)).tolist()
            assert digest(rows)==rec['tests']
            methods={}
            for m in ('cold','small','gini','optimal'):
                t=pooled(tape,editor,m,counter)
                methods[m]=t
            assert methods['cold']==live
            z=dict(seed=b['seed'],kind=rec['kind'],system=rec['system'])
            def check(src,obs,methods,rows):
                programs=[refit(obs,t) for t in methods.values()]
                forecasts=grade(rows,programs)
                truth=answers(src,rows)
                assert digest(truth)==src['truth']
                stats={}
                for name,out in zip(methods,forecasts):
                    t=json.loads(json.dumps(methods[name]))
                    assert answers(src,rows,t)==out.tolist()
                    stats[name]=[int((out==truth).sum()),int(exact(src,t)),t]
                return stats
            z['pooled']=check(rec,obs,methods,rows)
            if b!=blocks[0]:
                r=rec['recipient']
                obs=Evidence(r['tape'][:1])
                for w,v in r['tape'][1:]:
                    obs.observe(w,v)
                base=graph(obs,Space().update(*obs.labels()),editor,counter)
                assert lists(r['trees']['none'])==base
                rng=np.random.default_rng(rec['seed']+9000)
                rng.choice(10,5,replace=False)
                rng.integers(1024)
                rng.integers(1024,size=(7,7))
                rows=rng.integers(1024,size=(96,12)).tolist()
                assert digest(rows)==r['tests']
                paid=0
                selected=base
                attempts=[]
                for old in saved:
                    cand,n,ok,bind=transplant(old,obs,base)
                    paid+=n
                    attempts.append([n,ok,bind])
                    if ok:
                        selected=cand
                        break
                z['attempts']=attempts
                z['bindings']=paid
                z['receiver']=check(r,obs,dict(fixed=selected,live=lists(r['trees']['intact']),
                                    empty=base,coverage=transplant(live,obs,base)[0]),rows)
                assert z['receiver']['live'][0]==r['scores']['intact'][0]
            logs.append(z)
    return dict(records=logs,work=dict(counter))

if __name__=='__main__':
    data=compare(load_data('proofs'))
    with open('compared.json','x') as fp:
        print(json.dumps(data,separators=(',',':')),file=fp)
    for field in ('pooled','receiver'):
        group=[z[field] for z in data['records'] if field in z]
        for name in group[0]:
            print(field,name,len(group),len(group)*1152,sum(z[name][0] for z in group),sum(z[name][1] for z in group))
    print('bindings',sum(z.get('bindings',0) for z in data['records']))
    print('work',data['work'])
