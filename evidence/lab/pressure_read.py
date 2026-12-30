"""Recheck second round and run the predeclared acquisition crossover."""
import json,sys,hashlib,time
from pathlib import Path
import numpy as np
from .pressure_check import compare,independent,alphabet,refit
from .pressure_lag import setup,test,fixture,separate
from .pressure_live import batch
from .chamber import vm
from .decide import structural
from .graph import Program,check

def lag_length(b,G,j,kind,m,h,fn):
    # Independent reference: encode after first activation as the parity
    # of requests since discharge. A quiet step latches odd parity.
    pins,locus,(trans,y)=m
    A=alphabet(tuple(sorted(set(G+list(map(tuple,pins))))))
    todo=[(0,-1,tuple(0 for _ in pins))]
    seen={todo[0]:0}
    for s in todo:
        for w in A:
            bits,n,st=s
            for i,(a,r) in enumerate(G):
                fill=w&a==a
                if not r&w:
                    if i==j and (n>=0 or bits>>j&1):n=0
                    bits&=~(1<<i)
                elif i==j and n>=0:
                    if fill:n=1-n
                    if not fill and n:bits|=1<<i
                elif fill:bits|=1<<i
            new=[]
            light=int(bool(w&b[0][0]))
            for i,((a,r),x) in enumerate(zip(pins,st)):
                e=2 if not r&w else 1 if (a&w)==a else 0
                new.append(trans[x][e] if i==locus else (x,1,0)[e])
                light+=y[new[-1]] if i==locus else new[-1]
            if h[light]!=bits.bit_count():return seen[s]+1
            q=bits,n,tuple(new)
            if q not in seen:
                seen[q]=seen[s]+1
                todo.append(q)
    return None

def replay(d,k,seed,other=None):
    b,fn,G,j=fixture(seed,k)
    init=setup(seed)
    V=test(seed+300000,12)
    rest=test(seed+100000,16)
    flat=lambda rows:[z for row in rows for z in row]
    tapes={}
    for name,(extra,labels,ev,work) in d['arms'].items():
        x=init+extra
        check(''.join(map(str,flat(map(fn,x))))==labels)
        check(len(x)==16 and len(ev)==8)
        tapes[name]=x+rest
        check(len(set(map(tuple,x+rest+V)))==44 and all(len(w)==32 for w in x+rest+V))
    check(d['budget']>=sum(e[2]+e[7][2] for e in d['arms']['live'][2]))
    if d['edge']:
        i,e,to,target=d['edge']
        m=json.loads(json.dumps(d['programs']['cut']))
        check(m[2][0][i][e]==target and m[2][1][target]==m[2][1][to])
        m[2][0][i][e]=to
        check(m==d['programs']['live'])
    result={}
    if other is not None:
        x=init+other['arms']['live'][0]
        check(x[:12]==tapes['live'][:12])
        start=time.process_time()
        m,bill,size=batch(b,x,list(map(fn,x)),d['budget'],5)
        cost=time.process_time()-start
        raw=vm(b,m)
        p=Program.load(raw)
        def run(w):
            return p.run([a for u in w for a in (u%256,u//256)])[1::2]
        h=fit(flat(map(run,x)),flat(map(fn,x)))
        acc=sum(h[a]==z for a,z in zip(flat(map(run,V)),flat(map(fn,V))))
        w=separate(G,j,k,m,h,b)
        result.update(bill=bill,count=size,cpu=cost,model=m,union=len(set(map(tuple,x+tapes['live'][:16]))))
        d['grades']['cross']={'16':[acc,h,w]}
        d['programs']['cross']=m
        d['hashes']['cross']=hashlib.sha256(raw.encode()).hexdigest()
        tapes['cross']=x
        result['grade']=d['grades']['cross']['16']
    proofs={}
    for name,m in d['programs'].items():
        raw=vm(b,m)
        check(hashlib.sha256(raw.encode()).hexdigest()==d['hashes'][name])
        rows=tapes.get(name,tapes['live'])
        predict=lambda w:independent(b,m,w)
        for n,(acc,h,w) in d['grades'][name].items():
            x=rows[:int(n)]
            check(fit(flat(map(predict,x)),flat(map(fn,x)))==h)
            check(sum(h[z]==v for z,v in zip(flat(map(predict,V)),flat(map(fn,V))))==acc)
            key=raw,tuple(h)
            if key not in proofs:
                proofs[key]=(lag_length if k=='lag' else compare)(b,G,j,k,m,h,fn)
            check(proofs[key]==(len(w) if w else None))
            if w:
                prog=Program.load(raw)
                pred=prog.run([i for u in w for i in (u&255,u>>8)])[1::2]
                check([h[z] for z in pred[:-1]]==fn(w)[:-1] and h[pred[-1]]!=fn(w)[-1])
    return result,len(proofs)

def fit(p,y):
    return [min(c,key=lambda z:(-c[z],z)) if c else i for i,c in enumerate(refit(p,y))]

CROSS={'confirm':'retry','retry':'lag','lag':'confirm'}

def audit(root,start,stop,save=None):
    rows=[]
    count=0
    for seed in range(start,stop):
        d=json.loads((Path(root)/f'{seed}.json').read_text())
        check(d['seed']==seed and len(d['jobs'])==5)
        extra={}
        for k,z in d['jobs'].items():
            r,n=replay(z,k,seed,d['jobs'][CROSS[k]] if k in CROSS else None)
            count+=n
            if r:extra[k]=r
        rows.append(d)
        if save:
            with (Path(save)/f'{seed}.json').open('x') as f:print(json.dumps(extra,separators=(',',':')),file=f)
    return rows,count

def analysis(rows):
    res={}
    harm=[]
    samples=np.random.default_rng(152).integers(len(rows),size=(20000,len(rows)))
    def ci(d):
        return [round(float(i),7) for i in (d.mean(),*np.quantile(d[samples].mean(1),[.025,.975]))]
    for k in ['keep','reverse',*CROSS]:
        D=[r['jobs'][k] for r in rows]
        edits=sum(bool(d['edge']) for d in D)
        result=res[k]=dict(cuts=edits,live_same_as_cold16=sum(d['hashes']['live']==d['hashes']['cold16'] for d in D),
            mutations=sum(e[2] for d in D for e in d['arms']['live'][2]),
            changed_tape=sum(d['arms']['live'][0]!=d['arms']['no_mutation'][0] for d in D),
            cpu={m:round(sum(d['cpu'][m] for d in D),5) for m in D[0]['cpu']},
            live_attempts=sum(e[7][2] for d in D for e in d['arms']['live'][2]),
            cold_attempts=sum(d['cold']['cold16'][0][5] for d in D))
        cuts=edits==len(D)
        rest=[]
        frozen=[]
        for n in ['16','32']:
            def vals(m):
                g=[d['grades'][m if m in d['grades'] else m+n][n] for d in D]
                return np.array([u[0]/384 for u in g]),np.array([int(u[2] is None) for u in g])
            names=['live','donor','cut','cold','short','fixed','no_mutation','blind']
            if n=='16' and k in CROSS:names+=['cross']
            grades={m:vals(m) for m in names}
            effect={m:ci(grades['live'][0]-grades[m][0]) for m in names[1:]}
            z=result[n]=dict(accuracy={m:round(float(q[0].mean()),7) for m,q in grades.items()},
                             exact={m:int(q[1].sum()) for m,q in grades.items()},live_minus=effect,
                             exact_minus={m:ci(grades['live'][1]-grades[m][1]) for m in names[1:]})
            if 'cross' in grades:
                z['cold_minus_cross']=ci(grades['cold'][0]-grades['cross'][0])
                z['cold_minus_cross_exact']=ci(grades['cold'][1]-grades['cross'][1])
            if k in ('keep','reverse'):harm.append(ci(grades['donor'][0]-grades['live'][0])[2])
            others=['fixed','short','donor']
            cuts=bool(cuts and effect['cut'][1]>0 and grades['cut'][0].mean()<=max(grades[m][0].mean() for m in others))
            rest.append(effect['cold'][1])
            frozen.append(min(effect[m][1] for m in others))
        result['later_gain']=ci(np.array([(d['grades']['live']['32'][0]-d['grades']['live']['16'][0])/384 for d in D]))
        if k in CROSS:
            result['cut_pass']=cuts
            result['screen']=structural(rest,frozen,harm,cuts)
    return dict(n=len(rows),harm_upper=harm,by_kind=res,parent=sum(r['parent'] for r in rows),
                child=sum(r['child'] for r in rows),deployments=sum(d['distinct'] for r in rows for d in r['jobs'].values()))

if __name__=='__main__':
    t=time.process_time()
    out=Path(sys.argv[2])
    out.mkdir()
    rows,count=audit(sys.argv[1],319420,319436,out)
    report=analysis(rows)
    print(json.dumps(dict(**report,verified=count,audit_and_cross_cpu=time.process_time()-t),indent=1))
