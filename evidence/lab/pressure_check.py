"""Rebuild transcripts, head fits, scores and exact checks from the saved graphs.
No selection, source fitting or calls to the search policy. Run from evidence.
"""
import hashlib,json,sys,time
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
from .pressure_host import instrument,setup,test
from .chamber import vm,wordbank,rise,disambiguate
from .graph import check,Program
from .decide import structural

def independent(donor,model,w):
    pins,j,(matrix,light)=model
    state=[0]*len(pins)
    result=[]
    for u in w:
        total=int((u&donor[0][0])>0)
        for i,(a,b) in enumerate(pins):
            hit=int(a&u==a)+2*int(b&u==0)
            check(hit<3)
            state[i]=matrix[state[i]][hit] if j==i else [state[i],1,0][hit]
            total+=light[state[i]] if j==i else state[i]
        result.append(total)
    return result

@lru_cache(maxsize=96)
def alphabet(contacts):
    # Split masks one binary condition at a time. The partition is
    # independent of ternary event encoding.
    W=np.arange(65536)
    parts=[W]
    for a,b in contacts:
        for truth in ((W&a)==a,(W&b)==0):
            parts=[h for z in parts for h in (z[truth[z]],z[~truth[z]]) if len(h)]
    check(sum(map(len,parts))==65536)
    return [int(z[0]) for z in parts]

def compare(donor,G,j,kind,m,h,fn):
    # Reference state = full-bit mask and three physical flags.
    pins,special,(t,y)=m
    inputs=alphabet(tuple(sorted(set(G+list(map(tuple,pins))))))
    zero=(0,False,False,False,(0,)*len(pins))
    paths={zero:[]}
    todo=[zero]
    for start in todo:
        for w in inputs:
            mask,spent,armed,last,states=start
            for i,(a,b) in enumerate(G):
                on=w&a==a
                if not w&b:
                    if i==j and mask&(1<<i):
                        spent,armed=True,False
                    mask&=~(1<<i)
                if on:
                    if i!=j or not spent or kind=='basic':
                        mask|=1<<i
                    elif kind=='retry':
                        if armed and not last:mask|=1<<i
                        armed=True
                    elif kind=='confirm' and last:mask|=1<<i
                if i==j:last=on
            expect=mask.bit_count()
            if kind=='reverse':expect=len(G)-expect
            nxt=[]
            n=int(bool(donor[0][0]&w))
            for i,((a,b),z) in enumerate(zip(pins,states)):
                e=1 if w&a==a else 2 if not w&b else 0
                nxt.append(t[z][e] if i==special else (z,1,0)[e])
                n+=y[nxt[-1]] if i==special else nxt[-1]
            if h[n]!=expect:
                path=paths[start]+[w]
                check(fn(path)[-1]==expect and independent(donor,m,path)[-1]==n)
                return len(path)
            key=(mask,spent,armed,last,tuple(nxt))
            if key not in paths:
                paths[key]=paths[start]+[w]
                todo.append(key)
    return None

def refit(v,l):
    return [Counter(y for x,y in zip(v,l) if x==i) for i in range(5)]

def audit(seed,kind,d):
    b,fn,G,j=instrument(seed,kind)
    X=setup(seed)+d['commands']+test(seed+100000,16)
    flat=lambda rows:[v for row in rows for v in row]
    check(''.join(map(str,flat(map(fn,X))))==d['calibration']+d['labels'])
    V=test(seed+300000,12)
    T=wordbank(seed+700000,17)[:12]
    Y=flat(map(fn,V+T))
    arms={'default':X}
    for name in ('blind','pool'):
        arms[name]=X[:8]+[(rise if i==0 else disambiguate if i<3 else wordbank)(seed,i)[c]
                         for i,c in enumerate(d[name+'_choices'])]+X[16:]
    for rows in arms.values():
        check(len(set(map(tuple,rows)))==32 and sum(map(len,rows))==1024)
        check(not set(map(tuple,rows))&set(map(tuple,V+T)))
    calc={}
    for name,m in d['programs'].items():
        raw=vm(b,m)
        check([len(raw),hashlib.sha256(raw.encode()).hexdigest()]==d['files'][name])
        out=lambda w:independent(b,m,w)
        forecasts=flat(map(out,V+T))
        rows=arms.get(name,X)
        obs,labels=flat(map(out,rows)),flat(map(fn,rows))
        for n,(count,h,stress) in d['models'][name].items():
            top=32*int(n)
            freq=refit(obs[:top],labels[:top])
            check([min(c,key=lambda k:(-c[k],k)) if c else i for i,c in enumerate(freq)]==h)
            hit=[h[p]==z for p,z in zip(forecasts,Y)]
            check([sum(hit[:384]),sum(hit[384:])]==[count,stress])
            key=name if len(d['models'][name])==1 or n=='16' else name+'32'
            w=d['proofs'][key]
            if (raw,tuple(h)) not in calc:
                calc[raw,tuple(h)]=compare(b,G,j,kind,m,h,fn)
            check((len(w) if w else None)==calc[raw,tuple(h)])
            if w:
                guess=Program.load(raw).run([v for u in w for v in (u&255,u>>8)])[1::2]
                check([h[q] for q in guess[:-1]]==fn(w)[:-1] and h[guess[-1]]!=fn(w)[-1])
    if d['edge']:
        i,e,dest,other=d['edge']
        damaged=json.loads(json.dumps(d['programs']['cut']))
        g,y=damaged[2]
        check(g[i][e]==other and y[dest]==y[other])
        g[i][e]=dest
        check(damaged==d['programs']['live'])
    check(d['budget']>=sum(a[3]+a[7][2] for a in d['events']))
    check(len(d['events'])==8 and all(t[2]==0 or t[3]>0 for t in d['events']))
    return len(calc)

def report(records):
    out={}
    draws=np.random.default_rng(152).integers(len(records),size=(20000,len(records)))
    def ci(d):
        return [round(float(v),7) for v in (d.mean(),*np.quantile(d[draws].mean(1),[.025,.975]))]
    def avg(q):
        return round(float(np.mean(q)),7)
    harm=[]
    for kind in ['keep','reverse','basic','confirm','retry']:
        ds=[r['jobs'][kind] for r in records]
        controls=['donor','live','blind','pool','cut','restart','short','fixed']
        def vals(m,n,k=0):
            return np.array([d['models'][m if m in d['models'] else m+n][n][k]/384 for d in ds])
        def exact(m,n):
            return np.array([int(d['proofs'][m if n=='16' and m in d['models'] else m+n] is None) for d in ds])
        a=out[kind]=dict(cuts=sum(bool(d['edge']) for d in ds),
            state_minima=dict(Counter(d['complexity'][1] for d in ds)),
            cpu_live=avg([d['cpu'] for d in ds]),
            cpu_batch16=avg([d['cost']['16'][5] for d in ds]),
            cpu_batch32=avg([d['cost']['32'][5] for d in ds]),
            attempts_live=avg([sum(a[3]+a[7][2] for a in d['events']) for d in ds]),
            attempts_batch16=avg([d['cost']['16'][0][5] for d in ds]),
            attempts_batch32=avg([d['cost']['32'][0][5] for d in ds]),
            same_graph16=sum(d['files']['live']==d['files']['restart16'] for d in ds),
            swap16={m:avg([d['swap'][m]/384 for d in ds]) for m in ('blind','live')},
            swap_union=avg([d['swap']['union'] for d in ds]),
            constructed_diff=sum(d['programs']['pool']!=d['programs']['live'] for d in ds),
            choices_with_forecast_disagreement=sum(bool(e[9]) and e[9][0]!=e[9][1] for d in ds for e in d['events']),
            rebuilt=sum(e[7][0]>0 for d in ds for e in d['events']))
        cold=[]
        fixed=[]
        edge=a['cuts']==len(ds)
        for n in ['16','32']:
            q=vals('live',n)
            l={m:ci(q-vals(m,n)) for m in controls if m!='live'}
            a[n]=dict(accuracy={m:avg(vals(m,n)) for m in controls},
                      stress={m:avg(vals(m,n,2)) for m in controls},
                      exact={m:int(exact(m,n).sum()) for m in controls},
                      live_minus=l,live_only=int(sum((exact('live',n)==1)&(exact('restart',n)==0))),
                      restart_only=int(sum((exact('live',n)==0)&(exact('restart',n)==1))))
            if kind in ('keep','reverse'):harm.append(ci(vals('donor',n)-q)[2])
            cold.append(l['restart'][1])
            fixed.append(min(l[c][1] for c in ['donor','fixed','short']))
            edge=edge and bool(l['cut'][1]>0 and vals('cut',n).mean()<=max(vals(m,n).mean() for m in ['donor','fixed','short']))
        if kind in ('confirm','retry'):
            a['edge_gate']=edge
            a['G2_screen']=structural(cold,fixed,harm,edge)
        a['added_evidence']=ci(vals('live','32')-vals('live','16'))
    return dict(histories=len(records),parent=sum(d['parent'] for d in records),child=sum(d['child'] for d in records),
                distinct_within_blocks=sum(j['deployments'] for r in records for j in r['jobs'].values()),
                harm_upper=harm,by_kind=out)

def read(folder,start,stop):
    jobs=[]
    checks=0
    for seed in range(start,stop):
        d=json.loads((Path(folder)/f'{seed}.json').read_text())
        check(d['seed']==seed and len(d['jobs'])==5)
        check(len({d['jobs'][k]['calibration'] for k in ('basic','confirm','retry')})==1)
        for k,z in d['jobs'].items():
            checks+=audit(seed,k,z)
        jobs.append(d)
    result=report(jobs)
    return dict(rechecked_graph_heads=checks,**result)

if __name__=='__main__':
    t=time.process_time()
    result=read(sys.argv[1],125740,125756)
    print(json.dumps(dict(audit_cpu=time.process_time()-t,**result),indent=1))
