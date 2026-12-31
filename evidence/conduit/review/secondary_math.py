"""Shared independent computations for the two secondary route diagnostics."""
from collections import Counter
from functools import lru_cache
import gzip
import json
import itertools
import math
import os
from pathlib import Path
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
if __package__:
    from . import conduit_math as c,practice_read as pr
else:
    import conduit_math as c,practice_read as pr
check=c.check


def read(root,stem,start):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    data=json.loads(raw)
    check(c.dump(data)==raw and [(v['g'],v['k']) for v in data]==list(
          itertools.product(range(start,start+8),c.LAWS)),('membership',stem))
    return data


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


@lru_cache(maxsize=1)
def weights(root):
    """Reconstruct the true prior from the published four survival masks."""
    data=json.loads(gzip.decompress((root/'deletion.json.gz').read_bytes()))
    out={}
    for g,history in zip(range(692200,692208),data,strict=True):
        check(history['g']==g,'prior group')
        state=pr.initial(g)
        for n,row in zip(range(0,1000,20),history['log'],strict=True):
            d=row['d']
            source=pr.source(g,n)
            x,y=pr.support(g,n,source,Counter())
            i,j=pr.pair_draw(pr.rng(70098,g,n),d,(20,64))
            f=pr.features(x,y,d,i,j)
            check(row['start']==n and pr.seal(x,y)==row['support'] and
                  pr.seal(i,j,*f)==row['inputs'],'prior observations')
            terminal=np.array(row['terminal'])
            survived=(terminal[:,:,1]+(terminal[:,:,0]<<d))
            singles=(survived[:,:,None]>>np.arange(2*d))&1
            left=(survived[:,None,:]>>i[:,:,None])&1
            right=(survived[:,None,:]>>j[:,:,None])&1
            targets=np.zeros((20,1)),singles.sum(1)*1.5,(left*right).sum(2)*9.
            check(pr.seal(terminal,*targets)==row['binding'],'prior targets')
            for step in (1,2):
                pr.advance(f,targets,state,n//10+step)
        check(pr.seal(*state[0])==history['snapshots']['1000']['true'],'prior weights')
        out[g]=state[0]
    return out


def affinity(x,y,params):
    timing=2-int(any(row[0]!=y[0][0] for row in y))
    i,j=np.triu_indices(60,1)
    f=pr.features(np.array([x]),np.array([y]),30,i[None],j[None])
    (_,main,pair),_=pr.forward(f,params)
    def normalized(z):
        return ((z-z.mean())/max(z.std(),1.e-6)).clip(-3.,3.)
    matrix=np.zeros((60,60))
    matrix[i,j]=matrix[j,i]=normalized(pair[0])
    return timing,normalized(main[0]) if timing==2 else np.zeros(60),matrix


def timed_contacts(mode,row):
    return [j+(30 if mode==2 and i<12 else 0) for i,j in enumerate(row)]


def junctions(mode,row):
    sites=timed_contacts(mode,row)
    for h in range(4):
        start=h*6
        for track in range(3):
            k=2*track
            yield (sites[start+k],sites[start+(k-1)%6],
                   sites[start+k+6],sites[start+k+7])


def affinity_value(mode,row,s,a):
    q=timed_contacts(mode,row)
    value=0.
    for e in q:
        value+=float(s[e])
    for u,v,l,r in junctions(mode,row):
        value+=.5*float(a[u,l]+a[u,r]+a[v,l]+a[v,r])
    return value


def target(mode,row,a):
    values=[]
    for u,v,l,r in list(junctions(mode,row))[3:6]:
        values.extend([a[u,l]+a[v,l],a[u,r]+a[v,r]])
    priority=sorted(range(6),key=lambda j:-values[j])
    best=priority[0]
    return [12+best,12+next(j for j in priority if (j//2)!=(best//2))]


def packed_cases(x,y):
    mask=(1<<(8*len(x)))-1
    cur=[sum((m>>j&1)<<i for i,m in enumerate(itertools.chain.from_iterable(x))) for j in range(30)]
    active=mask^sum(1<<i for i in range(0,len(x)*8,8))
    columns=cur+[v*2&active for v in cur]
    output=sum((q^y[0][0])<<i for i,q in enumerate(itertools.chain.from_iterable(y)))
    def errors(mode,p):
        if not mode:
            pred=columns[p[0]]
        else:
            check(sorted(p)==list(range(30)) and all(type(i) is int for i in p),'map')
            q=timed_contacts(mode,p)
            reached=[mask]*3
            for level in range(5):
                opened=[columns[q[6*level+j]]&reached[j//2] for j in range(6)]
                reached=[opened[j]|opened[j-1] for j in (0,2,4)]
            pred=reached[0]|reached[1]|reached[2]
        return (pred^output).bit_count()
    return errors


def inspect_bank(group,x,y,stats,kind='block',added=False):
    penalties=packed_cases(x,y)
    mode=group['mode']
    offers=group['offers']
    err=[penalties(mode,row) for row in offers]
    check(err==group['errors'],'paid errors')
    stats['offers']+=len(offers)
    possible=[i for i in range(30) if penalties(0,[i])==0]
    w=group['work']
    if possible:
        check(mode==0 and offers==[[possible[0]]] and group['center']==0 and
              w==dict(singles=30,error=0),'single priority')
        return
    check(mode==2-int(any(t[0]!=y[0][0] for t in y)),'timing')
    chains=w['restarts']
    limit=384*24000+max(0,chains-384)*64000 if kind=='long' else 8192*64
    check(chains in ((384,544) if kind=='long' else (64,)) and
          w['mode']==mode and w['queries']==len(x) and w['evals']==w['steps']+chains and
          w['synthetic_votes']==1024*chains and w['singles']==30 and
          0<=w['improved']<=w['accepted']<=w['steps']<=limit and
          len(offers)==chains+int(added) and
          w['errors']==min(err[:chains])==err[group['center']] and
          0<=group['center']<chains,'search counts')
    check(len(w['proved'])==w['nroutes'],'route counts')
    for prev,now in w['proved']:
        check(not (prev&now) and (prev|now).bit_count()==5,'proof size')
        for row in offers[:chains]:
            left,right=c.routes(tuple(row))
            check((np.any((left==prev)&(right==now)) if mode==2 else
                   np.any((left|right)==now)),'required path')


def pick(group,x,y,params,bonus=None,center=False):
    mode=group['mode']
    rows=group['offers']
    errors=group['errors']
    if not mode or center:
        j=group['center']
        return [mode,rows[j]],dict(index=j,error=errors[j])
    m,s,a=affinity(x,y,params)
    check(mode==m,'bank timing')
    values=np.array([affinity_value(mode,p,s,a) for p in rows])
    if bonus is not None:
        values=values+np.array(bonus)
    index=min(range(len(rows)),key=lambda k:(errors[k],-values[k]))
    chosen=rows[index]
    return [mode,chosen],dict(index=index,error=errors[index],ranking=pr.seal(values),
        value=float(values[index]),prior=pr.seal(*params),weights=pr.seal(s,a),target=target(mode,chosen,a))


def run_vm(arm,x,goal,stats,memo):
    raw=arm['raw']
    graph=json.loads(raw)
    check(raw.encode()==c.dump(graph) and arm['sha']==c.sha(raw.encode()),'D01 digest')
    nodes=graph['nodes']
    work=len(nodes)+sum(len(z[2]) for z in nodes if z[0]=='gather')
    check(arm['nodes']==len(nodes)<=256 and arm['cells']==len(graph['initial'])<=32 and
          arm['charge']==work<=65536 and arm['bytes']==len(raw)<=1000000,'D01 size')
    key=arm['sha'],c.sha(arm['spec'])
    if key in memo:
        return memo[key]
    words=np.vstack((np.pad(x,((0,0),(0,8))),goal))
    frames=((words[:,:,None]>>np.arange(0,30,10))&1023).reshape(len(words),-1)
    ops=[(n[0],n[1:] if n[0]!='gather' else [n[1],np.asarray(n[2])]) for n in nodes]
    cells=graph['initial']
    outputs=[]
    for i,inp in enumerate(frames.T):
        new=cells[:]
        r=[]
        for op,args in ops:
            if op=='constant':
                v=args[0]
            elif op=='input':
                v=inp
            elif op=='read':
                v=cells[args[0]]
            elif op=='write':
                new[args[0]]=r[args[1]]
                v=None
            elif op=='select':
                v=np.where(r[args[0]],r[args[1]],r[args[2]])
            elif op=='compare':
                v=r[args[0]]==r[args[1]]
            else:
                check(op=='gather','D01 operation')
                v=args[1][r[args[0]]]
            r.append(v)
        cells=new
        if i%3==2:
            outputs.append(r[graph['out']])
    result=np.stack(outputs,1)
    check(np.array_equal(result,c.feature(arm['spec'],words)),'integer program')
    stats['vm_executions']+=1
    outputs=result.astype('u1')
    memo[key]=outputs[:len(x),:8],outputs[len(x):]
    return memo[key]


def grade(t,arm,n,row,paid,f,truth,stats):
    head=c.fit(paid[:n],t['y'][:n])
    predicted=f^head
    hit=predicted==truth
    counted=c.eligible(c.total(arm['cost'],row['fee'])) and t['ok']
    c.eligible(row['execution'])
    record=dict(artifact=arm['sha'],prefix=c.sha([t['x'][:n],t['y'][:n]]),
                head=head,ok=counted,hits=int(hit.sum()),first=int(hit[:128].sum()),
                tail=int(hit[:,8:].sum()),floor=c.floors(f,truth)[0],
                q=float(hit.mean()) if counted else 0.,mask=np.packbits(hit).tobytes().hex(),
                feature=c.sha(f.tobytes()),prediction=c.sha(predicted.tobytes()),
                execution=row['execution'],fee=row['fee'])
    check(c.dump(row)==c.dump(record),'grade')
    stats['grades']+=1
    stats['ineligible']+=int(not counted)
    return int(hit.sum()) if counted else 0
