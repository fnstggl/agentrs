"""Author's reconstruction. No learning calls. Regrade all arms from graph syntax."""
import json,sys,hashlib
import numpy as np
from core import deploy,TAIL,check
from learner import graph
from source import rows,family
from pack import unpack
from collections import defaultdict

def vector(g,w):
    # Evaluate by lagged threshold sums, independently of packed Boolean logic.
    w=np.asarray(w,dtype=np.uint32)
    a,k=g[0]
    def tap(j):
        return (w[:,None]>>np.arange(14-j,24-j,dtype=np.uint32))&1
    def inner(j):
        return sum(tap(j+i) for i in a)>=k
    if g[1] is None:
        out=inner(0)
    else:
        u,b=g[1]
        out=sum(inner(j-8) if j>=8 else tap(j) for j in u)>=b
    return out.astype(np.uint32)@(1<<np.arange(10))

def items(r):
    for m,a in r['arms'].items():
        for n in (16,32):
            yield m+str(n),m,n,a['episode']['events'][-1]
        yield m+'Plus',m,32,a['episode']['late']
    a=r['arms']['primary']
    yield 'start','primary',8,a['episode']['initial']
    for m,v in a['episode']['controls8']:
        yield m+'8','primary',8,v
    for n in (16,32):
        for k in ('cut','restore','sham'):
            yield k+str(n),'primary',n,a['episode']['events'][-1]
        for k,s in a['rivals']['16'].items():
            yield k+str(n),'primary',n,s
    for k,s in a['rivals']['32'].items():
        yield k+'New','primary',32,s

def truth(g):
    u=np.arange(32768,dtype=np.uint32)
    a,k=g[0]
    def t(i):return (u>>(14-i))&1
    def h(i):return sum(t(i+j) for j in a)>=k
    if g[1] is None:return h(0).astype(int)
    b,q=g[1]
    return (sum(h(j-8) if j>=8 else t(j) for j in b)>=q).astype(int)

def verify(r):
    seed=r['seed']
    kind=r['name']
    f=family(seed)[kind]
    qs=rows(seed+400,128,[w for a in r['arms'].values() for w in a['words']]+rows(seed+300,16))
    oracle=np.array(f(qs))
    target=np.array(f(np.arange(32768)<<9))>>9
    for mode,a in r['arms'].items():
        check(f(a['words'])==a['labels'] and len(set(a['words']))==32)
        for j,v in enumerate(a['buys']):
            check(v['word']==a['words'][8+j])
            for (idx,risk,flip),p in zip(v['candidates'],v['forecast'],strict=True):
                check(int(vector(graph(idx),[v['word']])[0])^(TAIL*flip)==p)
    result={}
    cache={}
    for k,mode,n,s in items(r):
        orig=graph(s['best'][0])
        field=next((a for a in ('cut','sham','restore') if k.startswith(a)),'live')
        digest=hashlib.sha256(deploy(orig,field).encode()).hexdigest()
        if k in (mode+'16',mode+'32'):
            check(digest==r['arms'][mode]['sha16'])
        g=(((0,),1),orig[1]) if field=='cut' else orig
        w=r['arms'][mode]['words'][:n]
        y=r['arms'][mode]['labels'][:n]
        u=vector(g,w)
        head=[]
        for flag in (0,1):
            select=u if flag else TAIL^u
            total=sum(int(v).bit_count() for v in select)
            positive=sum(int(v).bit_count() for v in select&np.asarray(y))
            head.append(int(2*positive>total))
        def post(a):return (a*head[1])|((TAIL^a)*head[0])
        hits=post(vector(g,qs))
        z=[int((hits==oracle).sum()),1280-sum(int(v).bit_count() for v in hits^oracle),head,digest[:16]]
        check(z==r['scores'][k])
        if g not in cache:cache[g]=truth(g)
        result[k]=int((np.array(head)[cache[g]]!=target).sum())
    check(set(result)==set(r['scores']))
    return result

def main(records):
    check(len(records)==40 and len(set((v['name'],v['seed']) for v in records))==40)
    for r in records:
        r['mistakes']=verify(r)
        print(json.dumps([r['seed'],r['name'],r['mistakes']],separators=(',',':')),flush=True)
if __name__=='__main__':
    main([json.loads(s) for s in unpack('data').splitlines()])
