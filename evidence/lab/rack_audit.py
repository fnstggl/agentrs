"""Post-acquisition audit. No use of Search, its tables, posterior or fit.
The oracle is used for grading and counting only. Never feeds acquisition.
"""
import json,sys,hashlib,time,resource
from functools import lru_cache
from itertools import product
import numpy as np
from .worlds.rack import read,device
from .graph import Program,check
from .rack_edit import compile_edit


def number(s):
    return sum(b<<i for i,b in enumerate(s))


def pack(p,n):
    table=[]
    y=[]
    for i in range(1<<n):
        state=tuple((i>>j)&1 for j in range(n))
        r=[p.step(state,a) for a in range(4)]
        check(len(set(b for _,b in r))==1)
        table.append([number(t) for t,_ in r])
        y.append(r[0][1])
    check(number(p.initial)==0 and len(p.initial)==n)
    return dict(graph=table,labels=y)


def coordinates(h,base):
    d=device(h,0,'keep')
    m={0:0}
    q=[0]
    for u in q:
        check(d['labels'][u]==base['labels'][m[u]])
        for a,v in enumerate(d['graph'][u]):
            z=base['graph'][m[u]][a]
            if v not in m:
                m[v]=z
                q.append(v)
            check(m[v]==z)
    check(len(set(m.values()))==len(m)==64)
    return m


def exact(a,b):
    todo=[(0,0)]
    seen=set(todo)
    for x,y in todo:
        if a['labels'][x]!=b['labels'][y]:
            return False
        for pair in zip(a['graph'][x],b['graph'][y]):
            if pair not in seen:
                seen.add(pair)
                todo.append(pair)
    return True


def enumerator(base):
    # Generate each update by its four possible replies, without using learner templates.
    tables=[]
    names=[]
    keys=[]
    for a,col in enumerate(zip(*base['graph'])):
        t=[list(col)]
        nm=[[]]
        if len(set(col))==64:
            keys.append(a)
            for i,j in product(range(6),repeat=2):
                if all(((v>>i)^(s>>j))&1==0 for s,v in enumerate(col)):
                    continue
                for code in range(16):
                    if code in (0,3,12,15):
                        continue
                    nm.append([a,i,j,code])
                    t.append([(v&~(1<<i))|(((code>>(2*((v>>i)&1)+((s>>j)&1)))&1)<<i)
                              for s,v in enumerate(col)])
        names.append(nm)
        tables.append(np.asarray(t,dtype=np.uint8))
    check(len(keys)==2)
    n=len(names[keys[0]])
    complete=np.zeros((2,n*n+11),dtype=np.int32)
    complete[0,:-11]=np.repeat(np.arange(n),n)
    complete[1,:-11]=np.tile(np.arange(n),n)
    channel=np.zeros(n*n+11,dtype=int)
    channel[-11:]=np.arange(1,12)
    depth=np.count_nonzero(complete,axis=0)
    w=np.array([1/12,1/(2*(n-1)),1/(n-1)**2])[depth]
    order=np.argsort(-w,kind='stable')
    def prior(d,m):
        pick=[]
        for a in keys:
            truth=[m[d['graph'][s][a]] for s in sorted(m,key=m.get)]
            hit=np.flatnonzero((tables[a]==truth).all(1))
            check(len(hit)==1)
            pick.append(int(hit[0]))
        heads=[i for i in range(12) if all(d['labels'][s]==(((m[s]>>(i//2))&1)^(i%2)) for s in m)]
        check(len(heads)==1)
        return pick[0]*n+pick[1] if heads[0]==0 else n*n+heads[0]-1
    def edits(i):
        return [names[a][complete[z,i]] for z,a in enumerate(keys) if complete[z,i]]
    def audit(r,d,m):
        truth=prior(d,m)
        ids=order
        cover={}
        for k,(word,bit) in enumerate(r['words']):
            check(read(d,word)==bit)
            if k in (8,16,32):
                check(len(ids)>0)
            state=np.zeros(len(ids),np.uint8)
            cols=[0]*4
            for z,a in enumerate(keys):
                cols[a]=complete[z,ids]
            for a in word:
                state=tables[a][cols[a],state]
            pred=((state>>(channel[ids]//2))&1)^(channel[ids]%2)
            if 8<=k<16:
                log=r['trace'][k-8]
                check(log['w']==word and log['size']==len(ids) and log['votes']==pred.sum())
                check(abs((pred@w[ids])/w[ids].sum()-log['p'])<1e-8)
                for b,c in enumerate(log['competing']):
                    if c is None:
                        check(b not in pred)
                    else:
                        x,y,l=c
                        candidate=x*n+y if not l else n*n+l-1
                        check(candidate in ids[pred==b])
            ids=ids[pred==bit]
            if k+1 in (16,32):
                g=r['read'][str(k+1)]
                check(len(ids)==g['consistent'] and truth in ids)
                check(edits(ids[0])==g['arms']['restart']['edit'])
                if k==15:
                    check(edits(ids[0])==r['structure'])
                cover[str(k+1)]=dict(count=len(ids),minimum=int((depth[ids]==depth[ids[0]]).sum()),
                                     selected=bool(edits(truth)==r['structure']),
                                     top_possible=bool(depth[truth]==depth[ids[0]]))
        return cover,edits(truth)
    return audit


def fingerprint(p):
    return hashlib.sha256(p.dump().encode()).hexdigest()


def audit_history(path):
    with open(path) as f:
        head,*rows,end=map(json.loads,f)
    h,raw=head['h'],head['raw']
    check(len(rows)==36 and len(set((x['kind'],x['j'],x['live']) for x in rows))==36)
    @lru_cache(None)
    def load(ed,j,b):
        p=compile_edit(raw,json.loads(ed),(j,b))
        fresh=Program.load(p.dump())
        return fingerprint(fresh),pack(fresh,6)
    base=load('[]',0,0)[1]
    m=coordinates(h,base)
    grade=enumerator(base)
    paired={}
    for r in rows:
        check(r['h']==h and len(r['words'])==32)
        j=r['j']
        check(paired.setdefault(j,r['words'][:8])==r['words'][:8] or
              [w for w,y in paired[j]]==[w for w,y in r['words'][:8]])
        if not r['live']:
            check(head['blind']==[w for w,y in r['words'][8:16]])
        d=device(h,j,r['kind'])
        counts,truth=grade(r,d,m)
        gen=np.random.default_rng([h,j,7,184])
        goals=[gen.integers(4,size=int(gen.integers(32,64))).tolist() for _ in range(128)]
        check(all(len(w)<32 for w,y in r['words']))
        expected=[read(d,w) for w in goals]
        res=dict(h=h,j=j,kind=r['kind'],live=r['live'],truth=truth,counts=counts)
        for k in ('16','32'):
            arm=r['read'][k]['arms']
            check(arm['online']['edit']==r['structure']==arm['restore']['edit'])
            check(arm['cut']['edit']==r['structure'][1:])
            check(load(json.dumps(r['structure']),0,0)[0]==r['graph'])
            scores={}
            for name,z in arm.items():
                j0,b=z['head']
                digest,program=load(json.dumps(z['edit']),j0,b)
                check(digest==z['artifact'])
                cols=[]
                for w,t in r['words'][:int(k)]:
                    a=0
                    for token in w:
                        a=program['graph'][a][token]
                    cols.append([((a>>i)&1)^t for i in range(6)])
                err=list(map(sum,zip(*cols)))
                i=min(range(6),key=lambda i:min(err[i],len(cols)-err[i]))
                check(j0==i and b==int(2*err[i]>len(cols)))
                scores[name]=[sum(read(program,w)==t for w,t in zip(goals,expected)),int(exact(d,program))]
            check(scores['online']==scores['restore'])
            res[k]=scores
        yield res


if __name__=='__main__':
    t=time.process_time()
    for path in sys.argv[1:]:
        for r in audit_history(path):
            print(json.dumps(r,separators=(',',':')),flush=True)
    print(time.process_time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
