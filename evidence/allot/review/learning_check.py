"""Regenerate the small public experiments and infer update equations from purchases."""
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations,product
import json
from math import isfinite
from pathlib import Path
from random import Random
import sys
import numpy as np

from aliases.review.reference import check,canonical,sha,Machine
from lab import allot_rule as code
from allot.review import allocation_check as av

BASE=Path(av.__file__).resolve().parents[1]
FACTS=np.array(list(product((0,1),repeat=4)),np.int16)


def small(r,items,n):
    pool=list(items)
    out=[]
    for _ in range(n):
        i=r.randrange(len(pool))
        out.append(pool[i])
        pool[i]=pool[-1]
        pool.pop()
    return out


def catalog(r,n):
    values=[]
    while len(values)<n:
        j=r.randrange(256)
        if j not in values:
            values.append(j)
    return values


def setup(index):
    r=Random(3820501+index)
    vectors=[]
    for _ in (0,1):
        w=[0]*8
        support=small(r,range(8),r.randrange(5)+2)
        for j in support:
            w[j]=(2*r.randrange(2)-1)*(1+r.randrange(64))
        vectors.append(tuple(w))
    return tuple(vectors),r.randrange(2),2*r.randrange(2)-1,6+4*r.random(),2+r.random()


def design(i):
    r=Random(6252301+i)
    x=[[[],[]],[[0],[0]]]
    if i%10==0:
        sides=catalog(r,3),catalog(r,4)
        for u,v in product(*sides):
            x.append([[u,u,u],[v,v,v]])
        for _ in range(18):
            x.append([[row[r.randrange(len(row))] for _ in range(1+r.randrange(6))] for row in sides])
        return 'cell',x
    for _ in range(22):
        fixed=6*[r.randrange(256)]
        choices=catalog(r,3)
        repeats=small(r,(1,2,3),3)
        block=sum(([q]*h for q,h in zip(choices,repeats,strict=True)),[])
        x.append([fixed,block] if r.getrandbits(1) else [block,fixed])
    for _ in range(8):
        x.append([[r.randrange(256)]*6,[r.randrange(256)]*6])
    return 'weights',x


def price_count(left,right,flex):
    if not left or not right:
        return 0
    if min(left)==max(left):
        return min(len(left),sum(v>=left[0] for v in right))
    if min(right)==max(right):
        fits=[u<=right[0] for u in left]
        n=sum(fits) if flex else next((i for i,t in enumerate(fits) if not t),len(fits))
        return min(n,len(right))
    # Try each nonempty candidate ordered request subsequence from longest to shortest.
    for n in range(min(len(left),len(right)),0,-1):
        candidates=combinations(left,n) if flex else (left[:n],)
        for q in candidates:
            stream=iter(right)
            if all(any(b>=a for b in stream) for a in q):
                return n
    return 0


def episode(i,record):
    mode,x,y=record
    check((mode,x)==design(i) and len(x)==len(y)==32,'probe schedule')
    vectors,law,sign,intercept,rate=setup(i)
    score=[{t:av.project(w,t) for t in set(k for pair in x for k in pair[side])}
           for side,w in enumerate(vectors)]
    counts=[price_count([score[0][v] for v in a],[score[1][v] for v in b],law) for a,b in x]
    rng=Random(i+5320601)
    expected=[sign*(intercept+rate*n)+rng.gauss(0,.18) for n in counts]
    check(y==expected,f'paid response {i}')
    return vectors,law,sign,counts


def read(root,folder):
    public=json.loads((root/'practice.json').read_bytes())
    check([u['start'] for u in public]==list(range(0,10500,100)),'blocks')
    cells=[]
    controls=[]
    observed=set()
    held=set()
    metrics={}
    for rec in public:
        j=rec['start']
        head,blob=(folder/f'{j}.gz').read_bytes().split(b'\n',1)
        info=json.loads(head)
        raw=gzip.decompress(blob)
        data=json.loads(raw)
        check(len(data)==100 and raw==canonical(data) and head==canonical(info),'format')
        check(len(blob)==info['local'] and len(raw)==info['size'] and sha(raw)==info['sha'],'bytes')
        for k in ('start','size','sha','actions'):
            check(info[k]==rec[k],'public manifest')
        for entry in (info,rec):
            cost=entry['cost']
            check(all(isfinite(q) and q>=0 for q in cost.values()),'telemetry')
        actions=0
        for idx,saved in enumerate(data,j):
            mode,x,y=saved
            vectors,law,sign,counts=episode(idx,saved)
            label=('training' if idx<10000 else 'held')+'_'+mode
            z=metrics.setdefault(label,Counter())
            n=sum(len(a)+len(b)+1 for a,b in x)
            z.update(investigations=1,flexible=law,negative=int(sign<0),readings=32,
                     resets=32,actions=n,jobs=n-32)
            actions+=n
            (observed if idx<10000 else held).add(vectors)
            for w in vectors:
                s=sum(q!=0 for q in w)
                check(2<=s<=6,'nonzero support')
                z['axes_'+str(s)]+=1
            if mode=='cell':
                cells.append((x,y))
                controls.append((law,counts))
                z['bad_homogeneous']+=sum((sign*(q-y[0])>3)!=bool(n)
                                         for q,n in zip(y[2:14],counts[2:14],strict=True))
                z['constant_catalog']+=int(len(set(counts[2:14]))==1)
                z['no_positive_catalog']+=int(max(counts[2:14])==0)
            else:
                used={(a,b) for l,r in x[:24] for a in l for b in r}
                targets=[(l[0],r[0]) for l,r in x[24:]]
                z['target_reuses_support_pair']+=sum(pair in used for pair in targets)
                z['repeated_target']+=len(targets)-len(set(targets))
        check(actions==info['actions'],'charges')
    check(len(cells)==1050,'cell coverage')
    return cells,controls,dict(splits=metrics,distinct_training=len(observed),
              distinct_held=len(held),shared_vectors=len(observed&held),block_shas=sha([d['sha'] for d in public]))


def values(rule):
    return tuple(int(sum(u*v for u,v in zip(bits,rule[:4]))>=rule[4]) for bits in product((0,1),repeat=4))


@lru_cache(1)
def grammar():
    all_rules=[]
    for w in product(range(4),repeat=4):
        for t in range(sum(w)+2):
            all_rules.append((*w,t))
    # Include redundant always/never clauses. Their shortest representatives
    # are the two zero-weight rules.
    all_rules.sort(key=lambda r:(4-r[:4].count(0),sum(r[:4]),r[4],r[:4]))
    choices={}
    for r in all_rules:
        choices.setdefault(values(r),r)
    return tuple(sorted(choices.values()))


def decode(x,y):
    req=[x[i][0][0] for i in (2,6,10)]
    slot=[z[1][0] for z in x[2:6]]
    labels=(np.asarray(y[2:14])-y[0])*(1 if y[0]>=0 else -1)>3
    a=np.r_[0.,3*labels]
    b=np.r_[y[0],y[2:14]]
    ab=av.head(a,b)
    # Re-evaluate the centered normal equation for the exact float64 archive hash.
    u,v=a-a.mean(),b-b.mean()
    rate=(u@v+(.25 if b[0]>=0 else -.25))/(u@u+.1)
    offset=b.mean()-rate*a.mean()
    check(np.max(np.abs(ab-[offset,rate]))<1e-10,'calibration')
    matches=np.zeros((18,6,8),np.uint8)
    length=[]
    for j,(l,r) in enumerate(x[14:]):
        length.append(len(r))
        for t,c in enumerate(r):
            for i,q in enumerate(l):
                matches[j,t,i]=labels[4*req.index(q)+slot.index(c)]
    return matches,length,offset,rate,y[14:]


def simulate(pairs,length,rules):
    # Evaluate raw coefficient predicates, without the production truth-table encoding.
    size=len(pairs)
    a,b,c,d,h=np.asarray(rules,dtype=np.uint8).T
    old=np.zeros((9,size,len(rules)),np.uint8)
    for t in range(pairs.shape[1]):
        new=np.zeros_like(old)
        active=length[:,None]>t
        for i in range(8):
            v=old[i]
            acc=(pairs[:,t,i,None]*a+(old[i+1]!=v)*b+(new[i]!=v)*c+(v==i)*d)
            new[i+1]=np.where(active,v+(acc>=h),old[i+1])
        old=new
    return old[-1]


def profiles(rows):
    a,m,u,v,t=map(np.asarray,zip(*(decode(x,y) for x,y in rows)))
    counts=simulate(a.reshape(-1,6,8),m.ravel(),grammar()).reshape(len(rows),18,-1)
    price=u[:,None,None]+v[:,None,None]*counts
    def cost(goal):
        return np.sum(np.square(price-goal[:,:,None]),axis=1)/(.18*.18*2)
    return counts,cost(t),cost(np.concatenate((t[-1:],t[:-1])))


def estimate(loss):
    likelihood=np.exp(np.maximum(np.min(loss,axis=1)[:,None]-loss,-700.))
    p=np.ones(len(grammar()))/len(grammar())
    for _ in range(48):
        joint=likelihood*p[None]
        p=(joint/joint.sum(axis=1)[:,None]).sum(axis=0)+.001
        p/=sum_numpy(p)
    return p


def sum_numpy(v):
    return np.sum(v,dtype=np.float64)


def assess(loss,valid,probs,raw):
    def order(i):
        r=grammar()[i]
        return (-probs[i],4-r[:4].count(0),sum(r[:4]),r)
    best=sorted(range(len(probs)),key=order)[:2]
    take=np.asarray(best)
    first=np.argmin(loss[:,take],axis=1)
    actions=dict(rules=[list(grammar()[i]) for i in best],mass=probs.tolist(),
                 fit=float(loss[:,take].min(1).mean()),hold=float(valid[:,take].min(1).mean()),
                 unseen_best=float(valid.min(1).mean()),support=[int(sum(first==i)) for i in range(2)])
    check(canonical(actions)==canonical(raw),'mixture profile')
    return best


def discovery(root,cells,known):
    receipt=json.loads((root/'discovery.json').read_bytes())
    amounts=[profiles(cells[j:j+50]) for j in range(0,len(cells),50)]
    counts,loss,rotate=[np.concatenate(blocks) for blocks in zip(*amounts)]
    check(receipt['losses']==sha(loss.astype('<f8').tobytes()),'all loss profiles')
    check(receipt['grammar']==sha(grammar()) and receipt['profiles']==1050 and
          receipt['work_cells']==1060*18*6*8*150,'work')
    rules=['trained','rotated','flat']
    results={}
    valid=loss[1000:]
    for n in (10,100,1000):
        segment=loss[:n]
        swap=profiles(cells[:10])[2] if n==10 else rotate[:n]
        for arm,data in zip(rules,(segment,swap,np.zeros_like(segment)),strict=True):
            rec=receipt['results'][str(n*10)][arm]
            probs=estimate(data)
            best=assess(segment,valid,probs,rec)
            results[f'{n*10}_{arm}']=dict(rules=rec['rules'],mass=[float(probs[i]) for i in best],
                        held_loss=rec['hold'],support=rec['support'])
            if n==1000 and arm=='trained':
                chosen=best
                last=probs
    groups=Counter()
    for j,(law,answers) in enumerate(known):
        idx=int(np.argmin(loss[j,chosen]))
        label='train' if j<1000 else 'held'
        q=chosen[1-law]
        check(counts[j,:,q].tolist()==answers[14:],'deployed analytical behavior')
        groups[label+'_flexible']+=law
        groups[label+'_ambiguous']+=int(np.array_equal(counts[j,:,chosen[0]],counts[j,:,chosen[1]]))
        groups[label+'_tie']+=int(loss[j,chosen[0]]==loss[j,chosen[1]])
        groups[label+'_wrong']+=int((1-idx)!=law)
        groups[label+'_exact_selected']+=int(np.array_equal(counts[j,:,chosen[idx]],answers[14:]))
    equivalents={}
    for k,i in zip(('Flexible','Queue'),chosen,strict=True):
        ids=np.flatnonzero(np.all(counts==counts[:,:,i,None],axis=(0,1)))
        equivalents[k]=dict(rules=[list(grammar()[q]) for q in ids],
                            mass=float(last[ids].sum()))
    return dict(controls=results,profiles_sha=receipt['losses'],behavior=groups,
                classes=equivalents,distinct_outputs=len({sha(counts[:,:,i].tobytes()) for i in range(150)}))


def pairs_on_axes(rows):
    # Any decoded nested threshold table can be put on the common scale 1..3
    # for requests, 0..3 for slots. This re-encoding uses no private features.
    relabelled=[]
    for x,y in rows:
        a=[x[j][0][0] for j in (2,6,10)]
        b=[q[1][0] for q in x[2:6]]
        ok=((np.asarray(y[2:14])-y[0])*(1 if y[0]>=0 else -1)>3).reshape(3,4)
        left={a[i]:rank+1 for rank,i in enumerate(np.argsort(-ok.sum(1),kind='stable'))}
        right={t:int(ok[:,j].sum()) for j,t in enumerate(b)}
        check(all((left[q]<=right[z])==ok[i,j] for i,q in enumerate(a) for j,z in enumerate(b)),
              'nested calibration')
        relabelled.extend([list(map(left.get,u)),list(map(right.get,v))] for u,v in x[14:])
    return relabelled


def stream(items):
    arr=np.full((len(items),1+max(len(x)+len(y) for x,y in items)),512,dtype=np.int64)
    for j,(x,z) in enumerate(items):
        arr[j,:len(x)]=x
        arr[j,len(x):len(x)+len(z)]=np.asarray(z)+256
    return arr


def run_vm(vm,words):
    init=np.tile(vm.initial,(len(words),1))
    for token in words.T:
        init,result,_=vm.tick(init,token)
    return result


def compile_all(rows):
    bank=grammar()
    check(bank==code.grammar() and len(bank)==150,'truth representatives')
    weights=[[1,2,4,0,0,0,0,0]]*2
    lines=stream(pairs_on_axes(rows))
    amounts=[profiles(rows[i:i+50])[0] for i in range(0,len(rows),50)]
    predicted=np.concatenate(amounts).reshape(-1,150)
    deployments=[]
    sizes=Counter()
    for j,r in enumerate(bank):
        check(values(r)==code.truth(r),'all truth values')
        raw=code.emit(r,weights).dump().encode()
        vm=Machine(raw)
        check(len(vm.initial)==(17 if r[0] else 8),'projection arrangement')
        match=sum(int(op=='gather' and len(args[1])==2050) for op,args in vm.ops)
        check(match==(8 if r[0] else 0),'match gates')
        result=run_vm(vm,lines)
        check(np.array_equal(result,predicted[:,j]),'practice deployment')
        sizes['projection_families']+=int(bool(match))
        for k,n in vm.cost.items():
            sizes[k]=max(sizes[k],n)
        deployments.append((r,sha(raw),vm.cost))
    return dict(peak=sizes,words=len(lines),executions=len(lines)*len(bank),
                graphs=sha(deployments),answers=sha(predicted.tobytes()))


def transition_shape(kind):
    queue=kind=='Queue'
    row=np.arange(1,9)
    all_bits=((np.arange(256)[:,None]>>np.arange(8))&1)
    states=np.minimum(row,np.arange(9)[:,None]) if queue else np.cumsum(all_bits,1)
    old=np.repeat(states,256,axis=0)
    fit=np.tile(all_bits,(len(states),1))
    diag=np.column_stack((np.zeros(len(fit),int),old[:,:7]))
    if queue:
        advance=(fit&(old[:,7,None]==np.arange(8))).sum(1)
        new=np.minimum(row,(old[:,7]+advance)[:,None])
    else:
        new=np.maximum(old,np.maximum.accumulate((diag+1)*fit,1))
    left=np.column_stack((np.zeros(len(fit),int),new[:,:7]))
    keys=8*fit+4*(old!=diag)+2*(left!=diag)+(diag==np.arange(8))
    target=new-diag
    reach={}
    for t,u in zip(keys.ravel(),target.ravel(),strict=True):
        check(reach.setdefault(int(t),int(u))==u,'functional')
    laws=[r for r in grammar() if all(values(r)[i]==b for i,b in reach.items())]
    weights=[[1]+7*[0],[0]*8]
    for r in laws:
        vm=Machine(code.emit(r,weights).dump().encode())
        state=np.tile(vm.initial,(len(fit),1))
        state[:,0]=8
        state[:,1::2]=old
        state[:,2::2]=2*fit-1
        changed,_,_=vm.tick(state,np.full(len(fit),256))
        check(np.array_equal(changed[:,1::2],new) and np.array_equal(changed[:,::2],state[:,::2]),
              'abstract progress')
        _,out,_=vm.tick(changed,np.full(len(fit),512))
        check(np.array_equal(out,new[:,-1]),'terminal')
    return dict(signatures=sorted(reach),equations=laws,updates=len(fit)*len(laws))


def lesions(k,r):
    lists=[list(w) for j in range(1,5) for w in product((0,1,3),repeat=j)]
    words=sorted(([a,b] for a in lists for b in lists),key=lambda t:len(t[0])+len(t[1]))
    data=stream(words)
    weight=[[1,1]+[0]*6]*2
    raw=code.emit(r,weight).dump().encode()
    baseline=run_vm(Machine(raw),data)
    by_truth={values(q):q for q in grammar()}
    edits={}
    for i,u in enumerate(r[:4]):
        if not u:
            continue
        modified=list(r)
        modified[i]=0
        alt=by_truth[values(modified)]
        after=run_vm(Machine(code.emit(alt,weight).dump().encode()),data)
        ids=np.flatnonzero(baseline!=after)
        check(len(ids)>0,'inert edge')
        pos=int(ids[0])
        expected=av.count(k,words[pos],av.eligibility(weight))
        check(expected==baseline[pos],'analytic witness')
        edits[i]=dict(case=words[pos],correct=expected,cut=int(after[pos]),differences=len(ids))
    return edits


def run(root,folder):
    rows,known,meta=read(root,folder)
    info=discovery(root,rows,known)
    reached={k:transition_shape(k) for k in ('Flexible','Queue')}
    cuts={}
    for k,part in reached.items():
        check([list(r) for r in part['equations']]==info['classes'][k]['rules'],'observed and structural')
        cuts[k]=lesions(k,part['equations'][0])
    return dict(practice=meta,discovery=info,transitions=reached,cuts=cuts,
                execution=compile_all(rows))


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else BASE.parent/'work/.cache/allot/practice'
    print(json.dumps(run(BASE,path),indent=2,sort_keys=True))
