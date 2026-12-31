"""Replay the paid-only conventional searches, including all support scores and tie decisions."""
import ctypes
import json
import os
from functools import lru_cache
from itertools import permutations
import numpy as np
if __package__:
    from .read_tapes import archive, args, check, display, pack, sha, verify
else:
    from read_tapes import archive, args, check, display, pack, sha, verify

P=np.asarray(list(permutations(range(8))),dtype='u1')
K=len(P)
B=1<<np.arange(8)
F=None
if os.environ.get('ASSORTMENT_READ_MASKS'):
    F=ctypes.CDLL(os.environ['ASSORTMENT_READ_MASKS']).overlap
    F.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_int]
    F.restype=None


@lru_cache(None)
def best(m):
    # For each ranking find its earliest element drawn from m.
    winners=np.zeros(K,'u1')
    for col in P.T[::-1]:
        winners=np.where((m>>col)&1,col,winners)
    return winners


def choices(x):
    def sticky(w):
        v=best(w[0])
        for m in w[1:]:
            v=np.where((m>>v)&1,v,best(m))
        return v
    return np.stack(([best(w[-1]) for w in x],[sticky(w) for w in x]))


def gain(bits,open_bins):
    active=np.ascontiguousarray(open_bins@B,dtype='u1')
    if F is None:
        return np.sum(bits&active[:,None]!=0,axis=0,dtype='u1')
    check(bits.dtype==np.uint8 and bits.flags.c_contiguous and bits.shape==(len(active),K))
    z=np.empty(K,dtype='u1')
    F(bits.ctypes.data,active.ctypes.data,z.ctypes.data,len(active),K)
    return z


def votes(w,y,q):
    a=np.zeros((len(w),8),int)
    for col in w[:,q].T:
        a[np.arange(len(a)),col]+=1
    return a


def count(counts,y):
    return int(6*len(y)-np.abs(counts-y).sum()//2)


def improve(w,bits,y,seed):
    state=seed.copy()
    score=count(votes(w,y,state),y)
    log=[]
    for _ in range(4):
        begin=score
        for seat in range(6):
            if score==6*len(y):
                return score,state,log
            other=votes(w,y,np.delete(state,seat))
            gains=gain(bits,y>other)
            prev=int(state[seat])
            idx=int(np.argmax(gains))
            if gains[idx]==gains[prev]:
                idx=prev
            state[seat]=idx
            score=count(votes(w,y,state),y)
            check(score==int(np.minimum(other,y).sum()+gains[idx]))
            log.append([seat,prev,idx,score,sha(gains.tobytes())])
        if begin==score:
            break
    return score,state,log


def scores(w,y,idx):
    # Add candidate seats one by one until a requested bin count is exhausted.
    need=np.broadcast_to(y,(len(idx),*y.shape)).copy()
    seats=np.arange(len(idx))[:,None]
    trials=np.arange(len(w))
    for col in idx.T:
        need[seats,trials,w[:,col].T]-=1
    return 6*len(y)-np.abs(need).sum(axis=(1,2))//2


def replay(x,responses):
    y=display(np.array(responses),-responses[0].index(6))
    n=len(y)
    w=choices(x)
    methods={'old':([0,P[[0]*6].tolist()],{'trials':1})}
    single=np.take_along_axis(y,w[0],axis=1).sum(0)
    j=int(single.argmax())
    common=[0,P[[j]*6].tolist()]
    head=dict(trials=K,direct=j,hits=int(single[j]),single=sha(single.astype('<i4').tobytes()))
    methods['one']=(common,head)
    modes=[]
    for k,table in enumerate(w):
        possible=np.bitwise_or.reduce(np.uint8(1)<<table,axis=1)
        if any(a&b!=b for a,b in zip(possible,(y>0)@B)):
            continue
        if k==0 and len({(m[-1],tuple(a)) for m,a in zip(x,y)})!=len({m[-1] for m in x}):
            continue
        modes.append(k)
    for m,seed in (('random',517107+n),('library',815201)):
        idx=np.random.default_rng(seed).integers(K,size=(2048,6))
        a=np.column_stack([scores(t,y,idx) for t in w])
        journal=dict(head,seed=seed,trials=K+a.size,votes=sha(a.astype('<i4').tobytes()))
        j,k=divmod(int(np.argmax(a)),2)
        if a[j,k]>head['hits']:
            methods[m]=([k,P[idx[j]].tolist()],dict(journal,hits=int(a[j,k])))
        else:
            methods[m]=(common,journal)
    top=common
    trial=dict(journal,modes=modes,starts=[])
    for k in modes:
        bits=np.ascontiguousarray(np.uint8(1)<<w[k])
        for j in sorted(range(len(idx)),key=lambda j:(-a[j,k],j))[:8]:
            z,selected,moves=improve(w[k],bits,y,idx[j])
            trial['starts'].append([k,j,int(a[j,k]),moves])
            trial['trials']+=K*len(moves)
            if z>trial['hits']:
                trial['hits']=z
                top=[k,P[selected].tolist()]
    methods['climb']=(top,trial)
    return methods


def audit(root,d):
    tapes=archive(root,'buy-'+d)
    fits=archive(root,'base-'+d)
    count=edits=trials=0
    seals=[]
    for t,r in zip(tapes,fits):
        verify(d,t)
        check(t['sha']==r['sha'])
        for n,suf in ((16,''),(32,'-cold')):
            out=replay(t['x'][:n],t['y'][:n])
            for name,(spec,log) in out.items():
                v=r['arms'][name+suf]
                work=v['work'].copy()
                if name!='old':
                    charge=work.pop('table')
                    check(charge==r['arms']['one'+suf]['work']['table'])
                    check(v['cost']['cpu']>=charge['cpu'] and v['cost']['kib']>=charge['kib'])
                check(v['spec']==spec and work==log,(t['g'],t['k'],n,name))
                count+=1
                trials+=log['trials']
                edits+=sum(len(z[3]) for z in log.get('starts',[]))
                seals.append(sha([spec,log]))
    return dict(releases=count,trials=trials,edits=edits,choices=sha(seals))


if __name__=='__main__':
    a=args()
    print(json.dumps({d:audit(a.root,d) for d in a.schedules},indent=2,sort_keys=True))
