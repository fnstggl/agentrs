"""Re-score initial lists, all retained one-edit neighbors and first ties."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
if __package__:
    from . import read_pages as p
else:
    import read_pages as p

check=p.check
BASE=('old','one','library','random','climb')


def native(path):
    lib=ct.CDLL(str(path.resolve()))
    lib.votes.restype=ct.c_int
    lib.votes.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    return lib


@lru_cache(None)
def bank(seed):
    words=p.rng(seed).integers(6,size=(2048,18)).tolist()
    return tuple((b,*w) for w in words for b in (0,1))


def perturb(prev,visited):
    for _,word in prev:
        for j in (*range(1,19),0):
            for u in range(6 if j else 2):
                trial=word[:j]+(u,)+word[j+1:]
                if trial not in visited:
                    visited.add(trial)
                    yield trial


def counts(y,out):
    n=np.bincount(((y-out)%4).ravel(),minlength=4)
    return list(map(int,n))


def score(lib,x,y,pool):
    a=p.inputs(x).astype(np.int32)
    b=np.ascontiguousarray(y,dtype=np.int32)
    c=np.array(pool,dtype=np.uint8)
    check(c.shape==(len(pool),19) and np.all(c[:,0]<2) and np.all(c[:,1:]<6),'syntax')
    check(b.shape==(len(x),2) and a.shape==(len(x),14) and
          np.all((a>=0)&(a<256)) and a.flags.c_contiguous,'dimensions')
    v=np.zeros((len(c),4),np.int32)
    check(lib.votes(len(x),len(c),*[w.ctypes.data for w in (a,b,c,v)])==len(c) and
          np.all(v.sum(axis=1)==b.size),'coverage')
    for w,q in zip((pool[0],pool[-1]),(v[0],v[-1])):
        check(counts(y,p.forecast([w[0],list(w[1:])],x))==q.tolist(),'direct replay')
    return v


def correct(arm,winner,record):
    check(arm['spec']==winner and p.pack(arm['work'])==p.pack(record),'fit receipt')


def audit(lib,t,fit,c):
    check(set(fit['arms'])=={v+z for v in BASE for z in ('','-cold')} and
          fit['sha']==t['sha'],'membership')
    for n,suffix in ((16,''),(32,'-cold')):
        x=np.array(t['x'][:n])
        y=np.array(t['y'][:n])
        opt=fit['arms']
        choices=[[0,[]]]+[[0,[i]] for i in range(6)]
        votes=[counts(y,p.forecast(w,x)) for w in choices]
        j=max(range(len(votes)),key=lambda i:max(votes[i]))
        best=max(votes[j])
        correct(opt['old'+suffix],choices[0],dict(trials=1))
        correct(opt['one'+suffix],choices[j],dict(trials=7,controls=votes))
        c.update(prefixes=1,control_trials=29)
        for seed in (767952,374019+n):
            tag='library' if seed==767952 else 'random'
            candidates=bank(seed)
            visited=set(candidates)
            work=dict(controls=votes,trials=7,rounds=[],seed=seed,
                      duplicates=len(candidates)-len(visited))
            leaderboard=[]
            winner=choices[j]
            for turn in range(9):
                a=score(lib,x,y,candidates)
                work['trials']+=len(a)
                leaderboard.extend(zip(a.max(axis=1).tolist(),candidates))
                leaderboard.sort(key=lambda t:-t[0])
                leaderboard=leaderboard[:8]
                peak,member=leaderboard[0]
                if peak>best:
                    winner=[member[0],list(member[1:])]
                digest=p.sig(a.astype('<i4').tobytes())
                work['rounds'].append(dict(votes=digest,n=len(a),best=leaderboard.copy()))
                c.update(tables=1,word_scores=len(a),voted_endpoints=len(a)*y.size)
                if turn==0:
                    correct(opt[tag+suffix],winner,work)
                    if tag=='random':
                        break
                if max(best,peak)==2*n or turn==8:
                    break
                candidates=list(perturb(leaderboard,visited))
                if not candidates:
                    break
            if tag=='library':
                correct(opt['climb'+suffix],winner,work)
                c.update(climb_rounds=len(work['rounds'])-1)
            c.update(logged_word_scores=(work['trials']-7)+(4096 if tag=='library' else 0))


def run(root,lib):
    result={}
    for b in p.BUYERS:
        cnt=Counter()
        for tape,fit in zip(p.read(root,'buy-'+b),p.read(root,'base-'+b),strict=True):
            try:
                audit(lib,tape,fit,cnt)
            except Exception as err:
                raise ValueError((b,tape['g'],tape['k'])) from err
        result[b]=cnt
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib',type=Path)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    args=ap.parse_args()
    print(p.pack(run(args.root,native(args.lib))).decode())
