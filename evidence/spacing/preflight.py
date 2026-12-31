"""Evaluator side only. Recurrence, observability and enumerated small cases."""
from itertools import permutations,product
from pathlib import Path
from random import Random
from time import process_time
import resource,sys
import numpy as np
from lab.spacing import build,features,fit,predict,score,check
from .host import KINDS,detail,font,charges,goals,port
from work.route import canonical,commit_once,digest


def witness(key):
    edges = font(key,'Touch')[1]
    self_join = next(2*i for i,x in enumerate(edges) if x//3==x%3)
    plain = next(2*i for i,x in enumerate(edges) if x//3!=x%3)
    q = goals(key)
    # The pair ends in the same symbol. Weight is zero throughout.
    x = [[0],[1],[self_join]*2,[plain,self_join],[self_join]*3]
    if edges[plain//2]%3==edges[self_join//2]//3:
        plain = next(2*i for i,y in enumerate(edges) if y%3!=edges[self_join//2]//3)
        x[3] = [plain,self_join]
    rows = {}
    for kind in KINDS:
        spec = font(key,kind)
        vm = build(kind,edges)
        raw = vm.dump()
        z = features(raw,x+q)
        truth = []
        for i,w in enumerate(x+q):
            counts,y = detail(spec,w)
            check(counts==tuple(z[i]))
            truth.append(y)
        exact = predict(z,np.array(spec[2])*[1,1,-1]*spec[3]/8,spec[3])
        check(exact.tolist()==truth and not np.any(np.abs(-exact-truth)<=1))
        y = [port(spec)(w) for w in x]
        check(truth[:5]==y and np.array_equal(z[:5],features(raw,x,True)))
        w = fit(z[:5],y)
        row = dict(y=y,rank=int(np.linalg.matrix_rank(z[:5])),nodes=len(vm.ops),
                   cells=len(vm.initial),bytes=len(raw),graph=digest(raw.encode()),
                   truth=digest(canonical(truth)),exact=len(q),wrong=0,
                   refit=score(predict(z[5:],w,spec[3]),truth[5:]))
        if kind in KINDS[3:]:
            base = features(build('Keep').dump(),x)
            check(tuple(base[2])==tuple(base[3]) and row['rank']==3 and abs(y[2]-y[3])>=2)
        rows[kind] = row
    a,b = [rows[k]['y'] for k in KINDS[3:]]
    check(a[:4]==b[:4] and abs(a[4]-b[4])>=2)
    return dict(key=key,lines=x,charges=charges(x),rows=rows)


def classes():
    # A simultaneous permutation preserves the directed compatibility relation.
    perm = np.array([[3*p[i//3]+p[i%3] for i in range(9)]
                     for p in permutations(range(3))],np.int8)
    all_edges = np.array(list(permutations(range(9))),np.int8)
    keep = np.ones(len(all_edges),bool)
    for p in perm[1:]:
        diff = all_edges-p[all_edges]
        keep &= diff[np.arange(len(diff)),(diff!=0).argmax(axis=1)]<0
    check(keep.sum()==60480)
    return all_edges[keep]


def enumerate_small(key,edges):
    r = Random(87000+key)
    x = [[0],[1]]+[[r.randrange(18) for _ in range(16)] for _ in range(30)]
    w = np.array(x[2:])
    g = w//2
    bold = (w%2).sum(axis=1)
    counts = {}
    for k in KINDS[3:]:
        arr = []
        for word in g:
            match = edges[:,word[:-1]]%3==edges[:,word[1:]]//3
            if k=='Fuse':
                for i in range(1,match.shape[1]):
                    match[:,i] &= ~match[:,i-1]
            arr.append(match.sum(axis=1))
        counts[k] = np.array(arr,dtype=np.uint8)
    table = {}
    for kind in KINDS[3:]:
        _,_,abc,sign = font(key,kind)
        p = list(range(9))
        Random(key).shuffle(p)
        spec = (kind,p,abc,sign)
        y = np.abs([port(spec)(word) for word in x])
        scales = np.array([(a,b,c) for a,b,c in product(range(80,113),range(8,25),range(16,33))
                           if (a+4)//8==y[0] and (a+b+4)//8==y[1]])
        # Each scale requires a unique j on each remaining row since C>=16.
        a,b,c = scales.T
        steps = 16*a+bold[:,None]*b+4
        j = (steps-8*y[2:,None])//c
        ok = ((steps-c*j)//8==y[2:,None]) & (j>=0) & (j<16)
        report = {}
        for m in [14,30]:
            possible = ok[:m].all(axis=0)
            codes, mult = np.unique(j[:m,possible].T.astype('u1'),axis=0,return_counts=True)
            targets = {v.tobytes():int(n) for v,n in zip(codes,mult)}
            laws = {}
            for k,data in counts.items():
                sizes = [targets.get(t.tobytes(),0) for t in data[:m].T]
                laws[k] = [int(np.count_nonzero(sizes)),sum(sizes)]
            check(laws[kind][0]>0)
            report[m+2] = dict(scales=int(possible.sum()),codes=len(codes),laws=laws)
        table[kind] = dict(y=y.tolist(),report=report)
    return dict(key=key,x=x,charges=charges(x),cases=table)


def controls():
    # Settle width at two distinct weights. Constant installed prior solves its own font.
    x = [[0],[1]]
    oracle = ('Keep',list(range(9))*2,(96,16,24),1)
    altered = ('Keep',oracle[1],(96,24,24),1)
    y,v = [[port(s)(w) for w in x] for s in (oracle,altered)]
    check(y[0]==v[0] and y[1]!=v[1])
    q = goals(61599)
    hits = score(predict(features(build('Keep').dump(),q),fit([],[]),1),
                 [detail(oracle,w)[1] for w in q])
    check(hits[:2]==[128,128])
    # Either of two neighbors in isolation says nothing about their break.
    t = ('Touch',oracle[1],oracle[2],1)
    u = ('Touch',[1,0]+oracle[1][2:],oracle[2],1)
    responses = [[port(s)(w) for w in ([0],[2],[0,2])] for s in (t,u)]
    check(responses[0][:2]==responses[1][:2] and responses[0][2]!=responses[1][2])
    return dict(singletons=[y,v],joint=responses,stop=hits)


def run():
    small = classes()
    return dict(controls=controls(),assignments=len(small),
                small=[enumerate_small(i,small) for i in (61500,61501)],
                cases=[witness(i) for i in range(61200,61208)])


if __name__=='__main__':
    t = process_time()
    result = run()
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(result)+b'\n')
    print(digest(canonical(result)),process_time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for a in result['small']:
        print(a['key'],[v['report'] for v in a['cases'].values()])
