"""Integer certificates of a frozen-fit obstruction. Only the evaluator sees clone labels."""
import base64,lzma,json,sys,time,resource
from pathlib import Path
from itertools import product,permutations
from random import Random
from collections import Counter
import numpy as np
from work.route import canonical,commit_once,digest
from lab.graph import check
from .host import port,detail,goals,font

SCAN = ('1100001101111110','0011111111100001')
RES = Path(__file__).with_name('rank.json.xz.b64')


def prefix(ask):
    x = [[0],[1],[0]*16,[1]*16]
    y = [ask(w) for w in x]
    a = int(abs(y[2])>=16*abs(y[0])-8)
    for g in range(1,13):
        w = [int(i<8)+int(c)*2*g for i,c in enumerate(SCAN[a])]
        x.append(w)
        y.append(ask(w))
    check(set(t//2 for w in x for t in w)==set(range(13)))
    return x,y


def domain(key,kind):
    _,edges,abc,s = font(key,kind)
    q = goals(key)
    tap = prefix(port((kind,edges,abc,s)))
    data = []
    for suffix in permutations(edges[13:]):
        spec = kind,edges[:13]+list(suffix),abc,s
        check(prefix(port(spec))==tap)
        data.append([s*detail(spec,w)[1] for w in q])
    return tap, np.array(data,np.int64),np.array([[len(w) for w in q],[sum(t%2 for t in w) for w in q]])


def minors(m):
    # Entries <= 816. 4! * 816**4 * 151 fits signed int64.
    check(m.dtype==np.int64 and np.max(np.abs(m))<=816)
    cof = np.empty_like(m)
    for i,j in product(range(4),repeat=2):
        a,b,c = np.delete(np.delete(m,i,1),j,2).transpose(1,2,0)
        cof[:,i,j] = (-1)**(i+j)*(a[0]*(b[1]*c[2]-b[2]*c[1])
                           -a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]))
    det = (cof[:,0]*m[:,0]).sum(axis=1)
    return cof,det


def valid(m,r):
    cof,det = minors(m)
    signs = np.array([[1,*s] for s in product([-1,1],repeat=r-1)])
    worst = np.abs(signs@cof[:,4-r:]).sum(axis=2).max(axis=1)
    return 151*worst < 100*np.abs(det)


def certify(y,z,r,seed):
    rng = Random(seed)
    order = rng.sample(range(120),120)
    groups = []
    for h in range(0,120,r):
        rows = order[h:h+r]
        mat = np.concatenate([z,y[rows]]) if r==2 else y[rows]
        cols = np.array([rng.sample(range(128),128) for _ in range(16)]).reshape(-1,4)
        ok = valid(mat[:,cols].transpose(1,0,2),r)
        used = set()
        accepted = []
        for w in cols[ok].tolist():
            if used.isdisjoint(w):
                used.update(w)
                accepted.append(w)
        groups.append([rows,accepted])
    return groups


def unit(key,kind):
    tap,y,z = domain(key,kind)
    def conflicts(column):
        a = Counter(column.tolist())
        return len(column)-max(a[t]+a[t+1]+a[t+2] for t in a)
    early = [conflicts(column) for column in y.T]
    pairs,free = [certify(y,z,r,key*100+r+10*(kind=='Fuse')) for r in (2,4)]
    rec = dict(key=key,kind=kind,prefix=tap,truth=digest(canonical(y.tolist())),early=early,
               pairs=pairs,free=free)
    s = dict(key=key,kind=kind,distinct=len(set(permutations(font(key,kind)[1][13:]))),early=sum(early),
             pairs=sum(len(q) for _,q in pairs),free=sum(len(q) for _,q in free))
    return rec,s


def read():
    return json.loads(lzma.decompress(base64.b64decode(RES.read_bytes())))


if __name__=='__main__':
    t = time.process_time()
    rows,summary = zip(*(unit(g,k) for g in range(61200,61208) for k in ('Touch','Fuse')))
    data = canonical(rows)
    if len(sys.argv)>1:
        check(sys.argv[1]=='save')
        commit_once(RES,base64.encodebytes(lzma.compress(data)))
    else:
        check(canonical(read())==data)
    print(canonical(dict(cells=120*128,rows=summary,sha=digest(data))).decode())
    print(time.process_time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
