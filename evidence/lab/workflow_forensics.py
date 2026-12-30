"""Post-hoc diagnostic on public development transcripts only.

Never import from a buyer or reader. The ambiguity witness uses hidden host
information AFTER deployment and is a lower bound, not an oracle for training.
"""
import sys,json
from pathlib import Path
from itertools import product,permutations
from collections import Counter,deque
from random import Random
from .workflow import (Prior,calibrate,extend,ROOT,encode,recover,finish,compile_machine,view)
from .workflow_verify import device,catalog,_fit
from .run import digest

def difference(left,right):
    """One shortest observable separation, or None iff equal for all words."""
    g,l=left
    t,u=right
    todo=deque([(0,0,())])
    seen=set()
    while todo:
        i,j,w=todo.popleft()
        if (i,j) in seen:continue
        seen.add((i,j))
        if l[i]!=u[j]:return w
        for a,(s,v) in enumerate(zip(g[i],t[j],strict=True)):
            todo.append((s,v,w+(a,)))
    return None

def latent(seed,k,book):
    # Independently replay host draws and require all-word equality.
    n=5 if k=='branch' else 4
    r=Random(f'workstation/edges/{k}/{seed}')
    roles=[(0,1,2,Random(f'activation/{seed}').randrange(3))]+r.sample(book,n-1)
    graph=[(0,0,0,1)]
    for i in range(1,n):
        tail=[0,i,r.randrange(n)]
        if k=='branch':tail=[r.randrange(n) for _ in range(3)]
        a=[(i+1)%n]+tail
        r.shuffle(a)
        graph.append(tuple(a))
    return tuple(zip(graph,roles))

def ambiguity(base,m,d,truth,k):
    # All possible changes to ONE routing row, preserving the original
    # support, role assignments, number of modes, and all recorded answers.
    # Test every word (including reset and all intermediate displays).
    best=None
    n=len(m)
    seq=[encode(base,row) for row in d]
    for i in range(1,n):
        next_state=(i+1)%n
        possible=(product(range(n),repeat=4) if k=='branch' else
                  sorted({q for a in range(n) for q in permutations((next_state,0,i,a))}))
        for dest in possible:
            if next_state not in dest or dest==m[i][0]:continue
            alt=m[:i]+((dest,m[i][1]),)+m[i+1:]
            def accepts(w):
                s=0
                for a,x in w:
                    if alt[s][1][a]!=x:return False
                    s=alt[s][0][a]
                return True
            if not all(accepts(w) for w in seq):continue
            prog=compile_machine(base,alt)
            w=difference(prog,truth)
            if w is None:continue
            if best is None or len(w)<len(best['probe']):
                assert all(view(prog,z)==tuple(y) for z,y in d)
                best=dict(row=i,original=m[i][0],alternative=dest,probe=w,
                          expected=view(truth,w),counterfactual=view(prog,w))
    return best

def audit(r,v,p,h):
    seed,k=r['seed'],r['kind']
    book=catalog(h)[int(k=='foreign')]
    b,t,_=device(seed,k,book)
    truth=(t['graph'],t['labels'])
    d=r['data'][:16]
    base=calibrate(b,d[:8])
    m=latent(seed,k,book)
    assert difference(compile_machine(base,m),truth) is None
    pool=[(ROOT,0.)]
    bill=Counter()
    for i,z in enumerate(d):
        pool=extend(pool,[encode(base,z)],p,bill) if pool else []
        if i>=8:
            if not pool:pool=recover(base,d[:i+1],p,bill,384,'diverse')
            assert digest(pool)==r['events'][i-8]['after']
    g=r['graphs']['live']
    actual=(g,_fit(g,d))
    witness=difference(actual,truth)
    assert (witness is None)==v['scores']['live']['16'][1]
    pre=[]
    post=[]
    for j,(partial,c) in enumerate(pool):
        z=compile_machine(base,finish(partial,p))
        if j==0:assert z[0]==g
        if difference(z,truth) is None:pre.append(j)
        if difference((z[0],_fit(z[0],d)),truth) is None:post.append(j)
    if witness is None:why='solved'
    elif not pool:why='empty_pool'
    elif 0 in pre:why='lost_at_refit'
    elif post:why='lower_rank_exact'
    elif pre:why='other_exact_only_before_refit'
    else:why='no_exact_default_completion'
    alt=ambiguity(base,m,d,truth,k)
    return dict(seed=seed,kind=k,why=why,ambiguity=alt,
                size=len(pool),pre=pre,post=post,wrong_word=witness,
                correct=None if witness is None else view(truth,witness),
                predicted=None if witness is None else view(actual,witness))

def run(root,h):
    z,*rows=map(json.loads,(root/f'wf{h}.jsonl').read_text().splitlines())
    verified=list(map(json.loads,(root/f'verified{h}.jsonl').read_text().splitlines()))
    p=Prior(z['counts'])
    with (root/f'why{h}.jsonl').open('x') as handle:
        for r,v in zip(rows,verified,strict=True):
            assert r['seed']==v['seed'] and r['kind']==v['kind']
            if r['kind'] not in ('keep','relabel'):
                print(json.dumps(audit(r,v,p,h),separators=(',',':')),file=handle,flush=True)

def summarize(root):
    q={}
    for h in range(8):
        rows=list(map(json.loads,(root/f'why{h}.jsonl').read_text().splitlines()))
        assert [(z['seed'],z['kind']) for z in rows]==[(52000000+100*h+i,k) for i in range(8) for k in ('loop','branch','foreign')]
        for z in rows:
            c=q.setdefault(z['kind'],Counter())
            c[z['why']]+=1
            if z['ambiguity']:
                c['ambiguous']+=1
                c['ambiguous_wrong']+=int(z['why']!='solved')
                c['probe_at_most_ten']+=int(len(z['ambiguity']['probe'])<=10)
            c['has_exact_after_refit']+=int(bool(z['post']))
    return q
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    root=Path(sys.argv[1])
    if len(sys.argv)>2:run(root,int(sys.argv[2]))
    else:print(json.dumps(summarize(root),indent=2))
