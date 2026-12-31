"""Independent 12-way bridge enumeration and Isolate decision check."""
from itertools import permutations
import argparse,ctypes as ct,json
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from . import read_pages as p,read_buy
else:
    import read_pages as p,read_buy
check=p.check
TABLE=np.array(list(permutations(range(4))),dtype=np.uint8)


def decode(v):
    out=[]
    for i in range(18):
        v,t=divmod(v,6)
        out.append(t)
    check(not v,'unpack')
    return out[::-1]


def native(path):
    lib=ct.CDLL(str(path.resolve()))
    ptr=ct.c_void_p
    lib.support.argtypes=[ptr,ptr,ct.c_int,ct.c_uint32,ptr,ptr,ptr]
    lib.support.restype=ct.c_int
    return lib


def support(lib,tapes):
    x=np.array(tapes[0]['x'])
    goals=[]
    for t in tapes:
        read_buy.verify(t,'isolate')
        check(np.array_equal(x,t['x']),'shared pages')
        q=((np.array(t['y'])[3:16]-t['y'][0][0])%4).tolist()
        if q not in goals:
            goals.append(q)
    a=np.ascontiguousarray(x[3:16,1,1:],'u1')
    b=np.array(goals,'u1')
    n=len(goals)
    check(a.shape==(13,24) and b.shape==(n,13,2) and 0<n<=5,'isolation')
    slots=16384
    ids=np.zeros((n,slots),'u8')
    counts=np.zeros(n,'u4')
    scans=np.zeros(n,'u8')
    status=lib.support(a.ctypes.data,b.ctypes.data,n,slots,ids.ctypes.data,
                       counts.ctypes.data,scans.ctypes.data)
    check(status==0 and int(scans.max())<2**32,('enumeration incomplete',status))
    result={}
    for q,row,c,steps in zip(goals,ids,counts,scans,strict=True):
        words=[decode(int(key)) for key in np.sort(row[:c])]
        check(len(set(map(tuple,words)))==c,'duplicated long word')
        for w in words:
            check(p.forecast([0,w],x[3:16]).tolist()==q,'bridge')
        result[p.sig(q)]=dict(scans=int(steps),words=words)
    return result


def build(root,lib):
    t=p.read(root,'buy-isolate')
    return [support(lib,t[i:i+5]) for i in range(0,len(t),5)]


def evidence(t,block,n):
    h=t['y'][0][0]
    thread=int(t['y'][2][0]!=h)
    offset=(np.array(t['y'][:n])-h)%4
    check(offset[:2].tolist()==[[0,1],[1,2]] and
          offset[2].tolist()==([2,2] if thread else [0,1]),'openings')
    witnesses=block[p.sig(offset[3:16].tolist())]['words']
    # Short cases are disjoint raw hypotheses even if they share endpoints.
    candidates=[]
    if not thread:
        candidates=([[]] if h<2 else [])+[[i] for i in range(6)]
    result=[]
    comparisons=0
    for w in candidates+witnesses:
        pred=p.forecast([thread,w],t['x'][:n])
        neq=np.any(pred!=offset,axis=1)
        if len(w)==18:
            check(not neq[:16].any(),'bridge soundness')
            comparisons+=int(np.argmax(neq[::-1]))+1 if neq.any() else n-3
        if not neq.any():
            result.append(w)
    check(result,'empty support')
    mass=[{0:4*6**18,1:6**17,18:1}[len(w)] for w in result]
    return dict(h=h,thread=thread,words=result,mass=mass,bridges=len(witnesses),rows=comparisons)


def examiner(gen,n,depth):
    # The first half comprises permutations, indexed lexicographically.
    pages=gen.integers(4,size=(n,depth,6,4),dtype=np.uint8)
    pages[:n//2]=TABLE[gen.integers(len(TABLE),size=(n//2,depth,6))]
    return pages


def projections(pages,words,root):
    """Transform entire maps, apply roots only after all references."""
    shape=pages.shape
    fields=pages.reshape(-1,6,4)
    idx=np.arange(len(fields))[:,None]
    out=[]
    for word in words:
        f=np.broadcast_to(np.arange(4),(len(idx),4))
        for j in word:
            f=fields[idx,j,f]
        full=f.reshape(shape[0],shape[1],4)
        a=root
        for j in range(shape[1]):
            a=full[np.arange(shape[0])[:,None],j,a]
        out.append(a)
    return np.array(out)


def choose(e):
    w,weights=e['words'],e['mass']
    peak=max(weights)
    if peak*2>=sum(weights):
        return weights.index(peak),dict(scenarios=0,reason='majority or tie',lookups=0)
    gen=p.rng(593017971)
    n=min(8192,2*(196608//len(w)))
    d=4 if e['thread'] else 1
    pages=examiner(gen,n,d)
    roots=gen.integers(4,size=n,dtype=np.uint8)
    out=projections(pages,w,roots[:,None])[:,:,0]
    # Sum pairwise counts of equal final forecasts before weighting.
    votes=[sum(int(mass)*int(np.sum(cand==other)) for other,mass in
               zip(out,weights,strict=True)) for cand in out]
    return votes.index(max(votes)),dict(scenarios=n,reason='conditional agreement',
                lookups=n*d*sum(map(len,w)),votes=votes)


def distinct(e):
    words=e['words']
    if len(words)==1:
        return dict(witness=None,checked_pages=0,distinct_at_least=1)
    n=256
    pages=examiner(p.rng(361472011),n,1)
    out=projections(pages,words,np.arange(4))
    found=None
    for i in range(1,len(words)):
        if np.any(out[i]!=out[0]):
            row,start=map(int,np.argwhere(out[i]!=out[0])[0])
            page=[start]+pages[row].ravel().tolist()
            dest=[int(v[row,start]) for v in (out[0],out[i])]
            # A one-page discrepancy extends to a legal paid pair by
            # prepending an identity with the same start.
            probe=[[[start]+p.IDENTITY,page]]
            for j,pos in zip((0,i),dest):
                check(p.forecast([e['thread'],words[j]],probe)[0,0]==pos,'separator')
            found=dict(a=words[0],b=words[i],page=page,destinations=dest)
            break
    return dict(witness=found,distinct_at_least=len(set(a.tobytes() for a in out)),
                checked_pages=n,lookups=n*4*sum(map(len,words)))


def verify_merge(e,b):
    longs=sum(len(w)==18 for w in e['words'])
    check(b['prefixes']==b['suffixes']==6**9 and b['generation_passes']==2 and
          b['affine_steps']==4*sum(6**j for j in range(1,10)) and b['lanes_per_step']==26
          and b['table_bytes']==16*6**9 and b['observed_long']==b['saved_long']==longs
          and b['exhausted']==1 and b['storage_limit']==2048 and b['bridges']==e['bridges']
          and b['verification_rows']==e['rows'] and b['paid_lookups']==36*e['rows']
          and b['bridges']<=b['comparisons']<=b['comparison_limit']==50000000
          and b['bridges']<=b['bridge_limit']==1000000,'join ledger')


def validate(t,fit,n,e):
    chosen,rule=choose(e)
    diag=distinct(e)
    suffix='-cold' if n==32 else ''
    a=fit['arms']['join'+suffix]
    twin=fit['arms']['identity'+suffix]
    check(all(v==twin[k] for k,v in a.items() if k!='cost'),'identical rerun')
    b=a['work']
    expected=dict(thread=e['thread'],offset=e['h'],short=[w for w in e['words'] if len(w)<18],
                  short_trials=7*(1-e['thread']),short_row_bound=7*(n-3)*(1-e['thread']),
                  complete=True,full_bank=True,fallback=False,selected=chosen,decision=rule,
                  candidates=e['words'],mass=e['mass'],count=len(e['words']),
                  long_count=sum(len(w)==18 for w in e['words']),**diag)
    for k,v in expected.items():
        check(p.pack(b[k])==p.pack(v),('candidate support or selection',k))
    check(a['spec']==[e['thread'],e['words'][chosen]],'release')
    verify_merge(e,b)
    ref,h=p.source(t['g'],t['k'])
    check(ref[1] in e['words'] and ref[0]==e['thread'] and h==e['h'],'support omission')
    return diag


def run(root,blocks):
    tapes=p.read(root,'buy-isolate')
    fit=p.read(root,'challenge-isolate')
    totals={k:{n:Counter() for n in (16,32)} for k in ('direct','dynamic')}
    audit=[]
    for t,f in zip(tapes,fit,strict=True):
        check(t['sha']==f['sha'],'lineage')
        for n in (16,32):
            e=evidence(t,blocks[t['g']-p.FIRST],n)
            diag=validate(t,f,n,e)
            k='direct' if t['k'] in p.RULES[:3] else 'dynamic'
            z=totals[k][n]
            count=len(e['words'])
            z.update(cases=1,complete=1,observed=count,singleton=int(count==1),
                     separated=int(diag['witness'] is not None),distinct_lower=diag['distinct_at_least'],
                     exact_distinct=int(diag['distinct_at_least']==count))
            z['max']=max(z['max'],count)
            audit.append([t['g'],t['k'],n,e['words']])
    return dict(summary=totals,sha=p.sig(audit),shared_indexes=len(blocks),
                distinct_targets=sum(map(len,blocks)),buckets=12**6,
                compared=sum(entry['scans'] for b in blocks for entry in b.values()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib',type=Path)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    ap.add_argument('--export',type=Path)
    args=ap.parse_args()
    index=build(args.root,native(args.lib))
    result=run(args.root,index)
    if args.export is not None:
        args.export.write_bytes(p.pack(index))
    print(p.pack(result).decode())
