"""Independent interpretation of the measured discrete path certificates."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations,product
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
if __package__:
    from .paths import check,replay,footprint,separator,FULL
else:
    from paths import check,replay,footprint,separator,FULL

OPEN=[[0]*8,[1<<i for i in range(8)]]
LAWS=['Keep','Invert','Rebind','Through','Staged']
GROUPS=range(692200,692208)
BOTH=(1<<60)-1
FIELDS='groups decoded filterchecks probe_options probe_rows probes scouts evals steps improved accepted restarts picks'.split()


def canonical(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(obj if type(obj) is bytes else canonical(obj)).hexdigest()


def archive(root,name):
    raw=gzip.decompress((root/(name+'-design.json.gz')).read_bytes())
    z=json.loads(raw)
    check(canonical(z)==raw and [(v['g'],v['k']) for v in z]==list(product(GROUPS,LAWS)),
          'raw units')
    return z


def cap(fee):
    check(set(fee)=={'wall','kib','cpu'} and all(math.isfinite(q) and q>=0
          for q in fee.values()) and fee['kib']>0,'cost')
    return fee['cpu']<=5 and fee['kib']<=512*1024


def draw(g,k):
    r=np.random.Generator(np.random.PCG64(g))
    wire=r.permutation(30).tolist()
    single=int(r.integers(1,30))
    sign=int(r.integers(2))
    if k in ('Through','Staged'):
        return wire,sign
    if k=='Rebind':
        return [single],sign
    return [0],int(k=='Invert')


def run(k,p,x):
    if len(p)==1:
        return [[m>>p[0]&1 for m in w] for w in x]
    return [replay(k,p,w) for w in x]


def pack(u,v):
    return (u<<30)|v


def parts(n):
    return n>>30,n&FULL


def union(n):
    a,b=parts(n)
    return a|b


def windows(word,delayed):
    return [pack(word[j-1] if delayed and j else 0,v) for j,v in enumerate(word)]


def bits(n):
    return [1<<i for i in range(30) if n>>i&1]


@lru_cache(maxsize=256)
def subsets(n,h):
    return np.fromiter(map(sum,combinations(bits(n),h)),dtype=np.int64,
                       count=math.comb(n.bit_count(),h))


def enumerate_routes(mask,staged):
    u,v=parts(mask)
    if not staged:
        return subsets(v,5)
    l=subsets(u,2)[:,None]
    r=subsets(v,3)
    return ((l<<30)+r)[(l&r)==0]


def size(mask,staged):
    u,v=parts(mask)
    if not staged:
        return math.comb(v.bit_count(),5)
    return math.comb(u.bit_count(),2)*math.comb(v.bit_count(),3)


def screened(mask,staged,negative,c):
    possible=enumerate_routes(mask,staged)
    c['decoded']+=len(possible)
    for z in reversed(negative):
        if not len(possible):
            break
        c['filterchecks']+=len(possible)
        possible=possible[(possible&(BOTH^z))!=0]
    return possible


def extract(x,y):
    """Use only paid evidence. Truth is checked after all proposals."""
    c=Counter(queries=len(x))
    code=y[0][0]
    single=FULL
    for word,obs in zip(x,y):
        for m,v in zip(word,obs):
            single&=m if v!=code else FULL^m
    staged=len(x)>=3 and not single and y[2][0]==code
    positive=[]
    negative=[]
    proved=[]
    witnesses=[]
    cluster=np.empty((0,),dtype=np.int64)
    free=FULL
    early=late=domain=0
    if len(x)>=3 and not single:
        c['mode']=1+int(staged)
        for row,obs in zip(x,y):
            for tick,(mask,bit) in enumerate(zip(windows(row,staged),obs)):
                if staged and not tick:
                    continue
                if bit!=code:
                    positive.append(mask)
                elif size(mask,staged)>0 and union(mask).bit_count()>=5:
                    negative.append(mask)
        c['negatives']=len(negative)
        while free:
            # Previously proved early bits cannot help late, and conversely.
            usable=pack(FULL^late,FULL^early)
            residual=pack(free if staged else 0,free)
            ok=[]
            for source in [*positive,residual]:
                z=source&usable
                count=size(z,staged)
                if not union(z)&~free and 0<count<=32768:
                    ok.append((count,z))
            c['groups']+=len(ok)
            cluster=np.empty((0,),dtype=np.int64)
            for length,z in sorted(ok,key=lambda t:t[0]):
                if len(cluster)>1 and length>max(800,8*len(cluster)):
                    break
                proposal=screened(z,staged,negative,c)
                check(len(proposal)>0,'positivity contradiction')
                if not len(cluster) or len(proposal)<len(cluster):
                    cluster=proposal
                    chosen=z
                if len(cluster)==1:
                    break
            if len(cluster):
                witnesses.append((chosen,residual==chosen))
            if len(cluster)!=1:
                break
            path=int(cluster[0])
            proved.append(list(parts(path)))
            early|=path>>30
            late|=path&FULL
            free=FULL^(early|late)
        if free:
            domain=union(int(np.bitwise_or.reduce(cluster))) if len(cluster) else free
        else:
            cluster=np.empty((0,),dtype=np.int64)
        c.update(nroutes=len(proved),unresolved=len(cluster),candidate_bits=domain.bit_count())
    return dict(c=c,proved=proved,witnesses=witnesses,cluster=cluster,single=single,free=free,
                early=early,late=late,domain=domain,staged=staged,negative=negative,positive=positive)


def validate_paths(z,true_routes):
    remaining=FULL
    for h,(mask,residual) in enumerate(z['witnesses']):
        check(union(mask)&~remaining==0 and any(not (t&~mask) for t in true_routes),
              'positive after role exclusions')
        if h<len(z['proved']):
            t=pack(*z['proved'][h])
            check(t in true_routes and t&~mask==0 and union(t).bit_count()==5,
                  'disjoint positive assignment')
            remaining^=union(t)
            if remaining:
                check(any(not union(t)&~remaining for t in true_routes),'residual path')
    check(remaining==z['free'],'unassigned')
    if len(z['cluster']):
        check(any(int(t) in true_routes for t in z['cluster']),'unresolved support')


class Coins:
    def __init__(self,n):
        self.state=0x109d3740401f3575^(0x23a41d37*n)

    def draw(self):
        w=self.state
        w^=(w<<13)&((1<<64)-1)
        w^=w>>7
        w^=(w<<17)&((1<<64)-1)
        self.state=w
        return w>>32

    def uniform(self):
        return (self.draw()+.5)/2**32

    def choose(self,n):
        return (self.draw()*n)>>32

    def sample(self,pool,k):
        labels=bits(pool)
        while len(labels)>k:
            labels.pop(self.choose(len(labels)))
        return sum(labels)


def splits(z,r,pat,quality):
    cand=z['cluster']
    staged=z['staged']
    c=z['c']
    u,v=parts(z['witnesses'][-1][0])
    domain=bits(z['domain'])
    m=len(domain)
    labels=np.zeros(len(cand),dtype=np.int64)
    count=192 if staged else 112 if m<12 else 64
    masks=[]
    while len(masks)<8:
        proposals=[]
        for j in range(count):
            if j<m:
                current=z['domain']^domain[j]
            else:
                current=r.sample(z['domain'],m-1-r.choose(max(1,m//3)))
            prev=0
            if staged:
                prev=r.sample(u,max(2,int(u.bit_count()*(.72+.38*r.uniform()))))
                current=r.sample(v,max(3,int(v.bit_count()*(.72+.41*r.uniform()))))
            proposals.append(pack(prev,current))
        c['probe_options']+=count
        c['probe_rows']+=count*len(cand)
        matrix=(np.array(proposals)[:,None]&cand)==cand
        # Candidate pairs newly divided in each prior partition cell.
        gain=np.zeros(count,dtype=np.int64)
        for lab in set(labels):
            group=matrix[:,labels==lab]
            n=group.sum(1)
            gain+=n*(group.shape[1]-n)
        winner=max(range(count),key=lambda i:(gain[i],-(proposals[i]&FULL).bit_count()))
        if gain[winner]<=0:
            break
        prev,current=parts(proposals[winner])
        if staged:
            masks.append(prev)
        pat[len(masks)]=int(matrix[winner].sum())
        quality[len(masks)]=int(gain[winner])
        labels=labels*2+matrix[winner]
        masks.append(current)
        c['probes']+=1
    return masks


def next_order(z,n):
    c=z['c']
    r=Coins(n)
    pat,quality=[0]*8,[0]*8
    staged=z['staged']
    domain=z['domain']
    free=z['free']
    candidates=z['cluster']
    solved=len(z['proved'])

    def scout(pool,shift):
        width=pool.bit_count()
        size=math.floor(width*(.39+.015*(30-width))+.5)
        c['scouts']+=1
        return r.sample(pool,max(5,min(width-1,size)+shift))

    w=[]
    if n==2:
        codes=list(range(1,128))
        for j in range(30):
            p=j+r.choose(127-j)
            codes[p],codes[j]=codes[j],codes[p]
        c['scouts']=7
        w=[FULL]+[sum(1<<j for j in range(30) if codes[j]>>d&1) for d in range(7)]
    elif z['single']:
        w=[z['single']&-z['single']]+[scout(FULL,j%4-1) for j in range(1,8)]
    else:
        if 0<len(candidates)<=(4 if staged else 7):
            for pair in candidates.tolist():
                u,v=parts(pair)
                if staged:
                    w.append(u)
                pat[len(w)]=1
                w.append(v)
                c['probes']+=1
        elif len(candidates)>500 or (len(candidates) and domain==free and domain.bit_count()>=13):
            source=parts(z['witnesses'][-1][0])
            for j in range(8):
                if staged:
                    pool=source[j%2]
                    q=max(2+j%2,int(pool.bit_count()*(.58+.24*r.uniform())))
                else:
                    pool=domain
                    q=max(5,int(pool.bit_count()*(.55+.28*r.uniform())))
                w.append(r.sample(pool,q))
                c['scouts']+=1
        elif len(candidates):
            w=splits(z,r,pat,quality)
        spare=free&~domain
        if spare.bit_count()<9 or (len(w)<4 and spare.bit_count()<free.bit_count()*.55):
            spare=free
        while len(w)<8:
            w.append(r.sample(FULL,14+r.choose(5)) if solved>=5 else scout(spare or FULL,r.choose(4)-1))
        if staged and solved<6:
            for j in range(8):
                w[j]|=(z['early'] if j%2 else z['late'])&r.draw()
    return w,pat,quality


def check_search(work,chains,maximum):
    check(work['restarts']==chains and work['evals']==work['steps']+chains and
          0<=work['improved']<=work['accepted']<=work['steps']<=maximum,'step counters')


def menu(z,word,event,n):
    base,pattern,split=next_order(z,n)
    c=z['c']
    check(event['proved']==z['proved'],'ordered route list')
    check(event['patterns']==pattern and event['pairs']==split,'chosen partition')
    work=event['work']
    staged=z['staged']
    for field in 'mode nroutes queries groups decoded negatives filterchecks probe_options probe_rows probes scouts unresolved candidate_bits'.split():
        check(work[field]==c[field],('extraction',field,c[field],work[field]))
    active=bool(c['nroutes']==6 or (c['nroutes'] and n>=9 and staged))
    overlay=active and c['nroutes']<6
    if not active:
        check(base==word,'unused bank')
    elif overlay:
        for j in range(8):
            mutable=0 if j in (0,7) else z['early'] if j%2 else z['late']
            check((base[j]^word[j])&~mutable==0,'unauthorized phase edit')
    elif staged:
        check(base[0]==word[0],'first frame')
    bank=event['bank']
    chains=64*int(active)
    check_search(work,chains,9600*chains)
    check(len(bank)==chains and work['picks']==chains*(1+256*(3 if overlay else 7 if staged else 8)),
          'search accounting')
    check(work['errors']==min([e for e,_ in bank],default=0),'best paid error')
    if not active:
        return 'basic'
    pairs=windows(word,staged)
    must=never=0
    for j,tick in enumerate(pairs):
        if any(pack(*t)&~tick==0 for t in z['proved']):
            must|=1<<j
        u,v=parts(tick)
        if not size(tick,staged) or union(tick).bit_count()<5:
            never|=1<<j
    # Monotonicity constrains every zero-error prediction, even when
    # candidate permutations for these bank rows are not recorded.
    lo,hi=must,never
    for j,tick in enumerate(pairs):
        if any(p&~tick==0 for p in z['positive']):
            lo|=1<<j
        if any(tick&~q==0 for q in z['negative']):
            hi|=1<<j
    for err,byte in bank:
        check(type(err) is int and 0<=err<=8*n and type(byte) is int and 0<=byte<256 and
              must&~byte==0 and never&byte==0,'required path votes')
        if err==0:
            check(lo&~byte==0 and hi&byte==0,'zero-error constraints')
    return 'overlay' if overlay else 'whole'


def swapped_neighbors(k,p,x,truth):
    # Evaluator-only one-transposition search. A missing neighbor need not
    # imply a unique compatible function under arbitrary permutations.
    masks=[v for w in x for v in w]
    start=(1<<len(masks))-1
    current=[sum(((v>>j)&1)<<t for t,v in enumerate(masks)) for j in range(30)]
    keep=start^sum(1<<t for t in range(0,len(masks),8))
    previous=[(z<<1)&keep for z in current] if k=='Staged' else current

    def output(wiring):
        reachable=[start]*3
        for layer in range(5):
            src=previous if layer<2 else current
            row=[src[wiring[6*layer+t]]&reachable[t//2] for t in range(6)]
            reachable=[row[j-1]|row[j] for j in (0,2,4)]
        return reachable[0]|reachable[1]|reachable[2]

    key=output(p)
    expected=sum(v<<(8*i+j) for i,w in enumerate(run(k,p,x)) for j,v in enumerate(w))
    check(key==expected,'packed simulation')
    others={}
    for i,j in combinations(range(30),2):
        q=p[:]
        q[i],q[j]=q[j],q[i]
        if output(q)==key:
            signature=footprint(k,q)
            if signature!=truth:
                others.setdefault(signature,[i,j])
    return dict(additional=len(others),one_swap=next(iter(others.values()),None))


def future(g):
    r=np.random.Generator(np.random.PCG64(g+1000000))
    values=r.integers(1<<30,size=(256,16)).tolist()
    coins=r.random((128,15))
    for w,draw in zip(values[128:],coins):
        for j,u in enumerate(draw):
            if u<.4:
                w[j+1]=w[j]
    return values


def performance(v,item,calibration,y,features,gold):
    h=int(2*np.count_nonzero(calibration!=y)>y.size)
    pred=features^h
    ok=pred==gold
    floor=sum(min(int(((features==f)&(gold==g)).sum()) for g in range(2)) for f in range(2))
    cap(v['execution'])
    cap(v['fee'])
    active=(cap(item['cost']) and item['cost']['cpu']+v['fee']['cpu']<=5 and v['fee']['kib']<=524288)
    check(v==dict(artifact=item['sha'],prefix=v['prefix'],head=h,fee=v['fee'],execution=v['execution'],
        ok=active,hits=int(ok.sum()),floor=floor,first=int(ok[:128].sum()),tail=int(ok[:,8:].sum()),
        q=float(ok.mean()) if active else 0.,mask=np.packbits(ok).tobytes().hex(),
        feature=digest(features.tobytes()),prediction=digest(pred.tobytes())),'route grade')
    return dict(sign=h,hits=int(ok.sum()),cap=active)


def study(t,fit,gr,stats):
    g,k,x,y=t['g'],t['k'],t['x'],t['y']
    check(t['sha']==digest([x,y]) and
          all((g,k,t['sha'])==(r['g'],r['k'],r['sha']) for r in (fit,gr)),'join')
    check(len(x)==len(y)==len(t['events'])==32 and x[:2]==OPEN and t['events'][:2]==[{},{}],
          'opening')
    for u,v in ((x,FULL+1),(y,2)):
        check(all(len(w)==8 and all(type(j) is int and 0<=j<v for j in w) for w in u),'words')
    check([t['bits'],t['moves'],t['replies']]==[7680,832,256] and t['ok']==cap(t['cost']) and t['ok'],'payment')
    wire,h=draw(g,k)
    check(np.array_equal(np.array(run(k,wire,x))^h,y),'instrument')
    signature=footprint(k,wire) if len(wire)>1 else set()
    true_paths={pack(*z) for z in signature}
    summary=Counter()
    details={}
    prior=[]
    early=[]
    for n in range(2,33):
        z=extract(x[:n],y[:n])
        validate_paths(z,true_paths)
        if n in (16,32):
            details[n]=z
        if n==32:
            early.append(len(z['proved']))
            continue
        q=t['events'][n]
        tag=menu(z,x[n],q,n)
        stats[tag]+=1
        stats['bank_predictions']+=len(q['bank'])
        stats['prefix_decoded']+=z['c']['decoded']
        stats['negative_checks']+=z['c']['filterchecks']
        stats['certificates']+=len(z['proved'])
        stats['residual_rectangles']+=sum(s for _,s in z['witnesses'])
        if len(z['proved'])<len(prior):
            stats['cover_decreases']+=1
        prior=z['proved']
        early.append(len(prior))
        summary.update({key:q['work'][key] for key in FIELDS})
    check(t['work']==dict(summary),'totals')
    goal=future(g)
    gold=np.asarray(run(k,wire,goal),dtype=np.uint8)^h
    check(digest(gold.tobytes())==gr['gold'] and
          digest(np.asarray(goal,dtype='<i4').tobytes())==gr['goal'],'fresh goals')
    reports={}
    for n,key in [(16,'routes'),(32,'routes-cold')]:
        item=fit['arms'][key]
        check(item['prefix']==digest([x[:n],y[:n]]) and item['sha']==digest(item['raw'].encode()),
              'fit prefix')
        m,p=item['spec']
        check(m=={'Through':1,'Staged':2}.get(k,0),'family identification')
        z=details[n]
        paid=np.asarray(run(k,p,x),dtype=np.uint8)
        residual=int(np.count_nonzero((paid[:n]^h)!=y[:n]))
        outcome=dict(residual=residual)
        if m:
            r=item['work']['route']
            check(item['work']['singles']==30 and r['proved']==z['proved'] and
                  r['errors']==residual,'solver paid fit')
            for field in 'mode nroutes queries groups decoded negatives filterchecks unresolved candidate_bits'.split():
                check(r[field]==z['c'][field],'re-extraction')
            c=r['restarts']
            check(c in (384,544) and r['synthetic_frames']==1024 and
                  r['synthetic_votes']==1024*c and 1<=r['picks']//c<=c and r['picks']%c==0,'center work')
            check_search(r,c,384*24000+(c-384)*64000)
            fp=footprint(k,p)
            check(all(tuple(pair) in fp for pair in z['proved']),'learned proofs')
            if len(z['cluster']):
                check(any(parts(int(j)) in fp for j in z['cluster']),'placed candidate')
            witness=separator(k,wire,k,p)
            check((witness is None)==(signature==fp),'equality')
            if witness is not None and not residual:
                stats['ambiguous_fits']+=1
            stats[f'exact_{k}_{n}']+=int(witness is None)
            outcome.update(count=len(z['proved']),overlap=len(signature&fp),
                           separator=None if witness is None else witness['word'],
                           **swapped_neighbors(k,wire,x[:n],signature))
        else:
            check(wire==p and item['work']==dict(error=0,singles=30),'single contact')
        pred=np.asarray(run(k,p,goal),dtype=np.uint8)
        for d in ([16,32] if n==16 else [32]):
            v=gr['arms'][key][str(d)]
            check(v['prefix']==digest([x[:d],y[:d]]),'grade prefix')
            outcome[str(d)]=performance(v,item,paid[:d],np.asarray(y[:d]),pred,gold)
            stats['grades']+=1
        reports[str(n)]=outcome
        stats['solver_residuals']+=residual
    return dict(g=g,k=k,cover=early,release=reports)


def verify(root):
    stages=[archive(root,stage) for stage in ('buy','fit','grade-fit')]
    count=Counter()
    units=[study(*row,count) for row in zip(*stages)]
    check(count['grades']==120,'grade count')
    return dict(stats=count,seal=digest(units),orders=32*len(units),
                buy_cpu=math.fsum(row['cost']['cpu'] for row in stages[0]),
                structural=[q for q in units if q['k'] in ('Through','Staged')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('conduit'))
    print(canonical(verify(p.parse_args().root)).decode())
