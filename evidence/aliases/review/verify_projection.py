"""Reconstruct conditional writer inputs from public histories and full integer marginals."""
from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import verify_likelihood as l, verify_panel as p
else:
    import verify_likelihood as l, verify_panel as p

r=p.r
check=r.check
PAIRS=list(combinations(range(12),2))
INDEX={'initial':('true',0),'p100':('true',100),'p1000':('true',600),
       'live':('true',3000),'shuffle':('shuffle',3000)}
COEFF=set(INDEX)|{'ridge','linear','expansion','randomized','withheld','aggregate'}
EXPORTED=COEFF|{'cut','sham','restore'}


def features():
    u=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
    return np.column_stack([np.ones(len(u),dtype=int),u]+[u[:,i]*u[:,j] for i,j in PAIRS])


DESIGN=features()


def project(weight,clause,negatives):
    # Each per-rule contribution equals the product of literal signs times
    # 686 for a same-clause pair and -98 across clauses, over 4096.
    # Accumulate integer masses before the final division.
    check(sum(clause)==4*weight and sum(negatives)==weight,'marginal normalization')
    singles=[0]*12
    products=[0]*66
    together=[0]*66
    for mask,m in enumerate(negatives):
        if m:
            s=[(-1 if (mask>>i)&1 else 1) for i in range(12)]
            for i,t in enumerate(s):
                singles[i]+=m*t
            for h,(i,j) in enumerate(PAIRS):
                products[h]+=m*s[i]*s[j]
    for m,(a,b,c) in zip(clause,l.TRIPLES,strict=True):
        together[PAIRS.index((a,b))]+=m
        for i in (a,b):
            together[PAIRS.index(tuple(sorted((i,c))))]-=m
    numerator=[(4096-2*7**4)*weight]+[686*v for v in singles]
    numerator.extend(98*(8*t-u) for t,u in zip(together,products,strict=True))
    return np.array([x/(4096*weight) for x in numerator])


def histogram(ids,err,classes,scale):
    # Combine errors and category into one counting index. Exact BSC
    # multiplicities use Python integers, including both possible signs.
    codes=err*classes+ids
    counts=np.bincount(codes,minlength=len(scale)*classes).reshape(-1,classes)
    out=[0]*classes
    for z,line in zip(scale,counts,strict=True):
        for j in np.flatnonzero(line):
            out[j]+=int(line[j])*z
    return out


def coefficients(terms,masks,err,n,total):
    weights=[15**(n-e)+15**e for e in range(n+1)]
    e=err.astype(np.int32)
    neg=histogram(masks,e,4096,weights)
    cl=list(map(sum,zip(*(histogram(z,e,660,weights) for z in terms))))
    return project(total,cl,neg)


def observe(kind,sign,w,y):
    contexts=[op[2] for op in w if len(op)==3]
    count=len(contexts)
    table=l.firing_table(w)[kind]
    for i,c in enumerate(contexts):
        diff=0
        for m,v in enumerate(table):
            if m&(1<<i):
                continue
            q=m.bit_count()
            diff+=(table[m|(1<<i)]-v)*1695**q*2401**(count-q-1)
        if diff:
            yield [c,(1 if diff>0 else -1)*(1 if sign!=y else -1),
                   (diff/4096**(count-1))**2]


def evidence(values):
    if not values:
        return np.zeros((79,2)),np.array([-1.]+78*[0.])
    x,y,w=np.asarray(values,dtype=np.float32).T
    a=DESIGN[x.astype(int)].astype(float)
    state=np.column_stack((a.T@w,a.T@(w*y)))/max(1,sum(map(float,w)))**.5
    penalty=np.array([3]+[24]*12+[96]*66)
    rhs=a.T@(w*y)
    rhs[0]-=.5
    beta=np.linalg.solve(a.T@(a*w[:,None])+np.diag(penalty),rhs)
    return state,beta


def integer(vec):
    return [max(-80,min(80,round(float(t)))) for t in vec]


def signatures(folder,config):
    logs={s:json.loads(gzip.decompress((folder/f'train-{s}.json.gz').read_bytes()))
          for s in ('true','shuffle')}
    matched={}
    for name,(arm,j) in INDEX.items():
        matched[name]=logs[arm]['checks'][str(j)]['hash']
    check(config['weights']==matched,'setup fingerprint')
    p.over(config['cost'])
    return matched


def snapshots(path,expected):
    import torch
    torch.set_num_threads(1)
    params={}
    for name,(arm,j) in INDEX.items():
        item=torch.load(path/arm/f'{j}.pt',map_location='cpu',weights_only=True)
        check(item['arm']==arm and item['step']==j,'checkpoint identity')
        w=item['model']
        check(item['digest']==r.sha(b''.join(v.numpy().tobytes() for v in w.values()))
              ==expected[name],'checkpoint contents')
        params[name]=w
    return params


def forward(state,weights):
    # Functional inference on public checkpoint tensors. No model code.
    import torch
    import torch.nn.functional as F
    def affine(part,z):
        return F.linear(z,weights[part+'.weight'],weights[part+'.bias'])
    def block(part,*terms):
        u=F.silu(affine(part+'.0',torch.cat(terms,1)))
        return F.silu(affine(part+'.2',u))
    s=torch.as_tensor(state,dtype=torch.float32)
    i,j=zip(*PAIRS)
    a,b=s[1:13][list(i)],s[1:13][list(j)]
    edges=block('pair',s[13:],a+b,torch.abs(a-b),s[:1].repeat(66,1))
    linked=torch.tensor([[int(v in z) for z in PAIRS] for v in range(12)],dtype=s.dtype)
    nodes=block('node',s[1:13],s[:1].repeat(12,1),linked@edges/11)
    center=block('center',s[:1],edges.mean(0,keepdim=True),nodes.mean(0,keepdim=True))
    pairs=block('cross',edges,linked.T@nodes,center.repeat(66,1))
    singles=block('single',nodes,center.repeat(12,1))
    rows=[affine('offset',center),affine('node_out',singles),affine('edge_out',pairs)]
    return torch.round(80*torch.tanh(torch.cat(rows,0).flatten()/2.5)).long().tolist()


def validate(part,mean,beta,states):
    q=part['coeff']
    check(set(q)==COEFF and all(len(z)==79 and all(type(x) is int and abs(x)<=80
          for x in z) for z in q.values()),'coefficient ranges')
    check(q['ridge']==integer(80*beta) and q['expansion']==integer(320*mean)
          and q['linear']==integer(320*mean[:13])+[0]*66,'analytical baselines')
    gen=np.random.default_rng(3133387)
    w=q['live']
    check(q['randomized']==[w[0]]+list(gen.permutation(w[1:13]))+list(gen.permutation(w[13:])),
          'degree shuffle')
    if states:
        for name,weights in states.items():
            check(forward(part['state'],weights)==q[name],name+' output')
        check(forward(np.zeros((79,2)),states['live'])==q['withheld'],'zero output')
        counts=np.zeros((79,2))
        counts[0,0]=30**.5
        counts[:,1]=(7/8)*30**.5*mean
        check(forward(counts,states['live'])==q['aggregate'],'aggregate output')


def review(bank,terms,masks,tape,row,states):
    d=tape['data']
    errs=np.zeros((2,l.N),np.uint8)
    library=np.zeros(1028,np.uint8)
    for n,(w,y) in enumerate(zip(d['x'],d['y'],strict=True),1):
        l.table_step(bank,w,y,errs,library)
        if n not in (16,32):
            continue
        part=row['caps'][str(n)]
        hist,_=l.group(n,errs,library)
        mass=list(map(sum,hist))
        k=mass.index(max(mass))
        sign=int(hist[k][1]>hist[k][0])
        check([part[key] for key in ('mode','masses','signs','sign')]==
              [l.LAWS[k],mass,hist[k],sign],'timing posterior')
        rows=[]
        mean=np.zeros(79)
        if k>=2:
            mean=coefficients(terms,masks,errs[k-2],n,mass[k])
            for u,z in zip(d['x'][:n],d['y'][:n],strict=True):
                rows.extend(observe(k,sign,u,z))
        check(rows==part['values'],'marginal evidence')
        state,beta=evidence(rows)
        sm=float(np.max(abs(state-np.asarray(part['state']))))
        mm=float(np.max(abs(mean-np.asarray(part['mean']))))
        check(sm<1e-5 and mm<1e-10,'projection')
        validate(part,mean,beta,states)
        yield [k,len(rows),sm,mm]


def run(folder,load=True):
    bank=l.Space()
    terms=np.ascontiguousarray(bank.rules.T,dtype=np.int32)
    masks=(1<<np.array([t[2] for t in l.TRIPLES])[terms]).sum(0,dtype=np.int32)
    home=folder.parent/'work'/'.cache'/'aliases'/'models'
    out={}
    for buyer in p.BUYERS:
        config=json.loads((folder/f'setup-{buyer}.json').read_bytes())
        expected=signatures(folder,config)
        states=snapshots(home,expected) if load else None
        data=[]
        for row,tape in zip(p.read(folder,'emitted',buyer),p.read(folder,'tapes',buyer),strict=True):
            data.extend(review(bank,terms,masks,tape,row,states))
        out[buyer]=dict(caps=len(data),modes=Counter(l.LAWS[z[0]] for z in data),
                        inputs=sum(z[1] for z in data),max_state_error=max(z[2] for z in data),
                        max_mean_error=max(z[3] for z in data),learned_calls=7*len(data) if load else 0)
    return out


if __name__=='__main__':
    args=sys.argv[1:]
    folder=Path(args[0]) if args and args[0]!='--archive-only' else Path('aliases')
    print(r.canonical(run(folder,'--archive-only' not in args)).decode())
