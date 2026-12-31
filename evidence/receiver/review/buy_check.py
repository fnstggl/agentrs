"""Condition by each approval's entire pattern of demanded eligibility tests."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from random import Random
import sys

import numpy as np

if __package__:
    from . import count_receiver as core
    from .fixed_count import alphabet
    from .test_receiver_count import inputs, replay
else:
    import count_receiver as core
    from fixed_count import alphabet
    from test_receiver_count import inputs, replay

check=core.check
N=26880
MASK=(1<<N)-1
ACTIONS=8448
KINDS=('keep','invert','route','latch','recheck')
HERE=Path(__file__).parent
LINEAR=['linear',[],[]]
ROUTE=['route',[],[]]


def encode(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(encode(data)).hexdigest()


def word(code):
    check(0<=code<ACTIONS,'action bounds')
    a,b=(code,None) if code<256 else divmod(code-256,32)
    q,p=divmod(a,32)
    pair=[448+2*(p^24),897+2*q]
    return pair if b is None else pair+[1408+2*(b^24),pair[1]]


CODES={tuple(word(i)):i for i in range(ACTIONS)}
# The index of each direct action is a coordinate system on guard inputs.
FEATURES=np.array([inputs((i%32)^24,i//32) for i in range(256)],dtype='u1')
INDEX={tuple(row):k for k,row in enumerate(FEATURES)}
SWAP=np.array([INDEX[inputs(i//32,(i%32)^24)] for i in range(256)])


def initial(g,kind):
    rng=Random(18196350+g)
    def guard():
        terms=[(i,rng.randrange(2)) for i in rng.sample(range(8),6)]
        return sorted([*min(i,j),*max(i,j)] for i,j in zip(terms[::2],terms[1::2],strict=True))
    a,d=guard(),guard()
    if kind in ('keep','invert'):
        return LINEAR,int(kind=='invert')
    return (ROUTE if kind=='route' else [kind,a,d]),rng.randrange(2)


def replies(model,x):
    mode,a,d=model
    if mode=='route':
        check(model==ROUTE,'route')
        return [((w[0] if len(w)<4 else w[2])&1)^int(not ((w[0] if len(w)<4 else w[2])&4)) for w in x]
    if mode=='linear':
        check(model==LINEAR,'linear')
    else:
        check(mode in KINDS[-2:],'mode')
        for clauses in (a,d):
            check(clauses==sorted(clauses) and len(clauses)==3 and
                  all(0<=i<j<=7 and b in (0,1) and c in (0,1) for i,b,j,c in clauses)
                  and len({k for i,_,j,_ in clauses for k in (i,j)})==6,'guard')
    return [replay(w,a,d,mode=='recheck')[1] for w in x]


def indexes(mask):
    return np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes(N//8,'little'),dtype='u1'),bitorder='little'))


def branches(M,swapped):
    # For each of 8 proposal slices, broadcast 32 initial by 32 later contexts.
    t=M.reshape(-1,8,32)
    prev=t[:,:,:,None]
    first=prev&~M[:,swapped].reshape(-1,8,1,32)
    depends=~prev&t[:,:,None,:]
    return first.sum(0,dtype=np.int64),depends.sum(0,dtype=np.int64)


class Survey:
    def __init__(self):
        self.codes=list(core.terms())
        self.T=np.zeros((N,256),dtype=bool)
        for k in range(3):
            i,j,b,c=np.array([a[k] for a in self.codes]).T
            self.T|=(FEATURES[:,i].T==b[:,None])&(FEATURES[:,j].T==c[:,None])
        self.cols=[int.from_bytes(row,'little') for row in np.packbits(self.T.T,axis=1,bitorder='little')]
        check(len(INDEX)==256 and len(CODES)==ACTIONS and len(self.codes)==N,'domain sizes')
        check(np.all(self.T.sum(1)==148),'guard density')
        packed=np.packbits(self.T.T,axis=1,bitorder='little').reshape(8,32,-1).copy().view('<u8')
        self.both=packed[:,:,None,:]&packed[:,None,:,:]

    def support(self,history):
        # Derive one necessary equality pattern per A, all observations at once.
        valid=MASK
        demands=[]
        for code,bit in history:
            if code<256:
                valid&=self.cols[code] if bit else ~self.cols[code]
                continue
            x,j=divmod(code-256,32)
            z=x//32*32+j
            u,v,s=self.cols[x],self.cols[SWAP[z]],self.cols[z]
            valid&=((u&~v)|(~u&s)) if bit else ~(u&~v)
            demands.append((x,z,bit))
        if not valid:
            return
        rows=indexes(valid)
        signatures=np.zeros(len(rows),dtype=np.uint32)
        for j,(x,z,_) in enumerate(demands):
            signatures|=(~self.T[rows,x]&self.T[rows,z]).astype(np.uint32)<<j
        order=np.argsort(signatures)
        groups=np.split(order,np.flatnonzero(np.diff(signatures[order]))+1)
        for j in groups:
            needs=[c for i,c in enumerate(demands) if int(signatures[j[0]])>>i&1]
            a=b=MASK
            for x,z,bit in needs:
                left=self.cols[x]
                right=left&self.cols[z]
                a&=left if bit else ~left
                b&=right if bit else ~right
            if a|b:
                yield rows[j],a,b,needs

    @lru_cache(128)
    def eligible(self,mask,paired):
        if not paired:
            return self.T[indexes(mask)].sum(axis=0,dtype=np.int64).reshape(8,32,1)
        if mask.bit_count()<600:
            m=self.T[indexes(mask)].reshape(-1,8,32)
            return (m[:,:,:,None]&m[:,:,None,:]).sum(axis=0,dtype=np.int64)
        packed=np.frombuffer(mask.to_bytes(N//8,'little'),dtype='<u8')
        if hasattr(np,'bitwise_count'):
            return np.bitwise_count(self.both&packed).sum(axis=-1,dtype=np.int64)
        return np.unpackbits((self.both&packed).view('u1'),axis=-1).sum(axis=-1,dtype=np.int64)

    def votes(self,support):
        out=np.zeros(ACTIONS,dtype=np.int64)
        for rows,a,b,_ in support:
            size=a.bit_count()+b.bit_count()
            T=self.T[rows]
            out[:256]+=size*T.sum(axis=0,dtype=np.int64)
            weights=self.eligible(a,False)+self.eligible(b,True)
            for j in range(0,len(T),512):
                first,dependent=branches(T[j:j+512],SWAP)
                out[256:]+=(size*first+weights*dependent).ravel()
        return out

    @lru_cache(None)
    def repeated(self,shape):
        # All single-retry aliases at a representative approval in this orbit.
        j=next(i for i,g in enumerate(self.codes) if core.shape(g)==shape)
        table=np.packbits(self.T,axis=1,bitorder='little').view('<u4').tolist()
        by_short={}
        for mode in (0,1):
            for i,d in enumerate(table):
                long=core.behavior(table[j],d,mode)
                key=tuple(p[:2] for p in long)
                meta=by_short.setdefault(key,[i,mode,0,set()])
                meta[2]+=1
                meta[3].add(long)
        data=[(i,m,n,len(L)) for i,m,n,L in by_short.values() if n>1]
        i,mode,mass,nfull=np.array(data).T
        check(nfull.max()<=2,'waiting semantics')
        return j,self.T[i],mode,mass,nfull

    @lru_cache(None)
    def mapping(self,j,k):
        # Transport coordinates from target k back to representative j.
        src=alphabet(self.codes[j])
        dst=alphabet(self.codes[k])
        f=FEATURES.copy()
        for (i,a),(u,b) in zip(src,dst,strict=True):
            f[:,i]=FEATURES[:,u]^a^b
        arr=np.array([INDEX[tuple(z)] for z in f])
        check(np.array_equal(self.T[j,arr],self.T[k]),'orbit transport')
        return arr

    def distinguish(self,support,total):
        short=full=total
        split_mass=0
        peak=int(total>0)
        for rows,a,b,needs in support:
            for k in rows:
                j,T,m,w,u=self.repeated(core.shape(self.codes[k]))
                perm=self.mapping(j,k)
                ok=np.ones(len(m),bool)
                for x,z,bit in needs:
                    response=T[:,perm[x]]&((m==0)|T[:,perm[z]])
                    ok&=response==bit
                short-=int((w[ok]-1).sum())
                full-=int((w[ok]-u[ok]).sum())
                split_mass+=int(w[ok&(u==2)].sum())
                peak=max(peak,int(w[ok].max(initial=0)))
                check(int(w[ok].sum())<=a.bit_count()+b.bit_count(),'alias mass')
        check(0<=short<=full<=total,'alias counts')
        return dict(probes=short,full=full,split=full-short,split_mass=split_mass,largest=peak)

    @lru_cache(None)
    def condition(self,route,history,rank,classes=False):
        support=[] if route else list(self.support(history))
        linear=not route and all(not bit for _,bit in history)
        left=right=ever=0
        boxes=set()
        for rows,a,b,_ in support:
            left+=len(rows)*a.bit_count()
            right+=len(rows)*b.bit_count()
            ever|=a|b
            if a:
                boxes.add((0,a))
            if b:
                boxes.add((1,b))
        total=left+right
        n=total+(2*linear+route)*N*N
        check(n>0,'support exhausted')
        result=dict(count=total,by_mode=[left,right],route=route,linear=linear,
                    prior_units=n,approvals=sum(len(row[0]) for row in support),
                    eligibilities=ever.bit_count(),rectangles=len(boxes),
                    paid=2+len(history),complete=True)
        if rank:
            seen={c for c,r in history}
            if route:
                k=next(i for i in range(256) if i not in seen)
                votes=n*int(not (k&2))
                ranked=1
            else:
                out=self.votes(support)
                check(out.min()>=0 and out.max()<=total,'vote range')
                check(all(out[c]==r*total for c,r in history),'posterior calibration')
                distance=np.abs(n-2*out)
                distance[list(seen)]=n+1
                k=int(distance.argmin())
                ranked=ACTIONS-len(seen)
                votes=int(out[k])
            h=sum(-p*math.log2(p) for p in [votes/n,1-votes/n] if p>0)
            result.update(action=k,one_units=votes,ranked_queries=ranked,entropy_bits=h)
        extra=self.distinguish(support,total) if classes else {}
        return result,extra


def compare(stats,expected,flag,history):
    checks=dict(expected,sign=flag)
    if 'one_units' in checks and flag:
        checks['one_units']=checks['prior_units']-checks['one_units']
    for k,v in checks.items():
        good=abs(stats[k]-v)<2e-15 if k=='entropy_bits' else stats[k]==v
        check(good,f'{k}: {stats[k]} vs {v}')
    direct=sum(c<256 for c,y in history)
    work=0 if checks['route'] else (direct+stats['splits'])*(N//64)
    check(stats['conditioning_word_positions']==work,'word accounting')
    roots=2*int(stats['peak_per_mode']>0)
    check(roots+stats['splits']==stats['rectangles']+stats['pruned']+stats['unions'],'split accounting')
    check(stats['action_box_pairs']==(ACTIONS*checks['rectangles'] if 'action' in checks else 0),
          'query-pair accounting')


def fit_check(row,stats,prefix,flag,scale):
    model=row['model']
    x,y=prefix
    check(replies(model,x)==[z^flag for z in y],'selected model incompatible with paid evidence')
    check(stats['scale']==scale,'search scale')
    if stats['route'] or stats['linear']:
        check(model==(ROUTE if stats['route'] else LINEAR),'installed selection')
        check(not any(stats[k] for k in ['draws','check_draws','ranked','proposals','deliveries',
                                         'rng_calls','terminal_evaluations']),'installed search bill')
        return
    count=stats['count']
    check(model[0] in ('latch','recheck') and count,'structural selection')
    calls=0
    for field,goals,hits,key,n in [('draws','metadata_goals','selected_id_hits','estimate',2048),
                                   ('check_draws','check_goals','check_id_hits','check',1024)]:
        rows=min(n*scale,count)
        check(stats[field]==rows and stats[goals]==n,'sample size')
        calls+=n*18//4+(rows if rows<count else 0)
        check(0<=stats[hits]<=rows*n and stats[key]==0.5+0.5*stats[hits]/(rows*n),'estimate arithmetic')
    check(stats['rng_calls']>=calls,'random draw accounting')
    steps=stats['refinements']
    check((steps==0 if count<=2048*scale else 1<=steps<=4),'refinements')
    check(stats['proposals']==stats['draws']+145*steps*4*scale and
          stats['proposals']==stats['ranked']+stats['duplicates']+stats['incompatible'],'proposals')
    check(stats['draws']<=stats['ranked']<=count,'ranked candidates')
    n=2048*(stats['draws']+stats['ranked'])+1024*(stats['check_draws']+1)
    check(stats['terminal_evaluations']==n and stats['deliveries']==n*29//4,'simulation delivery accounting')


def timers(bill,adaptive):
    ns=bill['inference_ns']
    check(len(ns)==30*adaptive and all(v>=0 for v in ns)
          and sum(ns)<=bill['acquire'][0]*1e9+1,'acquisition timers')
    times=[bill['acquire']]
    for n in ('16','32'):
        times.append(bill[n]['compile'])
        for name in ('prior','extended'):
            entry=bill[n][name]
            check(0<=entry['cpu_ns']<=entry['time'][0]*1e9+1,'search timers')
            times.append(entry['time'])
    check(bill['peak']>0 and all(0<=min(t) and len(t)==2 for t in times),'timings')
    for j in (0,1):
        check(sum(t[j] for t in times)<=bill['total'][j]+1e-8,'total timer')


def verify(r,data,bill,g,kind,buyer):
    tape=data['tape']
    x,y,events=tape['x'],tape['y'],tape['events']
    adaptive=buyer=='entropy'
    timers(bill,adaptive)
    check(len(x)==len(y)==len(events)==32 and x[:2]==[[453],[449]],'openings')
    check(all(type(z) is int and z in (0,1) for z in y),'terminal codes')
    if not adaptive:
        check(x==json.loads((HERE/'probes.json').read_text()),'fixed tape')
    check(len(set(map(tuple,x)))==32 and all(tuple(q) in CODES for q in x[2:]),'legal new questions')
    deliveries=sum(map(len,x))
    check(tape['bill']==dict(resets=32,replies=32,deliveries=deliveries,ids=deliveries,
                             parents=deliveries,values=deliveries,metadata_bits=5*deliveries,
                             retries=sum(len(q)==4 for q in x)),'charges')
    flag=1-y[0]
    route=y[0]!=y[1]
    history=()
    rows=[]
    check(set(data['locks'])=={'16','32'},'locks')
    for n in range(33):
        if n in (16,32):
            lock=data['locks'][str(n)]
            prefix=[x[:n],y[:n]]
            check(digest(prefix)==lock['prefix'],'locked prefix')
            expected,extra=r.condition(route,history,False,True)
            check(route==(kind=='route') and expected['linear']==(kind in ('keep','invert')),
                  'observed control exclusion')
            direct=ROUTE if route else LINEAR
            graphs=lock['graphs']
            check(graphs['start']['model']==LINEAR and graphs['direct']['model']==direct,'baselines')
            for name,scale in [('prior',1),('extended',4)]:
                stats=lock['stats'][name]
                compare(stats,expected,flag,history)
                fit_check(graphs[name],stats,prefix,flag,scale)
            rows.append([expected['count'],expected['approvals'],extra['probes'],extra['full'],
                         extra['split'],extra['split_mass'],extra['largest']])
        if n==32:
            break
        info=events[n]['stats']
        check(events[n]['before']==digest([x[:n],y[:n],x[n],info]),'query input commitment')
        if n>=2:
            code=CODES[tuple(x[n])]
            if adaptive:
                expected,_=r.condition(route,history,True)
                compare(info,expected,flag,history)
                check(expected['action']==code,'purchased query')
            history+=((code,flag^y[n]),)
        if n<2 or not adaptive:
            check(info=={},'unexpected choice information')
    # Only the evaluator reconstruction sees the public device draw.
    device,coding=initial(g,kind)
    check(coding==flag and replies(device,x)==[b^flag for b in y],'device replay')
    return rows


def run(root):
    r=Survey()
    receipt=dict(columns=['count','direct','probes','full','split','split_mass','largest'],
                 kinds=list(KINDS),locks=[16,32],rows={},billing={},forecast={})
    source=None
    for buyer in ('fixed','entropy'):
        folder=Path(root)/buyer
        key=json.loads((folder/'key').read_bytes())
        if source is None:
            source=key
        check(source==key,'buyer source key')
        check({f.name for f in folder.glob('*.json')}=={f'{g}-{k}.json' for g in range(16)
                                                       for k in KINDS},'missing device')
        billing=Counter()
        forecast=Counter()
        cases=receipt['rows'][buyer]=[]
        for g in range(16):
            for kind in KINDS:
                path=folder/f'{g}-{kind}.json'
                data,bill=json.loads(path.read_bytes())
                try:
                    cases.append(verify(r,data,bill,g,kind,buyer))
                except Exception as e:
                    raise ValueError(str(path.name)) from e
                billing.update(data['tape']['bill'])
                for event in data['tape']['events'][2:]:
                    if event['stats']:
                        z=event['stats']
                        forecast.update(choices=1,ranked=z['ranked_queries'],
                                        certain=int(z['one_units'] in (0,z['prior_units'])),
                                        direct=int(z['action']<256))
        receipt['billing'][buyer]=billing
        receipt['forecast'][buyer]=forecast
    receipt['source']=digest(source)
    return receipt


def compare_diversity(receipt,path):
    raw=json.loads(Path(path).read_bytes())['diversity']
    check(len(raw)==320,'expected complete comparison')
    for buyer,cases in receipt['rows'].items():
        for i,caps in enumerate(cases):
            kind=KINDS[i%5]
            for n,values in zip((16,32),caps,strict=True):
                row=raw[f'{n}/{buyer}/{i//5}-{kind}.json']
                complete=values[0]<=1_000_000
                check(row['cap']==1_000_000 and row['complete']==complete and
                      row['scanned']==values[0]*complete,'comparison cap')
                check(row['linear']==(kind in ('keep','invert')) and row['route']==(kind=='route'),
                      'comparison controls')
                for j,(name,val) in enumerate(zip(receipt['columns'],values,strict=True)):
                    check(row[name]==(val if j<2 or complete else None),'behavior comparison')


if __name__=='__main__':
    args=sys.argv[1:]
    receipt=run(args[0] if args else 'receiver/.cache/buy')
    if len(args)>1:
        compare_diversity(receipt,args[1])
    print(encode(receipt).decode())
