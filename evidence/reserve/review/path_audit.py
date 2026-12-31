"""Rebuild learned offers from paid prefixes and frozen parameter commitments."""
from collections import Counter
from itertools import combinations
from io import BytesIO
from pathlib import Path
import argparse
import math
import numpy as np
from reserve.review.practice_audit import ROOT, CACHE, check, digest, read, canonical

BUYERS=('atlas','distinct','doubled','mix','rival','uniform')
CASES=('Keep','Recode','Route','Reserve','Fill')
MODES=('real','flat','scrambled','zero','initial','random','fresh')
PRIORS={'real':('real',12),'flat':('real',12),'initial':('real',0),
        'fresh':('real',12),'scrambled':('scrambled',12),'zero':('local',12)}
NAMES=('emb.weight','emb.bias','update.weight','update.bias','pred.weight','pred.bias')
PAIRS=list(combinations(range(10),2))
UPPER=tuple(np.array(z) for z in zip(*combinations(range(24),2)))
OFF=np.arange(24)
FREE=tuple(sum(1<<j for j in range(1024) if not j>>k&1) for k in range(10))
ONES=(1<<64)-1


def load(directory):
    p=read(ROOT/'prior.json.gz')
    check(len(p)==32,'parameter count')
    states={}
    for h in range(8):
        training=read(ROOT/f'learn-{h}.json.gz')
        for m,e in sorted(set(PRIORS.values())):
            row,=[v for v in p if (v['h'],v['mode'],v['epoch'])==(h,m,e)]
            raw=(directory/str(h)/f'{m}{e}.npz').read_bytes()
            check(row['file']==digest(raw) and row['size']==len(raw),'prior transfer')
            with np.load(BytesIO(raw),allow_pickle=False) as f:
                check(tuple(f.files)==NAMES,'numeric parameters')
                v={k:f[k] for k in NAMES}
            check(all(t.dtype==np.float32 and np.isfinite(t).all() for t in v.values())
                  and sum(t.size for t in v.values())==row['parameters']==5089,'prior format')
            lock=digest(b''.join(k.encode()+v[k].tobytes() for k in NAMES))
            check(lock==row['sha']==training['runs'][m][e]['sha'],'trained parameter commitment')
            states[h,m,e]=v,lock
    return states


def features(x,y):
    raw=np.zeros((24,24,40),np.float32)
    unary=np.zeros((24,20),np.float32)
    for order,answers in zip(x,y,strict=True):
        state=Counter()
        for token,signal in zip(order,answers,strict=True):
            admit=signal^y[0][0]
            if token==0:
                check(not admit,'idle')
                continue
            i=token-1
            group=min(sum(state.values())//2,4)+admit*5+10*(i in state)
            unary[i,group]+=1
            for j,num in state.items():
                if i!=j:
                    raw[i,j,group+20*(num>1)]+=1
            if admit:
                state[i]+=1
    a,b=np.log1p(raw),np.log1p(unary)
    return np.dstack((a+a.swapaxes(0,1),b[:,None,:]+b[None,:,:]))


def forward(f,state,depth,precise=False):
    kind=np.float64 if precise else np.float32
    def dense(tag,x):
        w,b=(state[tag+'.'+k].astype(kind,copy=False) for k in ('weight','bias'))
        return np.matmul(x,w.T)+b
    z=np.tanh(dense('emb',f.astype(kind,copy=False)))
    z[OFF,OFF]=0
    for _ in range(depth):
        m=z.sum(1)/24
        # Independent recurrence with explicit binary64 contraction as a second check.
        path=(np.einsum('ijc,jkc->ikc',z,z) if precise else
              np.moveaxis(np.matmul(np.moveaxis(z,2,0),np.moveaxis(z,2,0)),0,2))
        z=z+np.tanh(dense('update',np.dstack((z,m[None]+m[:,None],path/math.sqrt(22)))))
        z[OFF,OFF]=0
    logits=dense('pred',z)[:,:,0].astype(np.float64)
    return (logits.T+logits)/2


def guidance(f,weights,key):
    error=0.
    if key is None:
        rng=np.random.default_rng(772052)
        z=np.zeros((24,24))
        z[UPPER]=rng.standard_normal(276)
        z=z+z.T
        signature='noise'
    else:
        model,signature=weights[key]
        depth=0 if key[1]=='local' else 2
        z=forward(f,model,depth)
        error=float(np.max(np.abs(z-forward(f,model,depth,True))))
        check(error<1e-4,'float64 replay')
    upper=z[UPPER]
    centered=z-upper.mean()
    g=np.minimum(2.5,np.maximum(-2.5,centered))
    g[OFF,OFF]=0
    meta=dict(logits=digest(z.tobytes()),guide=digest(g.tobytes()),prior=signature,
              minimum=float(upper.min()),maximum=float(upper.max()),spread=float(g[UPPER].std()))
    return g,meta,error


class Shuffle:
    def __init__(self,n):
        self.s=48199710137+713*n

    def pull(self):
        s=self.s
        s^=(s<<13)&ONES
        s^=s>>7
        s^=(s<<17)&ONES
        self.s=s
        return s

    def draw(self,n):
        return (n*self.pull())>>64

    def permute(self,choices):
        out=list(choices)
        for i in reversed(range(1,len(out))):
            j=self.draw(i+1)
            out[j],out[i]=out[i],out[j]
        return out


def constraints(x,y):
    singleton=reserve=fill=True
    conflict=[set() for _ in range(24)]
    clauses=[]
    for w,reply in zip(x,y,strict=True):
        placed=[]
        for job,v in zip(w,reply,strict=True):
            if not job:
                continue
            a=job-1
            if v^y[0][0]:
                if a in placed:
                    singleton=reserve=False
                for j in placed:
                    conflict[j].add(a)
                    conflict[a].add(j)
                placed.append(a)
            else:
                if a not in placed:
                    clauses.append((a,frozenset(placed)))
                    if len(placed)<2:
                        reserve=False
                    if len(placed)<3:
                        fill=False
                if len(placed)<2:
                    fill=False
        if len(placed)>9:
            reserve=False
    return (singleton,reserve,fill),conflict,clauses


def no_single(conflict,clauses,rng):
    # On these structural tapes all attempted singleton searches fail
    # before the 20,000-node cutoff. Reproduce any random draws before the offer.
    counts=[0,0]
    def colors(ids,adj,free,assign):
        counts[1]+=1
        check(free and sum(counts)<=20000,'unexpected singleton or cap')
        best=-1
        for j in sorted(free):
            used={assign[ids[v]] for v in adj[j] if ids[v] in assign}
            key=1024*len(used)+32*len(adj[j]&free)+rng.draw(32)
            if key>best:
                best,role,blocked=key,j,used
        n=len(set(assign.values()))
        opts=rng.permute([i for i in range(n) if i not in blocked])
        if n<10:
            new_first=rng.draw(len(opts)+10-n)<10-n
            opts.append(n)
            if new_first:
                opts[0],opts[-1]=opts[-1],opts[0]
        for color in opts:
            colors(ids,adj,free-{role},{**assign,role:color})
    def visit(ids,adj):
        counts[0]+=1
        check(sum(counts)<=20000,'singleton cutoff')
        options=None
        for role,earlier in clauses:
            a=ids[role]
            v={ids[j] for j in earlier}
            if a in v:
                continue
            v-=adj[a]
            if not v:
                return
            if options is None or len(v)<len(options):
                options=v
                focus=a
        if options is None:
            colors(ids,adj,set(ids),{})
            return
        for other in rng.permute(sorted(options)):
            neighbors=adj[focus]|adj[other]
            updated=[row|{focus} if j in neighbors else row for j,row in enumerate(adj)]
            updated[focus]=neighbors
            visit([focus if j==other else j for j in ids],updated)
    visit(list(range(24)),conflict)
    return counts


def rank(edges,fill):
    # An arbitrary number of jobs may be skipped. Bit m witnesses a matching
    # occupying exactly the ten-bit set m. Distinct cardinalities need no labels.
    if fill:
        occupied=1
        for a,b in edges:
            occupied|=((occupied&FREE[a])<<(1<<a))|((occupied&FREE[b])<<(1<<b))
        # Maximum integer set need not have maximum cardinality. For a matching
        # any independent set extends to a basis, hence the largest mask is a basis.
        return (occupied.bit_length()-1).bit_count()
    # Edge incidence columns are independent iff they contain no cycle.
    basis={}
    for a,b in edges:
        q=(1<<a)|(1<<b)
        while q:
            leading=q.bit_length()
            if leading not in basis:
                basis[leading]=q
                break
            q^=basis[leading]
    return len(basis)


def energies(x,y,fill,initial,focus):
    terms=Counter()
    ceiling=10 if fill else 9
    for w,reply in zip(x,y,strict=True):
        accepted=[]
        for job,r in zip(w,reply,strict=True):
            if not job:
                continue
            if r^y[0][0]:
                accepted.append(job-1)
            elif len(accepted)<ceiling:
                terms[tuple(accepted)]-=1
                terms[tuple(accepted+[job-1])]+=1
        terms[tuple(accepted)]-=2
    relevant=[(term,k) for term,k in terms.items() if k and focus in term]
    costs={}
    for candidate in range(45):
        if candidate!=initial[focus] and candidate in initial:
            continue
        row=[PAIRS[candidate if i==focus else edge] for i,edge in enumerate(initial)]
        costs[candidate]=sum(k*rank([row[j] for j in term],fill) for term,k in relevant)
    check(len(costs)==22,'relocation domain')
    return {k:c-min(costs.values()) for k,c in costs.items()}


def offer(initial,focus,costs,guide,settings,dice):
    scale,_,_,passes,_=settings
    heat=1.45*pow(.048,.5/passes)
    base,guided={},{}
    for k,c in costs.items():
        a,b=PAIRS[k]
        t=0.
        for end in (a,b):
            group=0.
            for j,r in enumerate(initial):
                if j!=focus and end in PAIRS[r]:
                    group+=float(guide[focus,j])
            t+=group
        base[k]=math.exp(-c/heat)
        guided[k]=base[k]*math.exp(scale*t)
    z=sum(guided.values())
    z0=sum(base.values())
    guided_top=max(guided,key=guided.get)
    old_top=max(base,key=base.get)
    def sample(prob,total):
        u=total*dice
        for k in prob:
            u-=prob[k]
            if u<0:
                return k
        raise ValueError('rounding endpoint')
    return ([focus+1,guided_top,old_top,guided[guided_top]/z,base[guided_top]/z0],
            sample(guided,z),sample(base,z0))


def singleton_ok(bank,x,y):
    item=bank[0]
    check(item[:3]==[0,0,0] and len(item[3])==24 and
          all('A'<=s<='J' for s in item[3]),'singleton witness')
    for w,answers in zip(x,y,strict=True):
        busy=set()
        for role,bit in zip(w,answers,strict=True):
            yes=bool(role and item[3][role-1] not in busy)
            check(yes==(bit^y[0][0]),'singleton acceptance')
            if yes:
                busy.add(item[3][role-1])


def begin(x,y,log):
    if not log['moves']:
        singleton_ok(log['bank'],x,y)
        return None
    (single,reserve,fill),adj,clauses=constraints(x,y)
    rng=Shuffle(len(x))
    counts=no_single(adj,clauses,rng) if single else [0,0]
    check(reserve or fill,'no legal search')
    initial=rng.permute(range(45))[:24]
    focus=rng.permute(range(24))[0]
    dice=(rng.pull()>>11)/(1<<53)
    scores=energies(x,y,not reserve,initial,focus)
    return initial,focus,scores,dice,counts,int(reserve)+int(fill)


def alternate(g,log):
    top,best=0,-math.inf
    if log['modulo']:
        return 0
    for i,(kind,energy,_,encoded) in enumerate(log['bank']):
        if energy!=log['best']:
            break
        value=0.
        if kind:
            edges=[set(PAIRS[ord(c)-(65 if c.isupper() else 71)]) for c in encoded]
            for a,e in enumerate(edges):
                for b in range(a):
                    if e&edges[b]:
                        value+=float(g[a,b])
            value=2*value/24
        if value>best:
            best,top=value,i
    return top


def offer_check(log,g,start,m,stats):
    settings=[.9,1,44,80,6] if m=='fresh' else [0 if m=='flat' else .45,0,20,64,5]
    check(log['settings']==settings,'schedule')
    check(alternate(g,log)==log['alt'],'prior scoring within bank')
    stats.update(fits=1,rank_diff=int(log['alt']!=log['main']))
    search=log['search']
    check(search['coordinates']==log['moves']==24*search['sweeps'] and
          search['slots']==22*log['moves'] and
          log['trials']==settings[-1]*search['sweeps']==log['invalid']+search['mutations']
          and 0<=log['different']<=log['moves'],'work identities')
    if start is None:
        check(log['first_offer']==[0]*5 and search['paths']==0 and log['moves']==0,'no offer')
        return 0.
    e,j,c,dice,counts,laws=start
    check([search['equality_nodes'],search['coloring']]==counts and
          search['paths']==laws*settings[2] and not search['leaves'],'initialization')
    predicted,proposed,base=offer(e,j,c,g,settings,dice)
    recorded=log['first_offer']
    gap=max(abs(a-b) for a,b in zip(predicted,recorded,strict=True))
    check(predicted[:3]==recorded[:3] and gap<2e-12,'first offer')
    if m=='flat':
        check(log['different']==0 and not log['largest'],'disabled prior')
    stats.update(offers=1,edge_rank_diff=int(log['alt']!=log['main']),changed_top=int(predicted[1]!=predicted[2]),
                 changed_first_draw=int(proposed!=base),logged_moves=log['moves'],
                 logged_different=log['different'])
    return gap


def linkage(r,graded,m):
    check(r['sha']==graded['sha'],'source grades')
    names={m,m+'-cold'}
    if m in ('flat','real'):
        names|={m+'-rank',m+'-rank-cold'}
    check(set(r['arms'])==set(graded['arms'])==names,'arm coverage')
    total=0
    for key in names:
        cold=key.endswith('-cold')
        info=r['log']['32' if cold else '16']
        ix=info['alt' if '-rank' in key else 'main']
        check(0<=ix<len(info['bank']),'selected bank position')
        law,_,_,enc=info['bank'][ix]
        check(law in (0,1,2) and len(enc)==24,'program width')
        numbers=['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs'.index(c) for c in enc]
        jobs=[list(PAIRS[k]) if law else [k] for k in numbers]
        arm=r['arms'][key]
        check(arm['kind']==('single','reserve','fill')[law] and arm['jobs']==jobs,
              'arm binding')
        grades=graded['arms'][key]
        check(set(grades)==({'32'} if cold else {'16','32'}),'grade horizons')
        check(all(record['artifact']==digest(arm['raw'].encode()) for record in grades.values()),
              'artifact link')
        total+=len(grades)
    return total


def records(name):
    rows=read(ROOT/(name+'.json.gz'))
    check([(r['g'],r['k']) for r in rows]==[(g,k) for g in range(388700,388708) for k in CASES],
          'case order')
    return rows


def audit(directory):
    weights=load(directory)
    by_mode={m:Counter() for m in MODES}
    by_n={str(n):Counter() for n in (16,32)}
    zero=[]
    offered=[]
    discrepancy=loss=0.
    linked=0
    for buyer in BUYERS:
        locks={m:records(m+'-'+buyer) for m in MODES}
        for m in MODES:
            pairs=zip(locks[m],records('go-'+m+'-'+buyer),strict=True)
            linked+=sum(linkage(row,graded,m) for row,graded in pairs)
        for i,data in enumerate(records('tapes-'+buyer)):
            h=data['g']-388700
            x,y=data['x'],data['y']
            check(len(x)==len(y)==32 and all(len(w)==14 for w in x+y) and
                  x[:2]==[[0]*14,[1]+[0]*13] and all(type(v) is int and 0<=v<=24 for w in x for v in w)
                  and all(type(v) is int and v in (0,1) for w in y for v in w)
                  and digest([x,y])==data['sha'],'purchases')
            for cap in ('16','32'):
                n=int(cap)
                xs,ys=x[:n],y[:n]
                prefix=digest([xs,ys])
                f=features(xs,ys)
                start=begin(xs,ys,locks['real'][i]['log'][cap])
                if start is None:
                    if data['k'] in ('Reserve','Fill'):
                        zero.append([buyer,h,data['k'],n])
                else:
                    by_n[cap].update(eligible=1,second_law=int(start[-1]==2),
                                     coloring=int(bool(start[-2][1])))
                prior={}
                for m in MODES:
                    rec=locks[m][i]
                    check(rec['sha']==data['sha'] and set(rec['log'])=={'16','32'},'paid lock')
                    log=rec['log'][cap]
                    check(log['prefix']==prefix,'prefix')
                    key=(h,*PRIORS[m]) if m in PRIORS else None
                    if key not in prior:
                        prior[key]=guidance(f,weights,key)
                    g,meta,delta=prior[key]
                    discrepancy=max(discrepancy,delta)
                    check(all(log[k]==v for k,v in meta.items()),'guide or logit commitment')
                    loss=max(loss,offer_check(log,g,start,m,by_mode[m]))
                    offered.append([prefix,m,meta['logits'],meta['guide'],log['first_offer']])
    return dict(grade_links=linked,parameters=len(weights),decisions=len(offered),conditioned=by_n,
                structural_single=zero,arms=by_mode,receipt=digest(offered),
                peak_float64_error=discrepancy,peak_first_error=loss)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--frozen',type=Path,default=CACHE.parent/'frozen')
    print(canonical(audit(parser.parse_args().frozen)).decode())
