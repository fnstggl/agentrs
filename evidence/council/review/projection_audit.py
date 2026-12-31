"""Reconstruct conditional forecast utilities from saved arbitration programs."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product,combinations
import math
import numpy as np

if __package__:
    from . import latent_draws as latent
else:
    import latent_draws as latent

s=latent.a
check=s.check
MODELS=('start','short','live','shuffle','flat','fresh')
PICKS=(*MODELS,'direct','evidence','union','clock','cut','restore','sham')
LEVELS=[(100-f,m) if z else (f,100-m) for f,m,z in product((3,8,15),(3,8,15),(0,1))]
LIMIT=(1<<64)-1


def random64(seed):
    # Standard MT19937-64, so the proxy stream needs no buyer functions.
    state=[seed]
    for i in range(1,312):
        t=state[i-1]
        state.append((6364136223846793005*(t^(t>>62))+i)&LIMIT)
    i=0
    while True:
        low=(1<<31)-1
        u=(state[i]&~low)|(state[(i+1)%312]&low)
        state[i]=x=state[(i+156)%312]^(u>>1)^(0xb5026f5aa96619e9 if u&1 else 0)
        x^=(x>>29)&0x5555555555555555
        x^=(x<<17)&0x71d67fffeda60000
        x^=(x<<37)&0xfff7eee000000000
        yield x^(x>>43)
        i=(i+1)%312


@cache
def synthetic():
    values=random64(1739760191)
    words=[]
    for i in range(320):
        slots=list(range(1,25))
        if i%2:
            for j in range(24,1,-1):
                k=next(values)*j>>64
                slots[j-1],slots[k]=slots[k],slots[j-1]
            slots=slots[:6]
        words.append([slots[next(values)*len(slots)>>64] for _ in range(25)])
    return np.asarray(words,np.uint8)


def parse(key):
    check(type(key) is str and len(key) in (25,73) and key[0] in ('+','-'),'encoded shape')
    rows=[[0]+[ord(v)-97 for v in key[j:j+24]] for j in range(1,len(key),24)]
    check(len(rows)==3 or key[0]=='-','single appeal')
    return [key[0]=='+',list(map(list,s.ranks(rows)))]


def encode(allow,ranks):
    return ('+' if allow else '-')+''.join(chr(97+k) for row in s.ranks(ranks) for k in row[1:])


def proposals(cloud):
    # Convert positional ballots to rank vectors independently of export code.
    check(cloud.shape==(384,76) and int(cloud[:,0].max())<=3,'draw dimensions')
    modes=cloud[:,0]
    all_orders=cloud[:,1:].reshape(-1,3,25).copy()
    check(np.all(all_orders[modes<2,1:]==0),'dormant slots')
    all_orders[modes<2,1:]=all_orders[modes<2,:1]
    check(np.all(all_orders[:,:,0]==0) and np.all(np.sort(all_orders,2)==np.arange(25)),'draw format')
    return modes==3,np.argsort(all_orders,2).astype(np.uint8)


def rules(draws,items):
    modes,ranks=proposals(draws)
    ballots=np.asarray([v if len(v)==3 else v*3 for m,v in items],np.uint8).reshape(-1,3,25)
    ranks=np.concatenate((ranks,ballots))
    policy=np.r_[modes,np.asarray([m for m,v in items],bool)]
    votes=(ranks[:,:,:,None]>ranks[:,:,None,:]).sum(1)>1
    signature=np.c_[policy,votes.reshape(len(votes),-1)]
    _,ix,inverse=np.unique(np.packbits(signature,axis=1),axis=0,return_index=True,return_inverse=True)
    return votes[ix],policy[ix],inverse.ravel()


def calculate(words,wins,policy):
    # All ballots and words in parallel. A repeated leader always fails.
    x=np.asarray(words)
    k=np.arange(len(wins))[:,None]
    old=leader=x[:,0][None,:]
    results=[]
    for challenger in x[:,1:].T:
        ok=wins[k,challenger,leader]|(policy[:,None]&wins[k,challenger,old])
        ok&=challenger!=leader
        results.append(ok)
        leader=np.where(ok,challenger,leader)
        old=challenger[None,:]
    return np.stack(results,axis=2).reshape(len(wins),-1)


@cache
def statistics(count):
    # No logarithms or approximation in the evidence ordering and heads.
    likelihood=[math.prod(p**n for p,n in zip((100-u,u,100-v,v),count)) for u,v in LEVELS]
    weight=sum(likelihood)
    ll=math.log(weight)-math.log(18*100**sum(count))
    head=[Q(sum(a*b for a,b in zip(likelihood,col)),100*weight) for col in zip(*LEVELS)]
    return weight,ll,head


class Reconstruction:
    def __init__(self,x,y,draws,items):
        masks,policies,ref=rules(draws,items)
        self.draw=ref[:384]
        self.index=ref[384:].tolist()
        paid=calculate(x,masks,policies)
        truth=np.asarray(y,bool).ravel()
        self.counts=list(zip(*[np.count_nonzero((paid==i)&(truth==j),axis=1).tolist()
                                for i,j in product((0,1),repeat=2)]))
        self.cells=[statistics(c) for c in self.counts]
        h=np.asarray([cell[2] for cell in self.cells],float)
        self.z=calculate(synthetic(),masks,policies)
        self.repetitions=np.bincount(self.draw,minlength=len(h))
        self.total=self.z.sum(axis=1).tolist()
        low,high=h.T
        # Compress equivalent posterior votes but retain their original mass.
        mean=low@self.repetitions+((high-low)*self.repetitions)@self.z
        self.mean=mean/384
        self.risk={}
        self.exact={}
        for i in self.index:
            if i not in self.risk:
                pred=np.where(self.z[i],high[i],low[i])
                self.risk[i]=float(np.mean(np.square(self.mean-pred)))

    def exact_rank(self,i):
        # Scale out the common mean-square of the predictive mixture.
        if i not in self.exact:
            a,b=self.cells[i][2]
            n=self.z.shape[1]
            m=self.total[i]
            moment=Q(0)
            for j in np.flatnonzero(self.repetitions):
                matches=int(np.count_nonzero(self.z[i]&self.z[j]))
                u,v=self.cells[j][2]
                one=self.total[j]
                moment+=int(self.repetitions[j])*(a*u*(n-m-one+matches)+a*v*(one-matches)
                           +b*u*(m-matches)+b*v*matches)
            self.exact[i]=(a*a*(n-m)+b*b*m-2*moment/384)/n
        return self.exact[i]


def observe(errors,tag,found,expected,tol=2e-11):
    diff=abs(found-expected)
    check(diff<tol and math.isfinite(found),tag+' mismatch')
    errors[tag]=max(diff,errors[tag])


def bill(n,work,touched,items,model,size):
    # Only posterior formation uses the generator. Subsequent candidate
    # trajectories and synthetic evaluation volume are charged directly.
    count=Counter(1 if len(v)==1 else 2+int(p) for p,v in items[:size])
    occupancy=touched.copy()
    for j in model.index[:size]:
        _,_,miss,hit=model.counts[j]
        occupancy[hit,miss]=1
    fields=work.tolist()
    return [fields[0]+2*n*size,7680*(384+size),int(occupancy.sum()),
            *(fields[2+k]+2*count[k] for k in range(4)),*fields[6:]]


def baseline(x,y,t,work,draws,model,size,errors):
    check(t['queries']==len(x) and t['bank']==384,'cold horizon')
    check(t['draws']==np.bincount(draws[:,0],minlength=4).tolist(),'family draw counts')
    check(t['proposals']+t['accepted']+t['local']==work[6:].tolist(),'native work')
    center=model.index[size:size+4]
    for j,c in enumerate(center):
        observe(errors,'center_ll',t['best_ll'][j],model.cells[c][1])
    # Conventional winner descriptions are supplied. Recreate their utilities.
    projected,conditional=model.index[size+4:size+6]
    observe(errors,'project_ll',t['project_ll'],model.cells[projected][1])
    observe(errors,'project_risk',t['distance'],model.risk[projected])
    observe(errors,'map_risk',t['map_distance'],model.risk[conditional])
    check(model.risk[projected]<=model.risk[conditional]+1.e-12,'conventional selection')
    check(t['map']==t['centers'][t['conditional_family']],'map center')


def compare_all(codes,lookup,model,counts,diagnostics,tag,banks):
    # Compare every unordered pair in the full objective table, including
    # non-winning candidates and cross-bank behavioral aliases.
    def sign(x):
        return int(x>0)-int(x<0)
    ordered=sorted(codes)
    for i,j in combinations(range(len(ordered)),2):
        c,d=ordered[i],ordered[j]
        u,v=lookup[c],lookup[d]
        diff=model.risk[u]-model.risk[v]
        if u!=v and abs(diff)<=1.e-11:
            diff=model.exact_rank(u)-model.exact_rank(v)
        likelihood=model.cells[u][0]-model.cells[v][0]
        counts['pairwise_comparisons']+=1
        counts['equal_distance']+=int(diff==0)
        counts['equal_likelihood']+=int(likelihood==0)
        for t,k,delta in [(0,'distance',diff),(1,'likelihood',likelihood)]:
            observed=codes[c][t]-codes[d][t]
            mismatch=sign(delta)!=sign(observed)
            counts[k+'_order_discrepancies']+=int(mismatch)
            if mismatch:
                check(abs(observed)<4.e-11,'large order error')
                both=[g for g,b in banks.items() if c in b['proposals'] and d in b['proposals']]
                diagnostics.append(dict(scope=tag,sorted_slots=[i,j],field=k,
                    observed_delta=observed,exact_sign=sign(delta),co_members=both))


def select(arms,n,trial,section,model,lookup,counts,issues,tag):
    banks=section['banks']
    values=section['objective']['values']
    check(set(banks)==(set(MODELS) if n==16 else {'fresh'}),'available proposals')
    chosen={}
    for name,bank in banks.items():
        keys=bank['proposals']
        check(keys and len(keys)==len(bank['utility']) and len({lookup[c] for c in keys})==len(keys),
              'effective duplicates')
        ids=[lookup[c] for c in keys]
        low=min(model.risk[j] for j in ids)
        contenders=[i for i,j in enumerate(ids) if model.risk[j]-low<1e-11]
        check(contenders,'projection')
        if len(contenders)==1:
            slot=contenders[0]
        else:
            slot=min(contenders,key=lambda u:model.exact_rank(ids[u]))
            counts['projection_close']+=1
            counts['projection_exact_tie']+=int(sum(model.exact_rank(ids[u])==
                       model.exact_rank(ids[slot]) for u in contenders)>1)
        stored=min(keys,key=lambda c:values[c][0])
        if stored!=keys[slot]:
            check(abs(values[stored][0]-values[keys[slot]][0])<2e-11,'rank discrepancy')
            issues.append([*tag,name,'risk',slot,keys.index(stored)])
        chosen[name]=stored
        counts['banks']+=1
        counts['proposals']+=len(keys)
    if n==16:
        keys=banks['live']['proposals']
        utilities=banks['live']['utility']
        chosen['direct']=keys[max(range(len(keys)),key=utilities.__getitem__)]
        chosen['evidence']=max(keys,key=lambda c:values[c][1])
        exact=max(keys,key=lambda c:model.cells[lookup[c]][0])
        if chosen['evidence']!=exact:
            check(abs(values[chosen['evidence']][1]-values[exact][1])<2e-11,'evidence discrepancy')
            issues.append([*tag,'evidence','likelihood',keys.index(exact),keys.index(chosen['evidence'])])
        counts['evidence_tie']+=int(sum(model.cells[lookup[c]][0]==model.cells[lookup[exact]][0]
                                        for c in keys)>1)
        chosen.update({name:chosen['live'] for name in ('sham','cut','clock','restore')})
        base=section['baseline']
        lead=chosen['live']
        delta=model.risk[lookup[base]]-model.risk[lookup[lead]]
        if abs(delta-1e-12)<1e-11:
            delta=model.exact_rank(lookup[base])-model.exact_rank(lookup[lead])
        better=delta>Q(1,10**12)
        chosen['union']=lead if better else base
        counts['union_uses_live']+=int(better)
        counts['baseline_strict_vs_live']+=int(delta<0)
        counts['equal_baseline_distance']+=int(delta==0)
        counts['identical_live_baseline']+=int(lookup[base]==lookup[lead])
    for label,c in chosen.items():
        lock=arms[label+('-cold' if n==32 else '')]
        default=label if label in MODELS else 'live'
        check(lock['work']==dict(key=c,bank=default) and
              [lock['appeal'],lock['ranks']]==parse(c),'selected '+label)
        components=[banks[default]['cost'],section['charge'],lock['emission']]
        if label=='union':
            components.append(trial['cost'])
        expected=dict(cpu=sum(t['cpu'] for t in components),wall=sum(t['wall'] for t in components),
                      kib=max(t['kib'] for t in components))
        check(lock['cost']==expected,'charge composition')
        counts['locked']+=1
    return chosen


def section_record(x,y,section,pilot,arms,tag,counts,errors,issues,diagnostics,folder):
    n=len(x)
    check(section['prefix']==s.digest([x,y]),'deadline')
    ref=pilot['arms']['projected'+('-cold' if n==32 else '')]
    work=ref['work']
    codes=section['objective']['values']
    check(encode(ref['appeal'],ref['ranks'])==section['baseline'] and
          parse(section['baseline'])==work['project'],'baseline')
    supplied={section['baseline']}
    for bank in section['banks'].values():
        supplied.update(bank['proposals'])
    check(set(codes)==supplied,'objective membership')
    keys=sorted(supplied)
    items=[parse(c) for c in keys]+work['centers']+[work['project'],work['map']]
    draws,workload,touched=latent.saved(x,y,folder)
    model=Reconstruction(x,y,draws,items)
    lookup=dict(zip(keys,model.index[:len(keys)]))
    baseline(x,y,work,workload,draws,model,len(keys),errors)
    check(model.index[-2]==lookup[section['baseline']],'rank mapping')
    check(section['objective']['bill']==bill(n,workload,touched,items,model,len(keys)),
          'objective charges')
    for key,i in lookup.items():
        cost,ll=codes[key]
        observe(errors,'candidate_ll',ll,model.cells[i][1])
        observe(errors,'candidate_risk',cost,model.risk[i])
    compare_all(codes,lookup,model,counts,diagnostics,tag,section['banks'])
    chosen=select(arms,n,ref,section,model,lookup,counts,issues,tag)
    counts.update(blocks=1,latent=384,distinct_latent=len(set(model.draw)),
                  objectives=len(keys),distinct_objectives=len(set(lookup.values())),
                  synthetic_frames=7680*(384+len(keys)),
                  charged_trajectories=section['objective']['bill'][0])
    return [*tag,section['prefix'],s.digest(draws.tobytes()),s.digest(codes),s.digest(chosen)]


def audit(folder=None,buyers=latent.BUYERS):
    errors=Counter()
    issues=[]
    diagnostics=[]
    rows=[]
    summaries={}
    for buyer in buyers:
        tapes,results,decisions=[s.read(latent.BASE,t+'-'+buyer) for t in ('tapes','fit','ballots')]
        counts=Counter()
        for key,tape in tapes.items():
            pilot=results[key]
            case=decisions[key]
            check(case['sha']==pilot['sha']==tape['sha'],'archive linkage')
            check(set(case['arms'])==set(PICKS)|{'fresh-cold'} and
                  set(case['blocks'])=={'16','32'},'arm set')
            for n in (16,32):
                x,y=latent.prefix(tape,n)
                tag=(buyer,*key,n)
                rows.append(section_record(x,y,case['blocks'][str(n)],pilot,case['arms'],
                                           tag,counts,errors,issues,diagnostics,folder))
        summaries[buyer]=counts
    total=Counter()
    for counts in summaries.values():
        total.update(counts)
    return dict(inputs=s.digest(rows),records=summaries,total=total,
                predictions=s.digest(synthetic().tolist()),max_error=errors,
                decision_differences=issues,ordering_differences=diagnostics)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache')
    parser.add_argument('--buyer',choices=latent.BUYERS)
    args=parser.parse_args()
    print(s.canonical(audit(args.cache,(args.buyer,) if args.buyer else latent.BUYERS)).decode())
