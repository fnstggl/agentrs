"""Independent readback of changeover acquisitions and true-structure heads."""
from collections import Counter
from itertools import product,groupby
from math import isfinite
from pathlib import Path
from random import Random
import gzip
import json
import sys
import numpy as np

if __package__:
    from . import check_switch as c
else:
    import check_switch as c

check=c.check
GROUPS=range(102300,102308)
BUYERS=('balanced','variance','active')


def archive(folder,stage,buyer):
    raw=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    data=json.loads(raw)
    check(raw==c.canonical(data),'archive')
    check([(z['g'],z['k']) for z in data]==list(product(GROUPS,c.LAWS)),'orders')
    return data


def balanced():
    rng=Random(35371)
    jobs=iter([j for _ in range(18) for j in reversed(rng.sample(range(10),10))])
    out=list(c.OPEN)
    for _ in range(15):
        out.extend(([v for _ in range(4) for v in [next(jobs)]*2],
                    [next(jobs) for _ in range(8)]))
    return out


def menu():
    rng=Random(72123)
    choices=balanced()
    for j in range(1536):
        n=1+rng.randrange(8) if j%7==0 else 8
        if j%4==0:
            a,b=rng.sample(range(10),2)
            w=[a,a,b,b]*2
        elif j%4==1:
            w=rng.sample(range(10),8)
        elif j%4==2:
            w=[i for i in rng.sample(range(10),4) for _ in range(2)]
        else:
            w=[]
            while len(w)<8:
                t=rng.randrange(10)
                w.extend([t]*(1+rng.randrange(3)))
        choices.append(w[:n])
    return [list(w) for w in dict.fromkeys(map(tuple,choices))]


def dictionary(choices,patterns):
    # Collapse to a stream of demands qualified to take effect. For
    # confirmation, a qualifying demand occurs only at equal adjacent bits.
    all_bits=np.full((len(choices),8),10,dtype=np.int16)
    for j,row in enumerate(choices):
        all_bits[j,:len(row)]=row
    rows=np.column_stack((patterns,np.full(len(patterns),-1,dtype=np.int8)))
    stream=rows[:,all_bits]
    def changes(values):
        previous=np.zeros(values.shape[:-1],np.int8)
        total=previous.copy()
        for current in np.moveaxis(values,2,0):
            take=current>=0
            total+=take&(previous!=current)
            previous[take]=current[take]
        return total.T
    return changes(stream),changes(np.where(stream[:,:,1:]==stream[:,:,:-1],stream[:,:,1:],-1))


def variance():
    trials=menu()
    prior=[t for t in product(range(-1,2),repeat=10) if min(map(t.count,range(-1,2)))>1]
    rng=np.random.default_rng(585681)
    draws=rng.integers(len(prior),size=1536)
    duplicates=sum(len(set(t))<3 for t in draws.reshape(-1,3))
    patterns=np.asarray(prior,np.int8)[draws]
    scales=1.5+4*rng.random((512,3))
    columns=[]
    for counts in dictionary(trials,patterns):
        columns.append(np.einsum('ijh,jh->ij',counts.reshape(-1,512,3),scales))
    table=np.hstack(columns)+(8+4*rng.random(1024))
    table-=table.mean(axis=1,keepdims=True)
    cov=(table@table.T)/1024
    order=[]
    gains=[]
    for j in range(32):
        # Recondition from the original Gram matrix with the entire
        # previously chosen subset. No recursive Cholesky updates.
        residual=cov.diagonal().copy()
        if j:
            cross=cov[:,order]
            coeff=np.linalg.solve(cov[np.ix_(order,order)]+np.eye(j)/16,cross.T)
            residual-=np.sum(cross*coeff.T,axis=1)
        best=j if j<2 else int(residual.argmax())
        gains.append(float(residual[best]))
        order.append(best)
    return [trials[i] for i in order],gains,len(trials),int(duplicates)



def prefixes():
    all_rows=np.asarray([t for t in product(range(3),repeat=10) if min(map(t.count,range(3)))>=2],int)
    change=np.ones(len(all_rows),bool)
    result=[1]
    for i in range(1,11):
        change[1:]=np.any(np.diff(all_rows[:,:i],axis=0)!=0,axis=1)
        result.append(int(change.sum()))
    return result


def initial_mass(y):
    # Condition the approximate Gaussian head by the two-row observation
    # covariance. All balanced static assignments coincide by exchangeability.
    from math import erfc,exp,log,sqrt
    from itertools import combinations_with_replacement
    first=np.array(y[:2])*(1 if y[0]>=0 else -1)
    ridge=3/64
    anchor=np.array([10.,3.5,3.5,3.5])
    def evidence(z):
        a=np.array([[1.,0,0,0],[1.,*z]])
        delta=first-a@anchor
        S=np.eye(2)+a@a.T/ridge
        err=np.linalg.solve(S,delta)
        est=anchor+a.T@err/ridge
        var=np.linalg.inv(ridge*np.eye(4)+a.T@a).diagonal()/16
        total=-float(np.linalg.slogdet(S)[1])/2-8*float(delta@err)
        for d,v in zip(abs(est-anchor),var):
            total+=min(4,d*d)*.375
            edge=2-d
            if edge<0 or edge**2<12*v:
                z=edge/sqrt(v)
                total+=(-.5*z*z-log(-z)-.919 if z< -6 else log(erfc(-z/sqrt(2))/2))
        return total
    old=evidence((2,0,0))
    dynamic=[]
    for code in combinations_with_replacement(range(3),3):
        mult=[1,3,6][len(set(code))-1]
        prior=mult
        for i,t in enumerate(code):
            prior*=(13650-code[:i].count(t))/(40950-i)
        dynamic.append(log(prior)+evidence([int(v==1) for v in code]))
    peak=max([old,*dynamic])
    static=exp(old-peak)
    new=sum(exp(v-peak) for v in dynamic if v>=max(dynamic)-38)
    masses=np.array([2*static,static,new,new])
    return masses/masses.sum()


def active_check(records):
    widths=[0,1,3,4,4,5,6,6,7,8,8,9]+[10]*20
    sizes=prefixes()
    high=0.
    total=Counter()
    for row in records:
        d=row['data']
        obs=d['events']
        check(len(obs)==32,'event count')
        before=[z['before'] for z in obs]+[d['work']]
        counts=Counter()
        known=set()
        for n,(w,event) in enumerate(zip(d['x'],obs,strict=True)):
            cur,nxt=before[n:n+2]
            check(cur['observations']==n and cur['width']==len(known),'readiness')
            old=len(known)
            known.update(w)
            width=widths[n]
            check(known==set(range(width)) and w not in d['x'][:n],'alphabet')
            if n<2:
                check(event['opening'],'opening')
            else:
                check(len(event['masses'])==4 and min(event['masses'])>=0 and
                      abs(sum(event['masses'])-1)<1e-9 and 0<=event['entropy']<6,'probabilities')
                if n==2:
                    check(abs(event['masses'][2]-event['masses'][3])<1e-12,'initial twin weights')
                    high=max(high,max(abs(initial_mass(d['y'])-event['masses'])))
                m=event['menu']
                s=min(m,96)
                counts.update(draws=384+2048,design_predictions=384*m+2048*s,
                              entropy_scores=m+s,net_offers=m)
            for j in ('draws','design_predictions','entropy_scores'):
                check(cur[j]==counts[j],'acquisition accounting')
            check(cur['proposed']-cur['menu_omitted']==counts['net_offers'],'offers consumed')
            check(cur['draws']+5*cur['rate_clips']<=cur['rate_draws']<=6*cur['draws'],
                  'rate sampling')
            check(not nxt['complete'] and nxt['cap']==180000 and
                  all(0<nxt[t]<=nxt['cap'] for t in ('immediate_bank','confirm_bank')),'banks')
            def delta(field):
                return nxt[field]-cur[field]
            prev=cur['immediate_bank']+cur['confirm_bank']
            left=nxt['immediate_bank']+nxt['confirm_bank']
            mid=delta('cartesian')//27-prev if width-old==2 else 0
            check(mid>=0 and delta('cartesian')==(27 if width>old else 1)*(prev+mid),
                  'prefix depth')
            check(delta('prefix_columns')==2*sizes[width] and
                  delta('children')-delta('impossible')-delta('trimmed')-delta('score_pruned')
                  ==mid+left,'branch accounting')
            available=delta('children')-delta('impossible')
            tested=delta('updates')-2101
            check(tested==available if not mid else left<=tested<=available-mid,'regressions')
        check(before[-1]['observations']==32 and before[-1]['width']==10,'complete tape')
        total.update({j:before[-1][j] for j in ('draws','proposed','menu_omitted','trimmed',
                     'score_pruned','entropy_scores','updates','design_predictions','rate_clips')})
    check(high<1e-9,'initial posterior')
    return dict(counters=total,initial_error=float(high))

def design(folder,buyer):
    if buyer=='active':
        return None,{}
    actual=json.loads((folder/f'{buyer}.json').read_bytes())
    work=actual['bill']
    summary={'cost':actual['cost']}
    if buyer=='balanced':
        sequence=balanced()
        check(work=={'submitted':32},'balanced work')
    else:
        sequence,gains,n,d=variance()
        check(work['submitted']==32 and work['candidates']==n and work['one_switch']==3072*n,
              'variance work')
        error=max(abs(u-v) for u,v in zip(work['gains'],gains,strict=True))
        check(error<1e-8,'variance gains')
        summary.update(max_gain_error=error,trials=n,sample_duplicates=d)
    check(sequence==actual['x'],'design')
    single=[j+1 for j,w in enumerate(sequence) if any(len(list(q))==1 for _,q in groupby(w))]
    summary.update(may_distinguish=single)
    return sequence,summary


def price(t,limit):
    check(all(isfinite(t[j]) and t[j]>=0 for j in ('cpu','wall')) and
          type(t['kib']) is int and t['kib']>0,'reported resources')
    return t['cpu']>limit or t['kib']>4*1024**2


def evidence(row,blind=None):
    g,k,d=row['g'],row['k'],row['data']
    x,y=d['x'],d['y']
    check(row['sha']==c.sha([x,y]) and len(y)==len(x)==32,'prefix')
    check(y==c.replay(g,k,x),'observation stream')
    check(row['prices']=={str(n):c.charges(x[:n]) for n in (16,32)},'bill')
    if blind is not None:
        check(x==blind and d['events']==[] and d['work']=={'precomputed':32},'blind')
    return x,y


def rank(rows):
    # Preserve rank by integer row operations without floating tolerances.
    w=[list(map(int,row)) for row in rows]
    r=0
    for j in range(3):
        i=next((q for q in range(r,len(w)) if w[q][j]),None)
        if i is None:
            continue
        w[i],w[r]=w[r],w[i]
        for u in range(r+1,len(w)):
            w[u]=[w[r][j]*x-w[u][j]*z for x,z in zip(w[u],w[r])]
        r+=1
    return r


def score(saved,matrix,y,target):
    n=len(y)
    coef=c.head(matrix[:n],y)
    pred=c.forecast(matrix[n:],coef)
    errors=[abs(q-z) for q,z in zip(pred,target,strict=True)]
    success=sum(v<=2.5 for v in errors)
    check(saved['counts']==c.sha(np.asarray(matrix,dtype='<i4').tobytes()),'features')
    check(saved['hits']==success and abs(saved['absolute']-sum(errors))<1e-7,'loss')
    head_diff=max(abs(a-b) for a,b in zip(saved['head'],coef,strict=True))
    pred_diff=max(abs(a-b) for a,b in zip(saved['pred'],pred,strict=True))
    check(head_diff<1e-9 and pred_diff<1e-8,'calibration or prediction')
    check(min(abs(z-2.5) for z in errors)>1e-8,'boundary needs exact check')
    return head_diff,pred_diff


def order_witness(spec,actual):
    rec=spec['recipe']
    a=rec[0].index(1)
    b=rec[0].index(0)
    opposed=[int({z[a],z[b]}=={0,1}) for z in rec]
    for key,n in (('probe',2),('pair',4)):
        lines=actual[key]
        check(lines==[[a,a,b,b]*n,[a]*(2*n)+[b]*(2*n)],'witness')
        if n==2:
            c.charges(lines)
        check(Counter(lines[0])==Counter(lines[1]),'same class counts')
        for k in c.LAWS[3:]:
            x,y=(c.channels(k,rec,w) for w in lines)
            check([u-v for u,v in zip(x,y)]==[t*2*(n-1) for t in opposed],'timing')
    totals=[c.clean(spec,w) for w in actual['pair']]
    check(actual['costs']==totals and abs(totals[0]-totals[1])>=9,'gap')
    check(c.channels('Immediate',rec,[a])[0]==1 and c.channels('Confirm',rec,[a])==[0,0,0],
          'single job distinguishes')


def check_true(tape,saved,blind):
    g,k=tape['g'],tape['k']
    x,y=evidence(tape,blind)
    d=c.world(g,k)
    goals=c.goals(g)
    target=[c.clean(d,w) for w in goals]
    check((saved['g'],saved['k'])==(g,k) and saved['target']==target and
          saved['goal_sha']==c.sha(goals),'goals')
    raw=c.vm.build(k,d['recipe']).dump().encode()
    m=c.Machine(raw)
    check(saved['raw']==c.sha(raw) and all(saved[j]==m.cost[j] for j in ('cells','nodes','bytes')),
          'reference graph')
    matrix=c.execute(raw,x+goals)
    check(matrix==[c.channels(k,d['recipe'],w) for w in x+goals],'terminal')
    parameters=[d['sign']*v for v in [d['offset'],*d['rates']]]
    exact=c.forecast(matrix[32:],parameters)
    check(exact==target and min(abs(t+z) for t,z in zip(target,exact))>2.5 and
          saved['exact']==128 and saved['inverted']==0,'reference and opposite')
    if k in c.LAWS[3:]:
        order_witness(d,saved['proof'])
    else:
        check(saved['proof'] is None,'static')
    results=[]
    for n in (16,32):
        z=saved['caps'][str(n)]
        check(rank(matrix[:n])==z['rank'],'rank')
        dr,dp=score(z,matrix[:n]+matrix[32:],y[:n],target)
        results.append([z['hits'],z['absolute'],z['rank'],dr,dp])
    return results


def readback(folder,buyer):
    sequence,bill=design(folder,buyer)
    logs=archive(folder,'tapes',buyer)
    if buyer=='active':
        bill=active_check(logs)
    truth=json.loads((folder/f'check-{buyer}.json').read_bytes())
    groups={k:[] for k in c.LAWS}
    meters={n:Counter() for n in ('16','32')}
    paired={}
    for row,record in zip(logs,truth,strict=True):
        g,k=row['g'],row['k']
        groups[k].append(check_true(row,record,sequence))
        paired[g,k]=row['data']
        for n in meters:
            meters[n].update(row['prices'][n])
    split=[]
    for g in GROUPS:
        u,v=(paired[g,k] for k in c.LAWS[3:])
        different=next((j for j in range(32) if u['y'][j]!=v['y'][j]),32)
        check(different>=2 and u['x'][:different+1]==v['x'][:different+1],'twins')
        split.append(different+1)
    collection={}
    for k,rows in groups.items():
        table=np.array(rows)
        delta=table[:,1,0]-table[:,0,0]
        collection[k]=dict(hits=table[:,:,0].sum(0).astype(int).tolist(),
               absolute=np.round(table[:,:,1].sum(0),8).tolist(),
               ranks=table[:,:,2].astype(int).tolist(),gain=delta.astype(int).tolist())
    largest=np.array(list(groups.values())).max((0,1,2))
    return dict(source=[c.sha(logs),c.sha(truth)],cases=len(logs),terminal=160*len(logs),
                nominal=len(logs)*128,scores=collection,max_head_error=largest[3],
                max_prediction_error=largest[4],first_different=split,prices=meters,design=bill,
                acquire_cpu=round(sum(d['cost']['cpu'] for d in logs),6),
                over=sum(price(d['cost'],30) for d in logs))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('changeover')
    print(c.canonical({b:readback(folder,b) for b in sys.argv[2:] or BUYERS}).decode())
