"""Reconstruct Pairs service using the independent practice math."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import sys
import time
import numpy as np

if __package__:
    from . import read_distribution as rd
else:
    import read_distribution as rd

check=rd.check
digest=rd.digest
METHODS=('fresh','cache','increment','erase','warm')
CALLS=(16,20,24,32)
KINDS=('Keep','Code','Single','Static','Sticky')
FIRST=1013200
POW=7**np.arange(8)
WIDTH=40320


def local_theta(root,h,proof):
    point=json.loads((root/str(h)/'500.json').read_bytes())
    check(point['h']==h and point['step']==500 and
          point['seal']==digest(point['weights']) and proof['end']==digest(point),'training seal')
    w=np.frombuffer(bytes.fromhex(point['weights']['real']),'<f8')[:216]
    check(proof['updates'][-1][0][-1]==digest(w),'live parameters')
    return w


def device(g,k):
    rng=np.random.default_rng(g)
    p=[rng.permutation(8).tolist() for _ in range(6)]
    offset=int(rng.integers(8))
    if k in ('Keep','Code'):
        p=[list(range(8))]*6
        offset=int(k=='Code')
    if k=='Single':
        p=[p[0]]*6
    return [int(k=='Sticky'),p],offset


def menus(seed,m):
    rng=np.random.default_rng(seed)
    x=np.zeros((m,6),int)
    for row in x:
        for j in range(6):
            labels=rng.choice(8,int(rng.integers(2,5)),replace=False)
            row[j]=int((1<<labels).sum())
    return np.vstack((x,rng.integers(1,256,size=x.shape)))


def tally(spec,x):
    mode,p=spec
    priority=np.asarray(p).argsort(1)
    z=None
    for menu in np.asarray(x).T:
        on=menu[:,None]&(1<<np.arange(8))
        pick=np.where(on[:,None,:],priority,8).argmin(-1)
        if mode and z is not None:
            pick=np.where(menu[:,None]&(1<<z),z,pick)
        z=pick
    return (z[:,:,None]==np.arange(8)).sum(1)


def pairs(h):
    rng=np.random.default_rng([475913,h])
    deck=rng.permutation([(1<<j)+(1<<k) for j in range(8) for k in range(j+1,8)])
    extra=np.column_stack((rng.integers(1,256,size=(28,2)),deck))
    return [[1,1,1],[2,2,2],[1,1,255],[2,2,255]]+extra.tolist()


def price(parts):
    return {k:sum(z[k] for z in parts) if k!='kib' else max(z[k] for z in parts)
            for k in ('cpu','wall','kib')}


def meter(c):
    check(set(c)=={'cpu','wall','kib'} and all(np.isfinite(v) and v>=0 for v in c.values()),'meter')


def ok(c,seconds=5):
    meter(c)
    return c['cpu']<=seconds and c['kib']<=524288


def verify_orders(t):
    g,k=t['g'],t['k']
    spec,c=device(g,k)
    x=pairs(g-FIRST)
    y=np.roll(tally(spec,x),c,axis=1).tolist()
    check(t['work']==dict(draw='pairs',index=g-FIRST) and t['events']==[],'buyer')
    check((t['x'],t['y'])==(x,y) and digest([x,y])==t['sha'],'purchase')
    check(t['seals']==[digest([x[:j],y[:j],w]) for j,w in enumerate(x)],'order seal')
    check((t['moves'],t['replies'],t['fields'],t['resets'],t['extra_moves'])==
          (160,256,768,32,0) and t['ok']==ok(t['cost']),'purchase price')
    meter(t['replay'])
    goals=menus([712350,g],128)
    return goals,np.roll(tally(spec,goals),c,axis=1)


def respond(table,masks,sticky,ids):
    a=np.asarray(masks)
    if not sticky:
        return table[a[:,-1,None],ids[None,:]]
    z=None
    for offered in a.T:
        best=table[offered[:,None],ids[None,:]]
        if z is None:
            z=best
        else:
            z=np.where((offered[:,None]&(1<<z))>0,z,best)
    return z


def mass(theta,indices,truth,skip,old):
    if not skip and old is None:
        return rd.propagate(theta,indices,truth)[0][0]
    check(skip==2,'abbreviation')
    logit=np.zeros((1,WIDTH))
    if old is not None:
        value=np.log(old)
        logit[0]=(value-value.mean())*.5
    prior=rd.aggregate(indices,np.full_like(logit,1/WIDTH))
    layer=theta.reshape(9,24)
    message=np.zeros_like(truth)
    for step in (3,4):
        now=rd.aggregate(indices,rd.normalized(logit))
        ln=np.log((truth+.02)/(now+.02))
        features=np.column_stack([v.ravel() for v in
           (truth,now,prior,truth-now,ln,np.full_like(ln,step*.25),message,np.ones_like(ln))])
        message=(np.tanh(features@layer[:8])@layer[8]).reshape(truth.shape)+ln/4
        logit+=rd.back(indices,message)/np.sqrt(indices.shape[1])
    return rd.normalized(logit)[0]


def pool(p,v,t):
    rng=np.random.default_rng([664891,len(v)])
    q=rng.random((12,128,8))
    controls=rng.random(512)
    c=np.cumsum(p)
    c[-1]=1.
    ids=np.searchsorted(c,q,'right')
    sample=np.searchsorted(c,controls,'right')
    trace=digest(q.tobytes()+controls.tobytes())
    assigned=np.zeros((128,6),int)
    histogram=np.zeros((128,len(v),8),int)
    row=np.arange(len(v))
    seat=np.arange(128)
    logs=[]
    for j,draw in enumerate(ids):
        slot=j%6
        if j>=6:
            old=assigned[:,slot]
            hits=t[:,old].T
            histogram[seat[:,None],row,hits]-=1
        space=histogram<v
        # Evaluate the direct marginal improvement of each of eight offers.
        tally_votes=np.stack([space[seat[:,None],row,t[:,candidate].T].sum(1) for candidate in draw.T],1)
        which=tally_votes.argmax(1)
        chosen=draw[seat,which]
        if j>=6:
            keep=space[seat[:,None],row,hits].sum(1)
            chosen=np.where(keep>=tally_votes[seat,which],old,chosen)
        assigned[:,slot]=chosen
        histogram[seat[:,None],row,t[:,chosen].T]+=1
        logs.append([digest(draw.astype('<u2')),digest(tally_votes.astype('u1')),
                     digest(chosen.astype('<u2'))])
    correct=np.minimum(histogram,v).sum((1,2))
    return assigned,correct,sample,dict(quantiles=trace,proposals=digest(logs),
                                         bank=digest(assigned.astype('<u2')))


def propose(theta,path,mode,v,live,table,scenario,ranks,skip,old):
    indices=path[None,2:]+8*np.arange(len(v)-2)[None,:,None]
    post=mass(theta,indices,v[None,2:]/6.,skip,old)
    dist=np.where(live,post,0.)
    dist/=dist.sum()
    profiles,hit,sample,log=pool(dist,v,path)
    votes=respond(table,scenario,mode,sample)
    expected=6*(votes[:,:,None]==np.arange(8)).sum(1)
    forecast=respond(table,scenario,mode,profiles.ravel()).reshape(96,128,6)
    counts=(forecast[:,:,:,None]==np.arange(8)).sum(axis=2)
    errors=np.abs(512*counts-expected[:,None,:]).sum((0,2))
    winner=min(range(128),key=lambda i:(-hit[i],errors[i]))
    log.update(steps=4-skip,mass=digest(post),selection=digest(errors.astype('<i8')),choice=winner,
               carried=old is not None)
    return [mode,ranks[profiles[winner]].tolist()],log,post


def represent(spec):
    # Independent ordering and deduplication of the integer nodes.
    ops=[]
    seen={}
    def add(name,*args):
        item=(name,*args)
        if item not in seen:
            seen[item]=len(ops)
            ops.append(item)
        return seen[item]
    def const(u):
        return add('constant',u)
    masks=tuple((v>>i)&1 for i in range(9) for v in range(256))
    x=add('input')
    yes=const(1)
    test=[add('compare',add('gather',x,masks[i*256:i*256+256]),yes) for i in range(8)]
    value=const(0)
    state=[]
    for j,row in enumerate(spec[1]):
        current=const(row[-1])
        for i in row[6::-1]:
            current=add('select',test[i],const(i),current)
        if spec[0]:
            state.append(8)
            before=add('read',j)
            r=add('affine',before,256,0)
            keep=add('compare',add('gather',add('combine',x,r),masks),yes)
            current=add('select',keep,before,current)
            add('write',j,current)
        value=add('combine',value,add('gather',current,tuple(POW.tolist())))
    return rd.canonical(dict(initial=state,nodes=ops,out=value))


def execute(raw,x):
    v=json.loads(raw)
    check(len(v['nodes'])<=256 and len(v['initial'])<=32 and
          len(v['nodes'])+sum(len(r[2]) for r in v['nodes'] if r[0]=='gather')<=65536,'VM budget')
    registers=list(v['initial'])
    for mask in np.asarray(x).T:
        writes=registers.copy()
        val=[]
        for name,*r in v['nodes']:
            if name=='input': u=mask
            elif name=='constant': u=r[0]
            elif name=='gather': u=np.asarray(r[1])[val[r[0]]]
            elif name=='compare': u=val[r[0]]==val[r[1]]
            elif name=='select': u=np.where(val[r[0]],val[r[1]],val[r[2]])
            elif name=='combine': u=val[r[0]]+val[r[1]]
            elif name=='read': u=registers[r[0]]
            elif name=='affine': u=val[r[0]]*r[1]+r[2]
            elif name=='write':
                writes[r[0]]=val[r[1]]
                u=None
            else: raise ValueError('opcode')
            val.append(u)
        registers=writes
    value=val[v['out']]
    counts=(value[:,None]//POW)%7
    check((value==counts@POW).all() and (counts.sum(1)==6).all(),'integer decoding')
    return counts


def score(t,n,spec,goal,raw,cache):
    x=np.asarray(t['x'][:n])
    y=np.asarray(t['y'][:n])
    if raw not in cache:
        gx,gold=goal
        projected=execute(raw,gx)
        check(np.array_equal(projected,tally(spec,gx)),'goal execution')
        cache[raw]=projected
    gx,gold=goal
    paid=execute(raw,x)
    check(np.array_equal(paid,tally(spec,x)),'paid execution')
    loss=[int(abs(paid-np.roll(y,-i,axis=1)).sum()) for i in range(8)]
    best=min(range(8),key=lambda i:loss[i])
    shown=np.roll(cache[raw],best,axis=1)
    overlap=6-(np.abs(shown-gold).sum(1)//2)
    hits=overlap.reshape(2,-1).sum(1).tolist()
    return dict(feature=digest(cache[raw].astype('u1')),prediction=shown.astype('u1').tobytes().hex(),
                artifact=digest(raw),head=best,errors=loss,strata=hits,
                prefix=digest([t['x'][:n],t['y'][:n]]))


def report(t,prior,item,theta,ranks,table,scenario,metrics):
    check(all((t['g'],t['k'],t['sha'])==(u['g'],u['k'],u['sha']) for u in (item,prior)),
          'service dataset')
    goal=verify_orders(t)
    check(item['table_bytes']==ranks.nbytes+table.nbytes and item['buyer']==t['cost'],'setup')
    meter(item['init'])
    check(set(item['steps'])==set(map(str,CALLS)),'deadlines')
    cumulative={m:item['init'] for m in METHODS}
    states={m:[] for m in METHODS}
    cache={}
    for n in CALLS:
        x=t['x'][:n]
        y=t['y'][:n]
        v=np.roll(y,-y[0].index(6),axis=1)
        law=int(v[2].argmax()!=v[3].argmax())
        path=respond(table,x,law,np.arange(WIDTH))
        allowed=(v[np.arange(n)[:,None],path]>0).all(0)
        routes=path[None,2:]+8*np.arange(n-2)[None,:,None]
        direct=(not law) and np.all(v.max(1)==6)
        uniform=np.empty((0,8)) if direct else rd.aggregate(routes,np.full((1,WIDTH),1/WIDTH))[0]
        check(allowed.any(),'survivors')
        expected={}
        deadline=item['steps'][str(n)]
        check(set(deadline)==set(METHODS),'methods')
        for m in METHODS:
            j=deadline[m]
            log=j['log']
            before=states[m]
            begin=0 if not before else len(before[0])
            old=None
            prior_rows=0
            if before:
                check(np.array_equal(path[:begin],before[0]),'prior mapping')
                if len(before)>1:
                    keep=(v[np.arange(begin,n)[:,None],path[begin:]]>0).all(0)
                    check(np.array_equal(allowed,before[1]&keep),'filter')
                    prior_rows=len(before[2])
                    check(np.array_equal(uniform[:prior_rows],before[2]),'saved moments')
                if len(before)==4:
                    old=before[3]
            details=dict(start=begin,mapped=n-begin,support=int(allowed.sum()),fitted=n)
            carried=[]
            if direct:
                spec=[0,6*[ranks[np.flatnonzero(allowed)[0]].tolist()]]
            else:
                skip=2*int(n>16 and m in ('erase','warm'))
                key=(skip,old is None)
                if key not in expected:
                    expected[key]=propose(theta,path,law,v,allowed,table,scenario,ranks,skip,old)
                spec,proposals,weights=expected[key]
                details.update(proposals,saved_rows=prior_rows)
                if m=='warm':
                    carried=[weights]
            check(log==details and spec==j['spec'],('decision',t['g'],t['k'],n,m,
                  [k for k in log if log[k]!=details.get(k)]))
            if m=='cache':
                states[m]=[path[:16]]
            elif m!='fresh':
                states[m]=[path,allowed,uniform,*carried]
            check(j['state']==[digest(z) for z in states[m]] and
                  j['size']==sum(z.nbytes for z in states[m]),'state bytes')
            raw=represent(spec)
            if n in (16,32) and m=='fresh':
                end=prior['arms']['learned' if n==16 else 'learned-cold']
                check(end['raw'].encode()==raw and end['sha']==digest(raw) and end['spec']==spec,
                      'original fresh')
            scored=score(t,n,spec,goal,raw,cache)
            r=j['result']
            meter(j['work'])
            meter(r['fee'])
            meter(r['execution'])
            charged=price([j['work'],r['fee']])
            cumulative[m]=price([cumulative[m],charged])
            check(charged==j['cost'] and cumulative[m]==j['cumulative'],'charges')
            at_call=price([item['init'],j['work'],r['fee']]) if n==16 else charged
            passed=t['ok'] and ok(at_call) and ok(cumulative[m],20)
            scored.update(ok=passed,q=sum(scored['strata'])/1536 if passed else 0.)
            check(all(r[a]==b for a,b in scored.items()),'scores')
            metrics['decisions']+=1
            metrics['missed']+=int(not passed)
            metrics['mapped_'+m]+=n-begin
            metrics['rows_'+m]+=n
            metrics['steps_'+m]+=log.get('steps',0)
            metrics['max_cpu']=max(metrics['max_cpu'],at_call['cpu'])
            metrics['peak_kib']=max(metrics['peak_kib'],at_call['kib'])
            metrics['max_bytes_'+m]=max(j['size'],metrics['max_bytes_'+m])
            metrics['warm_uses']+=int(log.get('carried',False))
            metrics['direct']+=int(direct)
            metrics['head_fees']+=r['fee']['cpu']
            metrics['goal_meter']+=r['execution']['cpu']
            if m in ('cache','increment') or n==16:
                check(deadline['fresh']['result']['artifact']==r['artifact'],'exact parity')
    check(item['final']==price([item['init'],deadline['fresh']['cost']]) and
          ok(item['final']),'final control')
    metrics['unique_case_programs']+=len(cache)
    metrics['orders']+=len(t['x'])
    metrics['moves']+=t['moves']
    metrics['bought_cpu']+=t['cost']['cpu']
    metrics['startup']+=item['init']['cpu']
    metrics['final_only']+=item['final']['cpu']


def summarize(data):
    results={}
    for law in (*KINDS,'all','both'):
        rows=[a for a in data if law=='all' or law==a['k'] or law=='both' and a['k'] in KINDS[-2:]]
        duration=np.array([[d['steps']['32'][m]['cumulative']['cpu'] for m in METHODS] for d in rows])
        z=np.array([[[d['steps'][str(n)][m]['result']['q'] for m in METHODS]
                     for n in CALLS] for d in rows])
        exact_time=duration[:,:3].sum(0)
        timings=duration.sum(0)
        fast=int(exact_time.argmin())
        diff=z[:,:,4]-z[:,:,0]
        results[law]=dict(cpu=dict(zip(METHODS,timings.tolist())),fastest_exact=METHODS[fast],
                 final_only=sum(d['final']['cpu'] for d in rows),
                 warm_reduction=1.-timings[4]/timings[fast],erase_reduction=1.-timings[3]/timings[fast],
                 warm_over_erase=1.-timings[4]/timings[3],
                 warm_faster=int((duration[:,4]<duration[:,fast]).sum()),
                 q_exact=z[:,:,0].mean(0).tolist(),q_erase=z[:,:,3].mean(0).tolist(),
                 q_warm=z[:,:,4].mean(0).tolist(),mean_delta=diff.mean(0).tolist(),
                 worst_delta=diff.min(0).tolist(),individual_harms=(diff<-.02).sum(0).tolist())
    return results


def run(root,weights):
    table=rd.direct_table()
    ranks=np.array(list(permutations(range(8))),dtype='u1')
    tapes,fits,rows=[rd.read(root/(k+'.json.gz')) for k in ('buy-pairs','proposal-pairs','service')]
    check([(z['g'],z['k']) for z in rows]==[(g,k) for g in range(FIRST,FIRST+8) for k in KINDS],
          'roster')
    scenario=menus(773182,48)
    counts=Counter()
    params=[local_theta(weights,i,rd.read(root/f'trained-{i}.json.gz')) for i in range(8)]
    for b,a,t in zip(tapes,fits,rows,strict=True):
        report(b,a,t,params[b['g']-FIRST],ranks,table,scenario,counts)
    return dict(counts=counts,times=CALLS,means=summarize(rows),common_bytes=ranks.nbytes+table.nbytes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('assortment'))
    p.add_argument('--checks',type=Path,default=Path('work/.cache/assortment/checks'))
    args=p.parse_args()
    begin=time.process_time()
    print(json.dumps(run(args.root,args.checks),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-begin,file=sys.stderr)
