"""Full readback of paid forecasts, transitions and awarded release quality."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .read_world import (HERE,FIRST,CASES,KINDS,OPEN,binary,archive,sha,world,
                             targets,displayed,losses,eligible,labels,require)
    from .read_tape import verify
    from .read_machine import inspect
    from .read import score
    from .read_guidance import public,infer
    from .read_guided import candidates
    from .read_pool import simple,outputs,project,rebuild,unpack
else:
    from read_world import (HERE,FIRST,CASES,KINDS,OPEN,binary,archive,sha,world,
                            targets,displayed,losses,eligible,labels,require)
    from read_tape import verify
    from read_machine import inspect
    from read import score
    from read_guidance import public,infer
    from read_guided import candidates
    from read_pool import simple,outputs,project,rebuild,unpack

FIRST_LATE=FIRST+2000
PATHS=('carry','fresh','cache','increment','small','consensus','whole','final')
STAGES=(4,8,16,32)
CONVENTIONAL=dict(small=(12,400,0),consensus=(48,1536,0),whole=(80,3072,1))
LATE=('frozen','reopen','fresh','replay','neutral')
ALL=(*LATE,'mutate','suppress')


def paid_errors(bank,x,y):
    return np.count_nonzero(outputs(bank,x)!=np.abs(y),axis=1)


def deployed(s):
    return np.r_[s[:2],labels(s)].astype('u1')[None]


def total(costs):
    for c in costs:
        eligible(c)
    return dict(cpu=sum(c['cpu']for c in costs),wall=sum(c['wall']for c in costs),
                kib=max(c['kib']for c in costs))


def vote(bank,e,info):
    result=project(bank,e,info)
    del info['minimum']
    return result


class Reader:
    def __init__(self,root,prior):
        self.root=root
        self.prior=prior
        self.stats=Counter()
        self.identity=[]
        self.cached={}

    def offer(self,h,x,y):
        key=h,sha([x,y])
        if key not in self.cached:
            hints,meta=infer(self.root,self.prior,h,public(x,y),False,10000,2)
            bank,errors,rank,w=candidates('guide',x,y,hints,meta,simple(x,y),self.stats)
            require(np.array_equal(errors,paid_errors(bank,x,y))and len(bank)<=120)
            self.cached[key]=bank,errors,w
        m,e,w=self.cached[key]
        return m,e,w.copy()

    def check(self,t,n,body,result,tests,answer,fee=None,ok=True):
        x=t['x'][:n]
        require(sha(body['raw'].encode())==body['sha'],'release bytes')
        checks,paid,raw=inspect(body,x,tests)
        self.stats['state_inputs_with_repeats']+=checks
        v=body if fee is None else dict(body,cost=fee)
        sign,q,errors=score(dict(t,ok=ok and t['ok']),v,result,n,paid,raw,answer,self.stats)
        self.identity.append([result['prefix'],body['sha'],sign,errors,
                              result['hits'],result['strata'],q,result['ok']])
        return q


def late_archive(root,name):
    out=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(r['g']-2000,r['k'])for r in out]==CASES,'late membership')
    return out


def histories(g,k,inputs):
    h=g-FIRST_LATE
    law,pol=world(g,k)
    rng=np.random.default_rng([81399,h])
    motifs=(('abcabcde',[1,1,1,2,1,1,2,2]),('abcadbca',[1,2,1,1,1,1,2,1]),
            ('abcbdbdb',[2]*8),('abcdcdee',[4,1]*4))
    x=OPEN.copy()
    for i in range(2,32):
        keys=dict(zip('abcde',rng.permutation(24).tolist()[:5],strict=True))
        pattern,d=motifs[3 if i<16 else i%4]
        x.append([4*keys[v]+u-1 for v,u in zip(pattern,d,strict=True)])
    for i in (16,19,24,31):
        x[i]=[1]*8
    for arm,z in [('primary',x),('neutral',x[:16]+[[3]*8]*16)]:
        t=inputs[arm]
        y=displayed(g,law,pol,z).tolist()
        require(t['x']==z and t['y']==y and t['sha']==sha([z,y]),'scheduled observations')
        require(t['moves']==26*len(z) and eligible(t['cost'])is t['ok'],'paid')
        for j,(w,event)in enumerate(zip(z,t['events'],strict=True)):
            require(event==dict(n=j,forecast=8 if sum(y[:j])>=0 else -8,
                                before=sha([z[:j],y[:j],w])),'prior purchase forecast')
    require(inputs['primary']['y'][:16]==inputs['neutral']['y'][:16])
    return targets(g,law,pol)


def exposure(p,name,n):
    t=p['neutral' if name=='neutral' else 'primary']
    x,y=t['x'][:n],t['y'][:n]
    if name=='replay':
        x=x[:16]+x[:n-16]
        y=y[:16]+y[:n-16]
    if name=='mutate':
        require(n==32)
        pol=next((1 if z>0 else -1 for z in y if z),1)
        y[-1]=pol*((abs(y[-1])+4)%9)
    return dict(x=x,y=y,ok=t['ok'])


def late_program(reader,h,t,body,old=None):
    x,y=t['x'],t['y']
    require(body['prefix']==sha([x,y]),'fit sees authorized evidence')
    bank,e,w=reader.offer(h,x,y)
    if old is not None:
        w['initial']=sha(old.tobytes())
        extra=old[24:]
        if len(extra):
            e=np.r_[e,paid_errors(extra,x,y)]
            bank=np.vstack((bank,extra))
            w.update(ticks=w['ticks']+len(extra)*8*len(x),
                     errors=e.tolist(),proposals=bank.tobytes().hex())
    s=vote(bank,e,w)
    require(w==body['work'] and s==body['s'],'late program')
    return bank


def ceiling(targets):
    a,b=targets
    require(len(a)==len(b)==512 and np.all(a*b>=0))
    return int(4096-losses(np.abs(a),np.abs(b)).sum())


def equal_releases(a,b):
    return dict(a,cost=b['cost'])==b


def pair_check(rows):
    outcomes=[]
    for g in sorted(rows):
        (p,a,t),(q,b,u)=rows[g]
        require((p['k'],q['k'])==('Issue','Extend'))
        require(p['neutral']['sha']==q['neutral']['sha'],'neutral aliases')
        i,j=p['primary'],q['primary']
        require(i['x']==j['x'])
        diff=np.flatnonzero(np.array(i['y'])!=j['y'])
        require(diff[0]==16 and {16,19,24,31}<=set(diff),'first clock separation')
        require(equal_releases(a['checkpoint'],b['checkpoint']),'common start')
        ceiling_hits=ceiling((t,u))
        hits={'initial':a['first']['hits']+b['first']['hits']}
        for n in ('24','32'):
            for label in a['rows'][n]:
                x,y=a['rows'][n][label],b['rows'][n][label]
                h=x['marks']['hits']+y['marks']['hits']
                hits[label+n]=h
                if label in ('frozen','neutral','replay'):
                    require(equal_releases(x['body'],y['body']) and h<=ceiling_hits)
        require(hits['initial']<=ceiling_hits)
        outcomes.append(dict(g=g,distinct=diff.tolist(),ceiling=ceiling_hits,hits=hits))
    require(len(outcomes)==8)
    return dict(rows=outcomes,upper=sum(v['ceiling']for v in outcomes)/32768)


def compare(rows,n,key,reference,stats):
    a=rows[key]
    b=rows[reference]
    label=f'{n} {key} vs {reference}'
    w=stats[label]
    first,second=a['marks'],b['marks']
    w['rows']+=1
    w['new_body']+=int(first['artifact']!=second['artifact'])
    w['new_goal_vector']+=int(first['features']!=second['features'])
    w['new_head']+=int(first['head']!=second['head'])
    w['new_score']+=int(first['hits']!=second['hits'])
    w['net_hits']+=first['hits']-second['hits']
    w['better']+=int(first['q']>second['q'])
    w['worse']+=int(first['q']<second['q'])
    w['net_q']+=first['q']-second['q']


def late(reader):
    root=reader.root
    twins=defaultdict(list)
    cols=defaultdict(list)
    comparisons=defaultdict(Counter)
    bills=defaultdict(Counter)
    counts=Counter()
    locks=[]
    for tape,row in zip(late_archive(root,'delay'),late_archive(root,'late'),strict=True):
        g,k=tape['g'],tape['k']
        h=g-FIRST_LATE
        tests,target,_=histories(g,k,tape)
        require(tape['primary']['sha']==row['sha'])
        if k in KINDS[-2:]:
            twins[g].append((tape,row,target))
        for z in ('primary','neutral'):
            p=tape[z]
            counts['orders']+=len(p['x'])
            counts['moves']+=p['moves']
            counts['buyer_cpu']+=p['cost']['cpu']
        t=exposure(tape,'frozen',16)
        start=row['checkpoint']
        old=late_program(reader,h,t,start)
        q=reader.check(t,16,start,row['first'],tests,target)
        cols[k+' initial 16'].append(q)
        counts['old_bytes']+=old.nbytes
        counts['initial_cpu']+=start['cost']['cpu']+row['first']['fee']['cpu']
        counts['examiner_cpu']+=row['first']['execution']['cpu']
        require(set(row['rows'])=={'24','32'})
        for n in (24,32):
            arms=row['rows'][str(n)]
            require(set(arms)==set(LATE if n==24 else ALL))
            for label,a in arms.items():
                code,score=a['body'],a['marks']
                t=exposure(tape,label,n)
                seen=16 if label=='replay'else n
                represented={'frozen':16,'suppress':24}.get(label,n)
                require(a['exposed']==a['requests']==seen and a['represented']==represented)
                warm=label not in ('frozen','fresh','suppress')
                if label=='frozen':
                    require(code==start and score['features']==row['first']['features'])
                elif label=='suppress':
                    past=row['rows']['24']['reopen']
                    require(code==past['body'] and score['features']==past['marks']['features'])
                else:
                    late_program(reader,h,t,code,old if warm else None)
                q=reader.check(t,n,code,score,tests,target)
                cols[f'{k} {label} {n}'].append(q)
                b=bills[f'{label} {n}']
                b['rows']+=1
                b['requests']+=seen
                b['represented']+=represented
                b['head_cpu']+=score['fee']['cpu']
                counts['examiner_cpu']+=score['execution']['cpu']
                b['billed_fit_cpu']+=code['cost']['cpu']
                extra=code['cost']['cpu']
                if warm:
                    require(all(code['cost'][z]>=start['cost'][z]for z in ('cpu','kib','wall')))
                    extra-=start['cost']['cpu']
                if label in ('frozen','suppress'):extra=0
                b['added_fit_cpu']+=extra
                b['head_changes']+=int(score['head']!=row['first']['head'])
                locks.append([g,k,label,n,code['prefix'],score['prefix'],sha(code['work'])])
            for label in arms:
                if label!='reopen':
                    compare(arms,n,'reopen',label,comparisons)
            require(arms['reopen']['body']['work']['tensors']==arms['fresh']['body']['work']['tensors'])
            if n==32:
                alt=arms['mutate']['body']
                original=arms['reopen']['body']
                require(alt['prefix']!=original['prefix'] and
                        alt['work']['tensors']!=original['work']['tensors'])
                for key in ('value','timing','proposals','errors','forecast'):
                    counts['perturbed_'+key]+=int(alt['work'][key]!=original['work'][key])
    for c in cols.values():require(len(c)==8)
    return dict(controls=counts,comparison=comparisons,bills=bills,aliases=pair_check(twins),
                mean={k:sum(q)/8 for k,q in cols.items()},locks=sha(locks))


def encode(state):
    if state is None:
        return b''
    bank,loss,n=state
    return binary(dict(bank=bank.tobytes().hex(),n=n,e=loss.tolist()))


def transition(reader,h,mode,x,y,prior,r,bill):
    n=len(x)
    keep=mode in ('carry','cache','increment')
    action='start'
    w=dict(previous=sha(encode(prior)),input=sha([x,y]))
    if prior is not None:
        require(keep)
        prev,loss,k=prior
        require(k in (0,*STAGES[:-1])and k<n)
        require(k or mode=='cache')
        if k:
            require(np.array_equal(loss,paid_errors(prev,x[:k],y[:k])),'cached loss')
        else:
            require(loss.tolist()==[0])
        old_error=loss+paid_errors(prev,x[k:],y[k:])
        require(np.array_equal(old_error,paid_errors(prev,x,y)),'sufficient counts')
        w.update(old=len(prev),old_ticks=len(prev)*(n-k)*8,loss=old_error.tolist())
        action='reuse'if 25*int(old_error.min())<=3*n else 'rebuild'
        bill['checked']+=len(prev)
        bill['old_ticks']+=w['old_ticks']
        if action=='rebuild':
            bill['rejected']+=len(prev)
    w['action']=action
    bill[action]+=1
    if action=='reuse':
        bank,e=prev,old_error
        if mode=='carry':
            w['vote']=dict(ticks=0)
            spec=vote(bank,e,w['vote'])
            bill['vote_ticks']+=w['vote']['ticks']
        else:
            require(len(bank)==1)
            spec=unpack(bank[0])
    elif mode in CONVENTIONAL:
        chains,steps,kind=CONVENTIONAL[mode]
        bank,e,log=rebuild(x,y,chains,steps,kind,63182+kind)
        spec=project(bank,e,log)
        w['search']=log
        excess=0 if log['stop']else 2*chains*np.size(x)
        w['excess']=int(excess)
        bill['excess']+=int(excess)
        bill['ticks']+=log['ticks']
        bill['trials']+=log['rates'][0]
    else:
        bank,e,log=reader.offer(h,x,y)
        if mode=='carry' and prior is not None:
            spec=vote(np.vstack([prev,bank]),np.r_[old_error,e],log)
            bill['rejected_vote_rows']+=len(prev)
        else:
            spec=vote(bank,e,log)
        w['search']=log
        bill['ticks']+=log['ticks']
        bill['trials']+=log['work'][0]
    after=None
    if keep:
        if mode=='carry':
            after=bank,e,n
        else:
            one=deployed(spec)
            if mode=='cache':
                after=one,np.asarray([0]),0
            else:
                if action!='reuse':
                    w['recount']=8*n
                    bill['recount']+=8*n
                after=one,paid_errors(one,x,y),n
        require(len(after[0])<=120)
    payload=encode(after)
    w.update(new=sha(payload),bytes=len(payload))
    require(w==r['work'],'service fields '+str([k for k in w if r['work'].get(k)!=w[k]]))
    require(spec==r['body']['s'],'service decision')
    bill['state_bytes']+=len(payload)
    bill['max_state']=max(bill['max_state'],len(payload))
    return after


def running(charges,row):
    charges.extend([row['charge'],row['score']['fee']])
    cumulative=total(charges)
    require(set(cumulative)==set(row['cumulative']))
    require(all(math.isclose(v,row['cumulative'][k],rel_tol=0,abs_tol=1e-12)
                for k,v in cumulative.items()),'stream fees')
    return cumulative['cpu']<=20 and cumulative['kib']<=524288


def alternatives(data,costs):
    # Retaining the candidate bank must add value against every eligible
    # stream. Keep both a whole-stream and a cell-wise cost comparison.
    cells={}
    for (m,k,n),v in data.items():
        require(len(v)==8)
        cells[f'{m} {k} {n}']=[math.fsum(z)/8 for z in zip(*v)]
    streams={}
    for m in PATHS[1:-1]:
        delta=[]
        saved=[]
        for k in KINDS:
            for n in STAGES:
                mine=cells[f'carry {k} {n}']
                other=cells[f'{m} {k} {n}']
                delta.append([other[0]-mine[0],k,n])
                saved.append([1-mine[2]/other[2],k,n])
        streams[m]=dict(cpu_saved=1-costs['carry']['cpu']/costs[m]['cpu'],
                        worst_loss=max(delta),lowest_saving=min(saved),
                        loss_failures=sum(v[0]>=.01 for v in delta),
                        cost_failures=sum(v[0]<.2 for v in saved))
    peers={}
    for k in KINDS:
        for n in STAGES:
            carry=cells[f'carry {k} {n}']
            rivals=[(cells[f'{m} {k} {n}'],m)for m in PATHS[1:-1]]
            high=max(z[0]for z,m in rivals)
            ms,closest=min((z[2],m)for z,m in rivals if z[0]>=carry[0]-.01)
            peers[f'{k} {n}']=[high-carry[0],closest,1-carry[2]/ms]
    return dict(means=cells,comparisons=streams,closest=peers)


def service(reader):
    root=reader.root
    source=archive(root,'buy-rival')
    records=archive(root,'service')
    full=archive(root,'guided-rival')
    timing=defaultdict(Counter)
    val=defaultdict(list)
    locks=[]
    for t,s,reference in zip(source,records,full,strict=True):
        g,k=t['g'],t['k']
        law,pol=verify(t,'rival')
        tests,answer,_=targets(g,law,pol)
        require(s['sha']==reference['sha']==t['sha'] and t['cost']==s['buy'])
        require(set(s['arms'])==set(PATHS))
        for m in PATHS:
            arm=s['arms'][m]
            history=None
            fees=[]
            active=STAGES if m!='final'else (32,)
            require(set(arm)==set(map(str,active)))
            stats=timing[m]
            for n in active:
                r=arm[str(n)]
                require(set(r)=={'body','work','cumulative','score','charge'})
                history=transition(reader,g-FIRST,m,t['x'][:n],t['y'][:n],history,r,stats)
                ok=running(fees,r)
                sc=r['score']
                q=reader.check(t,n,r['body'],sc,tests,answer,r['charge'],ok)
                stats['deadlines']+=1
                stats['miss']+=int(not sc['ok'])
                stats['under_target']+=int(q<.90)
                stats['goals_cpu']+=sc['execution']['cpu']
                stats['sign_cpu']+=sc['fee']['cpu']
                stats['request_cpu']+=r['charge']['cpu']
                request=r['charge']['cpu']+sc['fee']['cpu']
                stats['max_request']=max(stats['max_request'],request)
                stats['max_cpu']=max(stats['max_cpu'],r['cumulative']['cpu'])
                stats['max_kib']=max(stats['max_kib'],r['cumulative']['kib'])
                val[m,k,n].append([q,request,r['cumulative']['cpu'],int(q>=.90)])
                locks.append([g,k,m,n,sha(r['work']),r['charge'],sc['fee'],r['cumulative']])
                if m in ('increment','final'):
                    peer='cache'if m=='increment'else 'fresh'
                    old=s['arms'][peer][str(n)]
                    require(r['body']==old['body']and sc['head']==old['score']['head'],'state parity')
                if m=='fresh' and n in (16,32):
                    v=reference['arms']['guide'+('-cold'if n==32 else '')]
                    require(v['work']==r['work']['search'] and v['sha']==r['body']['sha'],'fit identity')
            stats['cpu']+=arm['32']['cumulative']['cpu']
    original=dict(cpu=math.fsum(t['cost']['cpu']for t in source),
                  moves=sum(t['moves']for t in source),
                  misses=sum(int(not t['ok'])for t in source))
    return dict(costs=timing,acquisition=original,locks=sha(locks),**alternatives(val,timing))


def run(name,root,prior):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reader=Reader(root,prior)
    body=(service if name=='service'else late)(reader)
    return dict(body,stats=reader.stats,verified_offers=len(reader.cached),
                identity=sha(reader.identity))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['service','late'])
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--prior',type=Path,default=Path('work/.cache/fares/prior'))
    args=p.parse_args()
    print(json.dumps(run(args.name,args.root,args.prior),sort_keys=True,indent=2))
