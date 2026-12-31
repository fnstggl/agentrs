"""Recreate ordinary fits and replay serialized hypotheses at each request."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_active import predictions
    from .read_advantage import forecast,snapshots
    from .read_criteria import unpack
    from .read_deploy import score
    from .read_machine import Machine,lower
    from .read_trajectory import regenerate,paths
    from .read_world import HERE,FIRST,KINDS,archive,binary,eligible,fields,goals,require,sha,signal,world
else:
    from read_active import predictions
    from read_advantage import forecast,snapshots
    from read_criteria import unpack
    from read_deploy import score
    from read_machine import Machine,lower
    from read_trajectory import regenerate,paths
    from read_world import HERE,FIRST,KINDS,archive,binary,eligible,fields,goals,require,sha,signal,world

MODES=('fresh','retained','cache','increment','ordinary','fast','final')
STEPS=(16,20,24,32)


def cold(x,y):
    a,loss,_=regenerate(x,y)
    unique={}
    for i,r in enumerate(a.tolist()):
        unique.setdefault(tuple(r),i)
    energy=loss-4*(a[:,0]>0)
    ids=sorted(unique.values(),key=lambda i:(energy[i],a[i].tolist()))
    bank=a[ids]
    raw=np.count_nonzero(predictions(bank,x)!=y,axis=(1,2))
    require(np.array_equal(loss[ids],np.minimum(raw,4*len(x)-raw)))
    pol=(raw>2*len(x)).astype('u1')
    z=predictions(bank,paths()).reshape(len(bank),768)^pol[:,None]
    w=np.exp((energy.min()-energy[ids])/.95)
    w/=w.sum()
    vote=w@z
    risks=np.where(z>0,1.-vote,vote).mean(1)
    return bank,unpack(bank[risks.argmin()].tolist())


def pack(s):
    fields(s)
    if s[0]:
        return s[:2]+[0]*16
    require(len(s[2])==8)
    return s[:2]+[v[0]for v in s[2]]+[v[1]for v in s[2]]


def permit(errors,n):
    return 100*errors<=36*n


def advance(state,x,y):
    memo=json.loads(state)
    n=memo['n']
    require(0<n<len(x) and memo['prefix']==sha([x[:n],y[:n]]),'wrong prefix')
    bank=np.array(memo['bank'],'i4')
    increment=np.count_nonzero(predictions(bank,x[n:])!=y[n:],axis=(1,2))
    raw=np.count_nonzero(predictions(bank,x)!=y,axis=(1,2))
    require(np.array_equal(raw,increment+memo['raw']),'past evidence')
    errors=np.minimum(raw,4*len(x)-raw)
    return bank,raw,errors


def request(mode,x,y,state,fresh,ordinary,pool,weights):
    n=len(x)
    key=sha([x,y])
    status='start'
    winner=0
    old=0
    utility=None
    if state:
        status='rebuild'
        bank,raw,loss=advance(state,x,y)
        old=len(bank)
        options=np.flatnonzero(permit(loss,n))
        if len(options):
            status='reuse'
            if mode=='retained':
                order=np.argsort(loss-4*(bank[:,0]>0),kind='stable')
                evidence=dict(loss=loss[order],direction=(raw[order]>2*n))
                z,table,_=forecast(x,y,bank[order],evidence,{'paired':weights['paired']})
                value=((2.*z-1.)@table['paired'])/768
                utility=sha(value.tobytes())
                items=[j for j,i in enumerate(order)if i in options]
                winner=int(order[max(items,key=lambda j:value[j])])
            else:
                winner=int(np.argmin(loss))
            require(winner in options)
            s=unpack(bank[winner].tolist())
    if status!='reuse':
        s=ordinary if mode in ('ordinary','fast')else fresh
        row=pack(s)
        members=[row]
        if mode in ('retained','increment'):
            members.extend(v for v in pool.tolist()if v!=row)
        bank=np.array(members,'i4')
        raw=np.count_nonzero(predictions(bank,x)!=y,axis=(1,2))
    out=b'' if mode in ('ordinary','fresh','final')else binary(dict(
        n=n,prefix=key,bank=bank.tolist(),raw=raw.tolist()))
    log=dict(reason=status,prior=sha(state),memory=sha(out),bytes=len(out),check=utility,
             choice=winner,old=old)
    return out,s,log


def summarize(stats,series):
    scores={}
    q={}
    for m in MODES:
        q[m]={}
        for k in KINDS:
            for n in ((32,)if m=='final'else STEPS):
                visits=series[m,k,n]
                require(len(visits)==8)
                q[m][f'{k}-{n}']=math.fsum(visits)/8
        group=stats[m]
        scores[m]={k:group[k]for k in group}
        scores[m]['mean_q']=q[m]
    for m in MODES:
        if m=='retained': continue
        costs=stats[m]
        mine=stats['retained']
        out=scores[m]
        out['retained_cpu_saving']=1-mine['total_cpu']/costs['total_cpu']
        out['saving_including_buyer']=1-mine['with_buyer']/costs['with_buyer']
        out['retained_worst_delta']=min(q['retained'][k]-v for k,v in q[m].items())
    return scores


def check(root,folder):
    stats=defaultdict(Counter)
    series=defaultdict(list)
    proof=Counter()
    divergence=[]
    links=[]
    jobs=[archive(root,k)for k in ('buy-rival','project-rival','base-rival','service')]
    for t,p,b,s in zip(*jobs,strict=True):
        g,k=t['g'],t['k']
        require(s['sha']==p['sha']==b['sha']==t['sha']==sha([t['x'],t['y']]))
        require(s['buy']==t['cost']and eligible(s['buy'])and t['ok'])
        require(set(s['arms'])==set(MODES))
        for m,events in s['arms'].items():
            require(set(events)==({'32'}if m=='final'else set(map(str,STEPS))))
        weights=snapshots(root,folder,g-FIRST)
        model,flip=world(g,k)
        field=goals(g)
        target=np.ravel([signal(model,q)[0]^flip for q in field])
        memory={m:b''for m in MODES}
        cost={m:dict(cpu=0.,wall=0.,kib=0)for m in MODES}
        checked={}
        for n in STEPS:
            x,y=t['x'][:n],t['y'][:n]
            bank,ordinary=cold(x,y)
            fresh=s['arms']['fresh'][str(n)]['body']['s']
            require(fresh[:2]==ordinary[:2],'protected mode')
            if n in (16,32):
                tail='-cold' if n==32 else ''
                require(ordinary==b['arms']['consensus'+tail]['s'])
                require(fresh==p['arms']['protected'+tail]['s'])
            for m in MODES:
                if m=='final' and n!=32: continue
                request_record=s['arms'][m][str(n)]
                data=request_record['body']
                memory[m],v,w=request(m,x,y,memory[m],fresh,ordinary,bank,weights)
                require(request_record['work']==w,'state or choice')
                require(data['s']==v)
                log=request_record['score']
                paid=request_record['charge']
                step=stats[m]
                step['requests']+=1
                step[w['reason']]+=1
                step['nonfirst']+=int(w['choice']!=0)
                step['utility_checks']+=int(w['check']is not None)
                step['max_bytes']=max(step['max_bytes'],w['bytes'])
                step['max_prior_rows']=max(step['max_prior_rows'],w['old'])
                step['current_bytes']+=w['bytes']
                if data['sha']not in checked:
                    require(data['raw']==lower(v))
                    vm=Machine(data['raw'])
                    proof['state_inputs']+=vm.proof(v)
                    evidence,test=vm.release(t['x'],field,v)
                    checked[data['sha']]=data,vm.metadata,evidence,test
                body,info,raw,test=checked[data['sha']]
                require(data==body and all(data[j]==z for j,z in info.items()))
                score(t,dict(data,cost=paid),log,n,raw,test,target,proof)
                series[m,k,n].append(log['q'])
                step['max_call_cpu']=max(step['max_call_cpu'],paid['cpu']+log['fee']['cpu'])
                prev=cost[m]
                cost[m]=dict(cpu=prev['cpu']+paid['cpu']+log['fee']['cpu'],
                             wall=prev['wall']+paid['wall']+log['fee']['wall'],
                             kib=max(prev['kib'],paid['kib'],log['fee']['kib']))
                require(request_record['cumulative']==cost[m])
                require(cost[m]['cpu']<=20 and cost[m]['kib']<=524288 and log['ok'])
                if n==32:
                    total=cost[m]['cpu']
                    step['total_cpu']+=total
                    step['with_buyer']+=s['buy']['cpu']+total
                    step['max_total']=max(step['max_total'],total)
                    step['max_with_buyer']=max(step['max_with_buyer'],total+s['buy']['cpu'])
                links.append([g,k,m,n,data['sha'],log['head'],log['hits'],w,cost[m]])
            require(memory['retained']==memory['increment'],'pooled state')
            i,j=(s['arms'][role][str(n)] for role in ('retained','increment'))
            if i['work']['choice']!=j['work']['choice']:
                require(i['work']['reason']==j['work']['reason']=='reuse')
                require(i['body']['raw']!=j['body']['raw'])
                delta=i['score']['hits']-j['score']['hits']
                divergence.append([g,k,n,i['work']['choice'],j['work']['choice'],delta])
            else:
                require(i['body']==j['body']and i['score']['hits']==j['score']['hits'])
    require(proof['grades']==1000)
    return dict(proof=proof,digest=sha(links),summary=summarize(stats,series),different=divergence)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--snapshots',type=Path,default=Path('work/.cache/snap/practice'))
    a=p.parse_args()
    print(json.dumps(check(a.root,a.snapshots),sort_keys=True,separators=(',',':')))
