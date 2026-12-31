"""Independent lowering, state, selection linkage, resource and held grade checks."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
if __package__:
    from .read_motion import (NAMES,INITIAL,archive,device,eligible,jobs,pack,
                              require,sha,tokens,trajectory,valid,verify)
    from .read_grade import scored
else:
    from read_motion import (NAMES,INITIAL,archive,device,eligible,jobs,pack,
                             require,sha,tokens,trajectory,valid,verify)
    from read_grade import scored

PAIRS=list(combinations(range(6),2))
GATES=[(i,j,t) for i,j in PAIRS for t in (1,2)]
SLATE=[[]]+[[i] for i in range(1,31)]+[[i,j] for i,j in combinations(range(1,31),2) if (i-1)//2!=(j-1)//2]
INTERVENTIONS=('cut','sham','restore')
PLANS=('learned','marginal','exchange','identity')
MAIN=PLANS+('learned-paid','marginal-paid','exchange-paid')
COMMANDS=tuple(range(8))*13
ADDRESS=tuple(13*(i//8) for i in range(104))
WINDOW=tuple(int((j-i)%13<4) for i in range(13) for j in range(13))


def validate(links):
    require(type(links) is list and all(type(i) is int and 1<=i<=30 for i in links))
    require(links==sorted(links) and len({(i-1)//2 for i in links})==len(links))
    return [GATES[i-1] for i in links]


def lower(spec,edit='intact'):
    links,table=spec
    valid([0,table])
    contacts=validate(links)
    require(edit in ('intact',*INTERVENTIONS))
    index={}
    def node(*op):
        return index.setdefault(op,len(index))
    inp=node('input')
    command=node('gather',inp,COMMANDS)
    address=node('gather',inp,ADDRESS)
    yes=node('constant',1)
    no=node('constant',0)
    slots=list(dict.fromkeys(j for a,b,kind in contacts if kind==2 for j in (a,b)))
    old=[node('read',j) for j in range(6)]
    wait={}
    proposal=[]
    for j,v in enumerate(table):
        delta=node('gather',command,tuple([1]+[1+r for r in v]))
        if j in slots:
            wait[j]=node('compare',node('read',slots.index(j)+6),yes)
            delta=node('select',wait[j],yes,delta)
        proposal.append(node('gather',node('combine',old[j],delta),(12,*range(13),0)))
    sites=[]
    effects=defaultdict(lambda:no)
    for a,b,kind in contacts:
        cmp=node('compare',proposal[a],proposal[b])
        sites.append(cmp)
        for i in (a,b):
            effects[i,kind]=node('select',cmp,yes,effects[i,kind])
    count=no
    for j,q in enumerate(proposal):
        if (j,1) in effects:
            q=node('select',node('compare',effects[j,1],yes),old[j],q)
        if j in slots:
            node('write',6+slots.index(j),node('select',wait[j],no,effects[j,2]))
        node('write',j,q)
        count=node('combine',count,node('gather',node('combine',q,address),WINDOW))
    nodes=[list(k) for k in index]
    selectors=[i for i,v in enumerate(nodes) if v[0]=='select' and v[1] in sites]
    require({nodes[i][1] for i in selectors}==set(sites))
    if edit=='cut':
        for i in selectors:
            nodes[i][2]=nodes[i][3]
    if edit=='sham':
        for i in sites:
            nodes[i][1],nodes[i][2]=nodes[i][2],nodes[i][1]
    raw=pack(dict(nodes=nodes,initial=[*INITIAL,*([0]*len(slots))],out=count))
    charge=sum(1+(len(op[2]) if op[0]=='gather' else 0) for op in nodes)
    require(len(nodes)<=256 and charge<=65536 and len(raw)<=10**6)
    result=dict(raw=raw.decode(),sha=sha(raw),charge=charge,cells=6+len(slots),nodes=len(nodes),bytes=len(raw))
    if edit in ('cut','sham'):
        result.update(sites=sites,selectors=selectors)
    return result


def combined(t,g):
    words=[tokens(arr) for arr in (t['x'],*jobs(g))]
    x=np.vstack([np.pad(a,((0,0),(0,11-a.shape[1]))) for a in words])
    end=np.repeat([4,7,10],[len(a) for a in words])
    return x,end


def physical(spec,x,cut=False):
    """Integer trajectory, including all tick outputs and hold slots."""
    links,table=spec
    rules=validate(links)
    jump=np.vstack((np.zeros((1,6),int),np.asarray(table).T))
    slots=list(dict.fromkeys(i for a,b,t in rules if t==2 for i in (a,b)))
    position=np.tile(INITIAL,(len(x),1))
    held=np.zeros_like(position,bool)
    snapshots=[]
    out=[]
    for key in x.T:
        trial=(position+jump[key%8]*(~held))%13
        cancel=np.zeros_like(held)
        pause=np.zeros_like(held)
        if not cut:
            for i,j,kind in rules:
                meet=trial[:,i]==trial[:,j]
                impact=cancel if kind==1 else pause
                impact[:,i]|=meet
                impact[:,j]|=meet
        position=np.where(cancel,position,trial)
        held=pause&~held
        snapshots.append(np.column_stack((position,held[:,slots])))
        out.append(((position-(key//8)[:,None])%13<4).sum(1))
    return np.stack(out,axis=1),np.stack(snapshots,axis=1)


def predictions(arm,x,last,cut):
    vm=Program.load(arm['raw'])
    require(vm.dump()==arm['raw'])
    expected,states=physical(arm['spec'],x,cut)
    require(np.array_equal(run(vm,x),expected),'batch execution')
    for row in (0,31,32,160,len(x)-1):
        mem=vm.initial
        for h,c in enumerate(x[row,:last[row]+1]):
            mem,z=vm.step(mem,int(c))
            require(z==expected[row,h] and list(mem)==states[row,h].tolist(),'tick state')
    return expected[np.arange(len(x)),last]


def total(*bills):
    eligible(*bills)
    return dict(cpu=sum(b['cpu'] for b in bills),wall=sum(b['wall'] for b in bills),
                kib=max(b['kib'] for b in bills))


def plan_state(path,y):
    seq=path['programs']
    events=path['events']
    require(seq[0]==[] and len(seq)==len(path['agreements'])==len(events)+1)
    require(len(events) in (0,8))
    cumulative=[0.]
    for i,e in enumerate(events):
        j=e['index']
        avail=15-2*i
        size=2 if i==7 else 2*avail*(avail-1)
        require(0<j<len(SLATE) and e['attempts']==451 and e['candidates']==size)
        require(len(SLATE[j])==(1 if i==7 else 2))
        require(seq[i+1]==sorted(seq[i]+SLATE[j]),'edit membership')
        validate(seq[i+1])
        cumulative.append(cumulative[-1]+e['step'])
    require(path['cumulative']==cumulative and np.isfinite(cumulative).all())
    require(path['best']==np.round(cumulative,12).argmax())
    require(path['paid']==np.argmax(path['agreements']))
    require(all(0<=v<=len(y) for v in path['agreements']))
    return len(seq)


def options(t,source,release,n,revision):
    tag='-cold' if n==32 else ''
    anchor=source['arms']['medoid'+tag]
    prefix=sha([t['x'][:n],t['y'][:n]])
    require(anchor['prefix']==prefix and anchor['spec']==anchor['work']['medoid'])
    table=anchor['spec'][1]
    paths=release['paths'][str(n)]
    require(set(paths)==set(PLANS if revision else PLANS+('paid','random')))
    require(paths['identity']|{'cost':None}==paths['learned']|{'cost':None})
    direct=t['k'] in ('Keep','Code')
    for path in paths.values():
        require(plan_state(path,t['y'][:n])==(1 if direct else 9))
    live=release['arms']['learned'+tag]
    for name in (MAIN+INTERVENTIONS if revision else MAIN+('paid','random','all')):
        arm=release['arms'][name+tag]
        require(arm['prefix']==prefix)
        if name in INTERVENTIONS:
            require(arm['work']==live['work'] and arm['spec']==live['spec'])
            require(all(arm['cost'][key]>=base for key,base in live['cost'].items()))
            require(all(arm[key]==live[key] for key in ('charge','cells','nodes')))
            if name=='restore':
                require(arm['raw']==live['raw'] and 'emit' not in arm)
            else:
                require(arm['emit']==live['emit'] and arm['upstream']==live['upstream'])
            edit=name
        else:
            edit='intact'
            method='learned' if name=='all' else name.removesuffix('-paid')
            path=paths[method]
            j=path['paid'] if name.endswith('paid') or name=='random' else path['best']
            if name=='all':
                j=len(path['programs'])-1
            require(arm['spec']==[path['programs'][j],table] and arm['upstream']==anchor['sha'])
            require(arm['work']==dict(method=method,index=j))
            require(arm['cost']==total(anchor['cost'],path['cost'],arm['emit']))
        expected=lower(arm['spec'],edit)
        require(all(arm[key]==v for key,v in expected.items()),'artifact')
        yield name,arm


def unit(t,a,b,r,revision,stat,sums,digest):
    verify(t,'dynamic')
    require(t['sha']==a['sha']==b['sha']==r['sha'] and not r['extras'])
    require(set(b['arms'])==set(r['arms']) and len(b['arms'])==20 and b['audit']=='learned')
    require(set(b['paths'])=={'16','32'})
    eligible(r['cost'])
    g,k=t['g'],t['k']
    truth,offset=device(g,k)
    field=jobs(g)
    y=[(trajectory(truth,w)[0][:,-1]+offset)%7 for w in field]
    require(sha([[w.tolist(),z.tolist()] for w,z in zip(field,y)])==r['goals'])
    gold=np.hstack(y)
    x,last=combined(t,g)
    cache={}
    for n,tag in ((16,''),(32,'-cold')):
        live=b['arms']['learned'+tag]
        roles=validate(live['spec'][0])
        stat['paths']+=1
        stat['gated']+=bool(roles)
        stat['links']+=len(roles)
        agreements=b['paths'][str(n)]
        pairs={}
        for name,arm in options(t,a,b,n,revision):
            q=arm['sha']
            if q not in cache:
                cache[q]=predictions(arm,x,last,name=='cut')
            obs=cache[q]
            stat['programs']+=1
            stat['max_size']=max(stat['max_size'],arm['bytes'])
            stat['max_charge']=max(stat['max_charge'],arm['charge'])
            if name=='cut':
                baseline=physical([[],arm['spec'][1]],x)[0]
                require(np.array_equal(obs,baseline[np.arange(len(x)),last]),'cut still active')
                stat['cut_byte_delta_min']=min(stat['cut_byte_delta_min'],arm['bytes']-live['bytes'])
                stat['cut_byte_delta_max']=max(stat['cut_byte_delta_max'],arm['bytes']-live['bytes'])
                stat['cut_byte_changed']+=arm['bytes']!=live['bytes']
            elif name!='sham':
                j=arm['work']['index']
                path=agreements[arm['work']['method']]
                h=np.bincount((t['y'][:n]-obs[:n])%7,minlength=7)
                require(h.max()==path['agreements'][j])
                if j:
                    require(h.argmax()==path['events'][j-1]['head'])
            entries=r['arms'][name+tag]
            require(set(entries)==({'32'} if n==32 else {'16','32'}))
            if n==16:
                stat['refits']+=entries['16']['head']!=entries['32']['head']
            for cap,row in entries.items():
                hits=scored(t,arm,int(cap),obs[:32],obs[32:],gold,row)
                stat['grades']+=1
                stat['ineligible']+=int(not row['ok'])
                stat['control_error']+=int(k in ('Keep','Code') and hits<256)
                stat['max_cpu']=max(stat['max_cpu'],arm['cost']['cpu']+row['fee']['cpu'])
                stat['max_kib']=max(stat['max_kib'],arm['cost']['kib'],row['fee']['kib'])
                mark='cold' if n==32 else 'early' if cap=='16' else 'frozen'
                sums[mark+' '+k][name]+=hits
                digest.append([g,k,name,mark,q,row['feature'],row['head'],hits])
                pairs[name,mark]=row
        for mark in (('early','frozen') if n==16 else ('cold',)):
            v=pairs['learned',mark]
            for name in (('identity','sham','restore') if revision else ('identity',)):
                ref=pairs[name,mark]
                require(all(ref[key]==v[key] for key in ('feature','prediction','head','hits','strata','q')))
            if revision:
                z=pairs['cut',mark]
                stat['different_feature_'+mark]+=z['feature']!=v['feature']
                stat['different_prediction_'+mark]+=z['prediction']!=v['prediction']
                stat['different_offset_'+mark]+=z['head']!=v['head']
                delta=sum(v['strata'])-sum(z['strata'])
                stat['gain_'+mark]+=delta
                stat['helps_'+mark]+=delta>0
                stat['hurts_'+mark]+=delta<0
    stat['bodies_per_tape']+=len(cache)


def audit(root,stage,name):
    stat=Counter()
    sums=defaultdict(Counter)
    digest=[]
    tapes=archive(root,'buy-'+name)
    anchors=archive(root,'challenge-'+name)
    releases=archive(root,stage+'-'+name)
    scores=archive(root,'grade-'+stage+'-'+name)
    for t,a,b,r in zip(tapes,anchors,releases,scores,strict=True):
        unit(t,a,b,r,stage=='revised',stat,sums,digest)
    return dict(stats=stat,hits=sums,digest=sha(digest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('stage',choices=['assembly','revised'])
    p.add_argument('schedules',nargs='*',default=[*NAMES,'rival','single'])
    arg=p.parse_args()
    print(json.dumps({b:audit(arg.root,arg.stage,b) for b in arg.schedules},separators=(',',':'),sort_keys=True))
