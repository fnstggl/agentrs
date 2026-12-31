"""Verify the one-byte transfer and independent recipient bindings from public evidence."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from marking.review import mark_math as a,learn_read as lr,deploy_read
from marking.review import search_sites as s,search_machine as vm

check=a.check
CASES=list(product(range(547400,547408),a.LAWS))
MODES=('intact','restored','deleted','local','misleading','wrong')


def load(root,name):
    raw=gzip.decompress((root/(name+'.json.gz')).read_bytes())
    records=json.loads(raw)
    check(a.raw(records)==raw and [(d['g'],d['k']) for d in records]==CASES,'recipient coverage')
    return records


def model(store,h,archive):
    key=archive[h]['live']['ratings']['1000']['sha']
    with np.load(store/f'{h}-live-1000.npz',allow_pickle=False) as v:
        params=[torch.from_numpy(v[f'{j}.{k}']) for j in (0,2,4) for k in ('weight','bias')]
    check(lr.checkpoint(params)==key,'recipient prior')
    return params,key


def recover(expr):
    # Parse the position of the second delayed store from the validated AST.
    if type(expr) is int:
        return ''
    def track(t):
        return isinstance(t,list) and t[0]=='track'
    _,lhs,rhs=expr
    if track(rhs):
        return '01'
    if not isinstance(lhs,list) or lhs[0]!='hold':
        return ''
    for i,node in enumerate(lhs[1:],2):
        if track(node[2]):
            return f'{i:02x}'
    return ''


def sender(source,t):
    v=source['arms']['live']
    check(t['sha']==source['sha']==a.sha([t['x'],t['y']]) and
          source['logs']['16']['prefix']==a.sha([t['x'][:16],t['y'][:16]]),'donor prefix')
    graph=vm.program(v,v['code'],'track')
    z=vm.execute(graph,t['x'][:16])
    check(a.readout(z,t['y'][:16])==v['head'],'donor sign')
    value=recover(v['tree'])
    check((v['cells']==2)==bool(value),'donor register')
    a.fee(v['cost'])
    return v,value


def wire(d,senders):
    g,k=d['g']-20000,d['k']
    first,packet=senders[g,k]
    rival,other=senders[g,'Sequence' if k=='Concurrent' else 'Concurrent']
    check(d['source']==first['sha'] and d['other']==rival['sha'] and
          d['charge']==first['cost'] and d['alternative']==rival['cost'],'donor provenance')
    a.fee(d['cost'])
    wrong={'':'','01':'02','02':'01','03':'01'}
    messages=dict(local=None,deleted='',restored=packet,intact=packet,
                  wrong=wrong[packet],misleading=other)
    check(messages==d['wires'],'transport')
    return messages


def reference(g,k):
    seq=(np.random.default_rng(g).permutation(12)[:9]+1)%12
    sign=1-a.target(g-20000,k)[1]
    if k in ('Keep','Invert','Rewire'):
        end=int(seq[-1]) if k=='Rewire' else 0
        return (end,),sign,vm.direct([end,-1,-1,-1],False)
    ids=seq.tolist()
    left=vm.INDEX[tuple(ids[:4])]
    right=vm.INDEX[tuple(ids[4:8])]
    ref=[ids[-1],right,int(k=='Sequence'),s.LITERAL+left]
    return (int(k=='Concurrent'),*ids),sign,vm.direct(ref,False)


def original(t,grade):
    g,k=t['g'],t['k']
    spec,sign,oracle=reference(g,k)
    def marks(x):
        z=a.marks(spec,x)^bool(sign)
        check(np.array_equal(z,vm.execute(oracle,x)^sign),'reference')
        return z
    x=a.OPEN+np.random.default_rng(g+100000).integers(4096,size=(30,8))[:14].tolist()
    y=marks(x).astype(int).tolist()
    expect=[a.sha([x[:i],y[:i],x[i]]) for i in range(16)]
    check(t['sha']==grade['sha']==a.sha([x,y]) and t['x']==x and t['y']==y and
          t['seals']==expect and t['prices']=={'12':a.prices(12),'16':a.prices(16)},'orders')
    goal=np.random.default_rng(g+200000).integers(4096,size=(128,24))
    update=np.random.default_rng(g+210000).random((64,23,12))<.4
    for j in range(23):
        keep=(~update[:,j])@(2**np.arange(12))
        goal[64:,j+1]=(goal[64:,j+1]&~keep)|(goal[64:,j]&keep)
    target=marks(goal)
    check(grade['targets']==a.sha([goal.tolist(),target.astype(int).tolist()]),'goals')
    a.fee(grade['cost'])
    return goal,target,oracle,sign


def forced(data,values,pos):
    # Try every memory in the canonical order, irrespective of prefix gain.
    bank=data.z
    scores=values[:,pos]
    ranked=sorted(range(len(scores)),key=lambda j:(scores[j],j))[:24]
    offers=[]
    for i in ranked:
        f,r=data.rows[i].tolist()
        if pos==0:
            z=data.z[r]&bank
        elif pos==1:
            z=s.PRIOR[data.u[r]&bank,data.b[r]]
        else:
            z=s.PRIOR[data.u[r],data.b[r]|bank]
        check(not np.any(z&~data.z[r]),'eligibility')
        err=s.count((data.v[f]&z)^data.y)
        best=int(np.flatnonzero(err==err.min())[0])
        offers.append(dict(code=[f,r,pos,s.LITERAL+best],loss=int(err[best]),
                           losses=a.sha(err.tobytes())))
    v=min(offers,key=lambda row:row['loss'])
    return v['code'],dict(scores=a.sha(scores.tobytes()),offers=offers,loss=v['loss'])


def bind(data,prior,message,log):
    if message is None:
        return data.decide('live',{'live':prior},log)[0]
    if not message or not len(data.rows):
        menu=[(data.floor,[data.flag,-1,-1,-1])]
        if len(data.rows):
            i=int(np.argmin(data.cost))
            menu.append((int(data.cost[i]),data.rows[i].tolist()+[-1,-1]))
        loss,code=min(menu,key=lambda item:item[0])
        detail=dict(loss=loss,offers=[])
    else:
        pos=int(message,16)-1
        check(0<=pos<3,'channel')
        scores=lr.forward(prior[0],torch.from_numpy(data.feat)*8)[0][-1].numpy()*16
        code,detail=forced(data,scores,pos)
    check(a.raw(detail)==a.raw(log),'binding')
    return code


def prefix(t,f,n,prior,wires,grades,goals,stats):
    x,y=t['x'][:n],t['y'][:n]
    check(f['prior']==prior[1] and f['prefix']==a.sha([x,y]) and
          set(f['arms'])==set(grades)==set(MODES),'receiver scope')
    data=s.Prefix(x,y)
    goal,target,oracle,sign=goals
    rows={}
    stats.update(prefixes=1,parents=len(data.rows),static=int(not data.floor))
    for mode in MODES:
        v=f['arms'][mode]
        code=bind(data,prior,wires[mode],v['log'])
        check(v['code']==code,'selected index')
        k=len(v['log']['offers'])
        stats['free_sites' if mode=='local' else 'forced_sites']+=k
        charge=a.total(f['load'],f['prepare'],v['fit'],v['release'])
        check(charge==v['cost'],'receiver fee')
        ok=a.fee(t['cost'],10) and a.fee(charge,5)
        stats['max_charge_cpu']=max(stats['max_charge_cpu'],charge['cpu'])
        stats['max_charge_kib']=max(stats['max_charge_kib'],charge['kib'])
        graph=vm.program(v,code,'track')
        train=vm.execute(graph,x)
        head=a.readout(train,y)
        check(head==v['head'] and v['log']['loss']==int(np.count_nonzero(
              (train^y[0][0])!=y)),'binding and calibration')
        output=vm.execute(graph,goal)^head['flip']
        performance=deploy_read.measure(output,target)
        matches=performance['equal'] if ok else 0
        check(grades[mode]==dict(performance,ok=ok,q=matches/3072,artifact=v['sha']),'grade')
        exact=vm.separate(graph,head['flip'],oracle,sign)['exact']
        check(not exact or performance['equal']==3072,'equivalence')
        rows[mode]=dict(hits=matches,exact=exact,memory=v['cells']==2,artifact=v['sha'])
        stats.update(grades=1,missed=int(not ok))
    v,w=f['arms']['intact'],f['arms']['restored']
    check(all(v[k]==w[k] for k in v if k not in ('fit','release','cost'))
          and rows['intact']==rows['restored'] and grades['intact']==grades['restored'],'restoration')
    for i in MODES:
        for j in MODES:
            if wires[i]==wires[j]:
                check(rows[i]==rows[j],'same packet')
    return rows


def summarize(cases):
    def hits(m):
        return np.array([row[m]['hits'] for row in cases])
    def compare(m,q):
        delta=hits(m)-hits(q)
        return [int(np.sum(delta>0)),int(np.sum(delta==0)),int(np.sum(delta<0))]
    return dict(missed_marks={m:int((3072-hits(m)).sum()) for m in MODES},
                exact={m:sum(int(r[m]['exact']) for r in cases) for m in MODES},
                memory={m:sum(int(r[m]['memory']) for r in cases) for m in MODES},
                intact_vs={m:compare('intact',m) for m in ('wrong','deleted','local')},
                misleading_vs_local=compare('misleading','local'),
                misleading_harm_gt_02=int(np.sum((hits('local')-hits('misleading'))>61.44)),
                intact_minus_local=(hits('intact')-hits('local')).tolist(),
                misleading_minus_local=(hits('misleading')-hits('local')).tolist())


def audit(root,store):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    docs=lr.read(root,'learn')
    priors=[model(store,h,docs) for h in range(8)]
    tapes=a.load(root,'tapes-ent')
    fits=a.load(root,'search-ent')
    senders={(f['g'],f['k']):sender(f,t) for f,t in zip(fits,tapes,strict=True)}
    wires,receivers,scores=[load(root,q) for q in ('wire','recipient','transfer')]
    counts=Counter()
    packets=defaultdict(list)
    records=defaultdict(list)
    for w,t,q in zip(wires,receivers,scores,strict=True):
        group=t['g']-547400
        prior=priors[(group+1)%8]
        messages=wire(w,senders)
        goals=original(t,q)
        category=t['k'] if t['k'] in a.LAWS[-2:] else 'controls'
        packets[category].append([int(messages[m] or 0) for m in ['intact','misleading']])
        counts.update(actions=t['prices']['16']['actions'],orders=16,sent=int(bool(messages['intact'])))
        check(set(t['fits'])==set(q['records'])=={'12','16'},'endpoints')
        for n in ('12','16'):
            try:
                result=prefix(t,t['fits'][n],int(n),prior,messages,q['records'][n],goals,counts)
            except Exception as exc:
                raise ValueError((t['g'],t['k'],n)) from exc
            records[n,category].append(result)
    counts['forced_register_scores']=11880*counts['forced_sites']
    counts['free_fragment_scores']=12168*counts['free_sites']
    return dict(counts=counts,packets=packets,results={
        n:{k:summarize(records[n,k]) for k in packets} for n in ('12','16')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--store',type=Path)
    args=p.parse_args()
    store=args.store or args.root.parent/'work/.cache/marking/learn'
    print(a.raw(audit(args.root,store)).decode())
