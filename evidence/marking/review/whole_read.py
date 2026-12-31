"""Independent exact count, original search readback and extrapolation over marked spans."""
import argparse
import ctypes as C
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
import json
import os
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
torch.set_num_threads(1)
if __package__:
    from . import mark_math as a
else:
    import mark_math as a

BANK=12168
ROLE=list(permutations(range(12),4))
PAIR=list(permutations(range(12),2))
DEFAULT='work/.cache/marking/whole_path.so'
check=a.check


def lib(path):
    dll=C.CDLL(str(Path(path).resolve()))
    p,i=C.c_void_p,C.c_int
    dll.whole_path.argtypes=[p,p,i,i,p,p,p,p,p,i,p,i,p,p]
    dll.whole_path.restype=i
    return dll


def sweep(dll,x,y,query):
    n=len(x)
    check(n in (16,32) and x.shape==y.shape==(n,8) and x.min()>=0 and x.max()<4096
          and np.isin(y,[0,1]).all(),'input')
    x=np.ascontiguousarray(x,np.uint16)
    y=np.ascontiguousarray(y,np.uint8)
    z=y^y[0,0]
    wire=(((x[:,:,None]>>np.arange(12))&1)!=z[:,:,None]).sum((0,1))
    static=int(wire.argmin())
    count=int(wire[static])
    if count==0:
        check(not query,'skip')
        return [static,-1,-1,-1],count,np.empty((0,2),'i8'),None,[],{},[]
    cap=4096
    first=np.empty((cap,3,2),'i4')
    features=np.empty((cap,80),'f4')
    rows=np.empty((cap,2),'i8')
    base=np.empty(cap,'i4')
    table=np.full(3*cap,-1,'i4')
    wanted=sorted(set(query))
    check(len(wanted)<=312 and (not wanted or 0<=min(wanted)<=max(wanted)<3*cap),'requested sites')
    table[wanted]=np.arange(len(wanted))
    errors=np.empty((len(wanted),BANK),'i4')
    exact=np.empty((65536,2),'i4')
    size=C.c_int()
    ptr=lambda v:v.ctypes.data
    m=dll.whole_path(ptr(x),ptr(y),n,cap,ptr(rows),ptr(base),ptr(features),ptr(first),
                     ptr(table),len(wanted),ptr(errors),len(exact),C.byref(size),ptr(exact))
    check(m>0 and (not wanted or max(wanted)<3*m),('sweep bounds',m))
    rows=rows[:m]
    base=base[:m]
    first=first[:m].reshape(-1,2)
    check(first[:,1].sum()==size.value,'complete hits')
    j=int(base.argmin())
    code=[static,-1,-1,-1]
    if base[j]<count:
        code=[*rows[j].tolist(),-1,-1]
        count=int(base[j])
    prior={}
    for site,err in zip(wanted,errors):
        r,loc=divmod(site,3)
        raw=int(base[r])
        best=min(raw,int(err.min()))
        pick=-1 if raw==best else int(err.argmin())
        check((first[site,0]==pick if best==0 else first[site,0]==BANK) and
              (err==0).sum()==first[site,1],'minimum')
        prior[site]=dict(before=raw,loss=best,exact=int(first[site,1]),site=site,
                         ties=int((err==best).sum())+(best==raw),future=a.sha(err.tobytes()),
                         code=[*rows[r].tolist(),loc,pick])
    return code,count,rows,features[:m],first.tolist(),prior,exact[:size.value].tolist()


@lru_cache(None)
def weights(cache,h,sig):
    with np.load(cache/f'{h}-live-1000.npz',allow_pickle=False) as f:
        v={k:f[k] for k in f.files}
    check(a.sha(b''.join(k.encode()+v[k].tobytes() for k in sorted(v)))==sig,'weight lock')
    return [torch.from_numpy(v[f'{i}.{tag}']) for i in (0,2,4) for tag in ('weight','bias')]


def ordering(params,features,entry,sig):
    if features is None:
        check(entry is None,'empty')
        return []
    z=torch.from_numpy(8*features)
    for i in (0,2,4):
        z=torch.addmm(params[i+1],z,params[i].T)
        if i<4:
            z=torch.nn.functional.silu(z)
    scores=z.numpy().ravel()*16
    order=sorted(range(len(scores)),key=scores.__getitem__)
    check(entry==dict(scores=a.sha(scores.tobytes()),model=sig,
                      estimated=scores[order[:24]].tolist()),'full forecast')
    return order


def family_id(code):
    g,r,pos,term=code
    if term<288 or pos not in (0,1):
        return None
    part=ROLE[term-288]
    ids=(part+ROLE[r] if pos==1 else ROLE[r]+part)+(g,)
    if len(set(ids))<9:
        return None
    value=int(pos==0)
    for digit in ids:
        value=16*value+digit
    return value


def family(pairs,rows,ref):
    keys=[]
    for site,term in pairs:
        code=[*rows[site//3].tolist(),site%3,term]
        index=family_id(code)
        if index is not None:
            keys.append(index)
    if len(rows):
        check(len(keys)==len(set(keys)),'duplicate spelling')
        keys.sort()
        count=sum(i<(1<<36) for i in keys)
        check([count,len(keys)-count]==ref['counts'] and
              a.sha(np.array(keys,'<u8').tobytes())==ref['seal'] and
              keys[0]==ref['minimum'] and ref['complete'],'family support')
    else:
        check(ref['static'] and ref['counts']==[0,0],'flag')
    return keys


def pred(code,w):
    gate,r,pos,term=code
    flag=lambda j:((w>>j)&1)!=0
    def part(u,v):
        return flag(u)&~flag(v)
    def store(key,p=-1,factor=None):
        i,j,k,l=ROLE[key]
        fire=part(i,j)
        stop=part(k,l)
        if p==1:
            fire &= factor
        if p==2:
            stop |= factor
        state=np.zeros_like(w,dtype=bool)
        for t in range(w.shape[1]-1):
            state[:,t+1]=np.where(fire[:,t],True,state[:,t]&~stop[:,t])
        return state
    out=flag(gate)
    if r<0:
        return out
    if term<0:
        return out&store(r)
    if term<24:
        q=flag(term%12)^(term>=12)
    elif term<288:
        q=part(*PAIR[(term-24)%132])^(term>=156)
    else:
        q=store(term-288)
    active=out&store(r,pos,q)
    return active&q if pos==0 else active


def artifact(f):
    obj=f['compact']
    nodes=[]
    cells=len(obj['initial'])
    check(obj['initial']==[0]*cells,'zero state')
    units=len(obj['nodes'])
    for ins in obj['nodes']:
        if ins[0]=='gather':
            check(type(ins[2]) is int and 0<=ins[2]<12,'address')
            units+=4096
            ins=['gather',ins[1],a.field(ins[2])]
        nodes.append(ins)
    raw=a.raw(dict(obj,nodes=nodes))
    check(a.sha(raw)==f['sha'] and len(raw)==f['size'] and units==f['units']<=65536
          and cells==f['cells']<=32 and len(nodes)==f['nodes']<=256,'artifact')
    return nodes,cells,obj['out']


def grade(f,grades,x,y,gx,gy,n,query_cost,expected):
    vm=artifact(f)
    tv=a.execute(vm,x)
    zv=a.execute(vm,gx)
    check(np.array_equal(tv,expected(x)) and np.array_equal(zv,expected(gx)),'program')
    check(set(grades)==({'16','32'} if n==16 else {'32'}),'deadlines')
    for p,rec in grades.items():
        j=int(p)
        head=a.readout(tv[:j],y[:j])
        if j==n:
            check(head==f['head'],'original head')
        else:
            check(head['flip']==f['head']['flip'] or f['head']['errors']>0,'frozen sign')
        err=(zv^head['flip'])!=gy
        num=int((~err).sum())
        fp=int((err&~gy).sum())
        pred=(zv^head['flip']).astype('u1')
        charge=f['cost'] if j==n else a.total(f['cost'],rec['readout'])
        ok=a.fee(charge,5) and a.fee(query_cost,10)
        check(a.fee(rec['readout']) and a.fee(rec['test']) and
              rec['head']==head and rec['charge']==charge and rec['ok']==ok
              and rec['prediction']==a.sha(pred.tobytes()) and rec['artifact']==f['sha']
              and rec['uniform']==err[:64].sum() and rec['persistent']==err[64:].sum()
              and rec['equal']==num and rec['fp']==fp and rec['fn']==3072-num-fp
              and rec['q']==(num/3072 if ok else 0),'grade')
    return grades[str(n)]['equal'] if grades[str(n)]['ok'] else 0


def shortened(earlier,code,loss,offers,order,suffix):
    checked=0
    for method,note in earlier['logs']['32' if suffix else '16']['notes'].items():
        ans,err=code,loss
        logged=note['offers']
        ids=[item['site'] for item in logged]
        check(len(ids)==len(set(ids)) and len(ids)<=24,'sites')
        if method=='live':
            check(ids==order[:24],'nominations')
        for j,proposal in enumerate(logged):
            v=offers[ids[j]]
            check(proposal==dict(v,rank=j),'offer')
            if v['loss']<err:
                ans,err=v['code'],v['loss']
        selected=earlier['arms'][method+suffix]
        check(note['loss']==err and selected['code']==ans,'limited winner')
        checked+=len(logged)
    return checked


def full_choice(order,code,loss,rows,records):
    if loss==0:
        return code,-1
    for rank,i in enumerate(order):
        j=records[i][0]
        if j<BANK:
            return [*rows[i//3].tolist(),i%3,j],rank
    raise ValueError('unrealized grammar')


def path(dll,cache,t,goal,full,finish,search,judged,model,baseline,n):
    check(all(row['sha']==t['sha'] for row in (full,finish,search,judged,model,baseline)),'join')
    x=np.array(t['x'])
    y=np.array(t['y'])
    gx=np.array(goal['x'])
    gy=a.goals(goal)
    device,sign=a.target(t['g'],t['k'])
    check(np.array_equal(a.marks(device,x)^sign,y) and t['sha']==a.sha([t['x'],t['y']]) and
          t['prices'][str(n)]==a.prices(n),'inputs')
    suffix='' if n==16 else '-cold'
    old=search['logs'][str(n)]
    ref=full['logs'][str(n)]
    query=[u['site'] for v in old['notes'].values() for u in v['offers']]
    code,loss,rows,features,record,prior,pairs=sweep(dll,x[:n],y[:n],query)
    check(old['prefix']==ref['prefix']==a.sha([t['x'][:n],t['y'][:n]]) and
          a.sha(rows.tobytes())==ref['parents']==old['parents'] and
          old['rows']==len(rows) and len(rows)*3*BANK==ref['processes'] and
          record==ref['records'] and
          old['features']==(a.sha(features.tobytes()) if len(rows) else ''),'scan')
    network=weights(cache,t['g']-527400,ref['sig'])
    order=ordering(network,features,old['notes']['live']['forecast'],ref['sig'])
    earlier_count=shortened(search,code,loss,prior,order,suffix)
    keys=family(pairs,rows,model['logs'][str(n)])
    caps=dict()
    target=0
    for name,path in [('rank',order),('first',range(len(record)))]:
        f=full['arms'][name+suffix]
        winner,index=full_choice(path,code,loss,rows,record)
        cost=[ref['prepare'],ref['sweep'],f['select']]
        if name=='rank':
            cost.append(ref['load'])
            target=index
        check(winner==f['code'] and index==f['index'] and f['cost']==a.total(*cost)
              and f['head']['errors']==0,'winner')
        caps[name]=grade(f,finish['arms'][name+suffix],x,y,gx,gy,n,t['cost'],lambda w:pred(winner,w))
    live=search['arms']['live'+suffix]
    check((target<24)==(old['notes']['live']['loss']==0) and
          ((target>=24) or live['code']==full['arms']['rank'+suffix]['code']),'pruning')
    caps['limited']=grade(live,judged['arms']['live'+suffix],x,y,gx,gy,n,t['cost'],lambda w:pred(live['code'],w))
    first=model['arms']['first'+suffix]
    if keys:
        spec=(keys[0]>>36,*[int(n,16) for n in format(keys[0]%(1<<36),'09x')])
    else:
        spec=(code[0],)
    caps['family']=grade(first,baseline['arms']['first'+suffix],x,y,gx,gy,n,t['cost'],lambda w:a.marks(spec,w))
    return dict(counts=dict(cases=1,parents=len(rows),sites=len(record),extensions=ref['processes'],
                exact=len(pairs),family_spelling=len(keys),compatible_sites=sum(n>0 for _,n in record),
                old_offers=earlier_count,pruned=int(target>=24),
                advantage=int(caps['rank']>caps['limited']),harm=int(caps['rank']<caps['limited']),
                unchanged_fit=int(caps['rank']==caps['limited']),
                selected_spelling=int(family_id(full['arms']['rank'+suffix]['code']) is not None),
                **{m+'_hits':v for m,v in caps.items()},**{m+'_perfect':int(v==3072) for m,v in caps.items()}),
                selected_index=target,exact_seal=a.sha(pairs),
                maximum=max(full['arms'][m+suffix]['cost']['cpu'] for m in ('first','rank')),
                kib=max(full['arms'][m+suffix]['cost']['kib'] for m in ('first','rank')),
                failed=sum(not v['ok'] for m in ('first','rank') for v in finish['arms'][m+suffix].values()))


def review(dll,base,cache):
    bank=defaultdict(Counter)
    proof=[]
    goals=a.load(base,'goals')
    for schedule in ('uniform','ent'):
        archives=[a.load(base,s+'-'+schedule) for s in ('tapes','full','finish','search','judged','fit','grade')]
        for i,case in enumerate(zip(*archives)):
            g,k=case[0]['g'],case[0]['k']
            for n in (16,32):
                report=path(dll,cache,case[0],goals[i],*case[1:],n)
                bank[f'{schedule}-{k}-{n}'].update(report['counts'])
                proof.append([schedule,g,k,n,report])
    return dict(records=a.sha(proof),caps=len(proof),summary={k:dict(v) for k,v in bank.items()},
                full_scores=480,maximum_fit_cpu=max(z[-1]['maximum'] for z in proof),
                maximum_fit_kib=max(z[-1]['kib'] for z in proof),misses=sum(z[-1]['failed'] for z in proof))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',default=os.environ.get('WHOLE_LIB',DEFAULT))
    parser.add_argument('--base',default=Path('marking'),type=Path)
    parser.add_argument('--weights',default=Path('work/.cache/marking/learn'),type=Path)
    args=parser.parse_args()
    print(a.raw(review(lib(args.library),args.base,args.weights)).decode())


if __name__=='__main__':
    main()
