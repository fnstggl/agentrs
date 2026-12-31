"""Second training run. Independently condition the changed anchor on paid pulses."""
from collections import Counter
from pathlib import Path
import gzip
import json
import sys
import time
import numpy as np
from carousel.review import practice_read as prior

ensure=prior.ensure
digest=prior.digest
VALUES=np.arange(729,dtype=np.int32)
COL=((VALUES[:,None]//(3**np.arange(5,-1,-1)))%3-1).astype('i1')
EVERY=(1<<729)-1


def replies():
    """All 31 nonempty five-tick subsets. Dimension order law,mask,sensor,column."""
    live=(np.arange(1,32)[:,None]&(1<<np.arange(5)))>0
    result=np.empty((3,31,13,729),np.int8)
    for m in range(3):
        pos=np.broadcast_to(np.arange(0,12,2,dtype='i1'),(31,729,6))
        held=np.zeros_like(pos,bool)
        for tick in live.T:
            q=(pos+COL*(tick[:,None,None]&~held))%13
            co=(q[:,:,:,None]==q[:,:,None,:]).sum(3)>1
            held=(m==2)&co&~held
            pos=np.where((m==1)&co,pos,q)
        for s in range(13):
            result[m,:,s]=(((pos-s)%13)<4).sum(2)
    return result


def menu(a):
    bins={}
    for reading in range(7):
        packed=np.packbits(a==reading,axis=-1,bitorder='little')
        for j in range(31):
            for sensor in range(13):
                bins[j+1,sensor,reading]=tuple(int.from_bytes(packed[m,j,sensor],'little')
                                                for m in range(3))
    return bins


def select(mask,u):
    # Ascending set bits enumerate the feasible columns in lexicographic order.
    require_n=mask.bit_count()
    ensure(require_n and 0<=u<1,'conditional draw')
    rank=int(u*require_n)
    low,high=0,728
    while low<high:
        pivot=(low+high)//2
        if (mask & ((1<<(pivot+1))-1)).bit_count()>rank:
            high=pivot
        else:
            low=pivot+1
    ensure((mask>>low)&1,'selected bit')
    return low


def sample(condition,orders,paid,draw):
    keep=[[EVERY]*4 for _ in range(3)]
    offset=(paid[0]-2)%7
    ensure(len(orders)==len(paid)==16 and len(draw)==5 and paid[1]==(offset+1)%7,'sampling inputs')
    for word,result in zip(orders[2:],paid[2:],strict=True):
        commands={w for w in word[:5] if w}
        ensure(len(commands)==1,'pulse')
        c=commands.pop()-1
        ensure(0<=c<4,'active command')
        mask=sum(1<<j for j,t in enumerate(word[:5]) if t)
        found=condition[mask,word[-1],(result-offset)%7]
        for mode,bits in enumerate(found):
            keep[mode][c]&=bits
    sizes=[[v.bit_count() for v in strip] for strip in keep]
    masses=[a*b*c*d for a,b,c,d in sizes]
    total=sum(masses)
    ensure(total>0,'nonempty support')
    q=draw[0]*total
    mode=0 if q<masses[0] else 1 if q<masses[0]+masses[1] else 2
    ensure(masses[mode]>0,'mode draw')
    columns=[select(v,r) for v,r in zip(keep[mode],draw[1:],strict=True)]
    return sizes,masses,mode,columns


def replace(h,b,x,y,before,table,metrics):
    gen=np.random.default_rng([710316,h,b])
    draws=gen.random(500).reshape(100,5)
    sizes,masses,modes,indices=zip(*(sample(table,words,answers,quantiles)
        for words,answers,quantiles in zip(x.tolist(),y.tolist(),draws.tolist(),strict=True)),strict=True)
    sizes,masses,indices=(np.asarray(t,dtype='<i8') for t in (sizes,masses,indices))
    out=before.copy()
    for command in range(4):
        out[:,0,:,command]=COL[indices[:,command]]
    ensure(np.array_equal(out[...,4:],before[...,4:]),'unused responses')
    changed=int(np.any(before!=out,axis=(1,2,3)).sum())
    metrics['pulse_rows']+=100
    metrics['unobserved_command']+=int((sizes==729).all(1).sum())
    metrics['changed']+=changed
    metrics['singleton_table_and_mode']+=int((masses.sum(1)==1).sum())
    metrics['all_three_modes']+=int((masses>0).all(1).sum())
    metrics['unique_mode']+=int(((masses>0).sum(1)==1).sum())
    for m in range(3):
        metrics['law_'+str(m)]+=modes.count(m)
    record=dict(count=digest(sizes.tobytes()),masses=digest(masses.tobytes()),
                weights=digest(draws.tobytes()),chosen=digest(indices.tobytes()),changed=changed)
    return out,record


def screen(h,b,x,y):
    # A direct table adds the displacements once per occurrence, in any order.
    r=np.random.default_rng([674128,h,b])
    proposals=r.integers(-1,2,size=(100,32,6,7),dtype='i1')
    counts=(x[:,:,:5,None]==np.arange(1,8)).sum(2,dtype=np.int8)
    end=np.einsum('bmcj,btj->bmtc',proposals,counts)+np.arange(0,12,2,dtype='i1')
    hits=(((end-x[:,None,:,5:])%13)<4).sum(-1,dtype=np.int8)
    forecast=(hits+y[:,None,:1]-2)%7
    correct=(forecast==y[:,None]).sum(-1)
    idx=correct.argmax(1)
    start=proposals[np.arange(100),idx][:,None]
    actions=np.zeros((100,63,2),np.int8)
    actions[:,:31,0]=np.arange(31)
    actions[:,31:]=prior.PAIR[r.integers(420,size=(100,32))]
    return start,actions,digest(forecast.tobytes()+correct.tobytes()+idx.tobytes())


def batch(h,b,source,kernel,table,metrics):
    ensure(source['b']==b,'batch number')
    before={k:source[k] for k in ('b','x','paid','starts','anchors','links','feature','shift',
                                   'prefix','forecast')}
    ensure(digest(before)==source['pre'],'source seal')
    x=np.frombuffer(bytes.fromhex(source['x']),'i1').reshape(100,24,6)
    y=np.frombuffer(bytes.fromhex(source['paid']),'i1').reshape(100,16)
    ensure(not x[:,:2,:5].any() and not x[:,0,5].any() and (x[:,1,5]==9).all()
           and x[:,:,:5].max()<=4 and (y.min()>=0) and (y.max()<=6),'opening and alphabet')
    roots,e,screened=screen(h,b,x[:,:16],y)
    ensure(screened==source['starts'] and digest(roots.tobytes())==source['anchors']
           and digest(e.tobytes())==source['links'],'screen')
    change={}
    if b%2:
        roots,change=replace(h,b,x[:,:16],y,roots,table,metrics)
    raw=kernel(roots,e,x)
    residues=(y[:,None]-raw[:,:,:16])%7
    ballots=(residues[...,None]==np.arange(7)).sum(2)
    shift=ballots.argmax(2).astype('i1')
    locked=(raw+shift[:,:,None])%7
    current=locked[...,:16]
    future=locked[...,16:]
    features=prior.features(e,current,y)
    item=dict(b=b,source=source['pre'],conditional=change,anchors=digest(roots.tobytes()),
              feature=digest(features.tobytes()),prefix=digest(current.tobytes()),
              shift=digest(shift.tobytes()),forecast=digest(future.tobytes()))
    item['pre']=digest(item)
    labels=np.frombuffer(bytes.fromhex(source['reply']),'i1').reshape(100,8)
    actual=prior.outcomes(future,labels)
    shifted=prior.outcomes(future,labels[np.arange(1,101)%100])
    item.update(credit=digest(actual.tobytes()),swap=digest(shifted.tobytes()))
    if b%2==0:
        ensure(all(item[k]==source[k] for k in ('anchors','feature','prefix','shift','forecast',
                                               'credit','swap')),'fixed batches')
    else:
        metrics['perfect_unconnected_prefix']+=int((current[:,0,:]==y).all(1).sum())
        metrics['perfect_unconnected_future']+=int((future[:,0,:]==labels).all(1).sum())
    return features,actual,shifted,e,item


def single(root,h,kernel,table):
    raw=(root/f'practice-{h}.json.gz').read_bytes()
    old=json.loads(gzip.decompress(raw))
    paid=json.loads(gzip.decompress((root/f'matched-{h}.json.gz').read_bytes()))
    parent=digest(raw)
    ensure(old['h']==paid['h']==h and paid['source']==parent,'history binding')
    ensure(paid['orders']==paid['moves']==0 and len(paid['bills'])==101 and
           len(old['events'])==len(paid['events'])==100,'inventory')
    costs=[paid['setup']]+paid['bills']
    ensure(all(v>=0 for c in costs for v in c.values()),'meter')
    charge={k:sum(c[k] for c in costs) for k in ('cpu','wall')}
    charge['kib']=max(c['kib'] for c in costs)
    ensure(charge==paid['cost'],'total')
    metrics=Counter()
    validation=batch(h,100,old['valid'],kernel,table,metrics)
    ensure(validation[4]==paid['valid'],'held examples')
    state={k:np.zeros((39,41)) for k in ('joint','single')}
    results={}
    stats={'pulse':Counter(),'mixed':Counter()}
    for j in range(101):
        event={}
        if j:
            design,true,swapped,links,event=batch(h,j-1,old['events'][j-1],kernel,table,metrics)
            prior.diagnostics(stats['pulse' if j%2==0 else 'mixed'],true,links)
            prior.accumulate(state,design,true,swapped)
        coeff=prior.solve(state)
        stat=digest(prior.ashex(state))
        parameter=digest(prior.ashex(coeff))
        if j:
            reference=paid['events'][j-1]
            expected=dict(event,stat=stat,parameter=parameter)
            if expected!=reference:
                raise ValueError((h,j,sorted(k for k in expected if expected[k]!=reference.get(k))))
        if j<=1:
            ensure(parameter==old['params'][str(j)],'unchanged early fit')
        assessed={}
        if j in prior.CUTS:
            assessed=prior.valid(coeff,validation)
            ensure(assessed==paid['validation'][str(j)],'held assessment')
            results[str(j)]={k:sum(v['hits']) for k,v in assessed['rows'].items()}
            results[str(j)]['best_available']=round(800*assessed['ceiling'])
        parent=digest(dict(h=h,b=j,stat=stat,parameter=parameter,state=prior.ashex(state),
                    event=event,bill=paid['bills'][j],parent=parent,validation=assessed))
    ensure(parent==paid['end'],'checkpoint chain')
    return dict(h=h,source=paid['source'],end=parent,matched=metrics,diagnostics=stats,
                validation=results,cost=charge)


def main(library,root=Path('carousel')):
    t=time.process_time()
    table=menu(replies())
    kernel=prior.read_kernel(library)
    all_groups=[]
    gains={str(k):Counter() for k in prior.CUTS}
    totals=Counter()
    diagnostic={'mixed':Counter(),'pulse':Counter()}
    for h in range(8):
        r=single(root,h,kernel,table)
        print('history',h,'cumulative CPU s',round(time.process_time()-t,3),file=sys.stderr,flush=True)
        all_groups.append(r)
        totals.update(r['matched'])
        for k,v in r['diagnostics'].items():
            diagnostic[k].update(v)
        for k,v in r['validation'].items():
            gains[k].update(v)
    return dict(histories=all_groups,new_orders=0,replayed_train=80000,validation=800,
                examined_anchors=80800*32,forecast_values=80800*63*8,
                states=808,validation_gain_over_6400=gains,diagnostics=diagnostic,
                total=totals,original_cpu=sum(r['cost']['cpu'] for r in all_groups))


if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),sort_keys=True,separators=(',',':')))
