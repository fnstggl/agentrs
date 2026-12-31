"""Reverse-parse canonical deployment bytes, verify paid fits and regrade from record."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np

if __package__:
    from .read_terrain import (BUYERS,LAWS,WIRES,INDEX,catalog,check,exercise,forecast,fresh,get,legal,raw,sha,sig,truth)
else:
    from read_terrain import (BUYERS,LAWS,WIRES,INDEX,catalog,check,exercise,forecast,fresh,get,legal,raw,sha,sig,truth)


@lru_cache(32)
def recover(text):
    """Exact matching of the D01 subset used here. Reconstruct a spec from the DAG."""
    p=json.loads(text)
    check(set(p)=={'nodes','initial','out'} and raw(p)==text.encode() and len(text)<=1000000,'canonical')
    a=p['nodes']
    count=len(a)
    cells=len(p['initial'])
    check(p['initial']==[0]*cells and p['out']==count-1 and type(p['out']) is int,'initial or output')
    check((count,cells) in ((97,8),(111,8),(176,21)),'shape')
    units=count+sum(len(t[2]) for t in a if t[0]=='gather')
    check(units<=65536 and all(type(z) is int for z in p['initial']),'resource')
    for node in a:
        for v in node[1:]:
            check((type(v) is int) or (type(v) is list and all(type(z) is int for z in v)),'types')
    check(a[:3]==[['input'],['gather',0,[v//512 for v in range(4608)]],
                 ['gather',0,[v%512 for v in range(4608)]]],'unpack')
    for j in range(8):
        pos=j*5+3
        check(a[pos:pos+5]==[['constant',j],['compare',1,pos],['read',j],
              ['select',pos+1,2,pos+2],['write',j,pos+3]],'payload latch')
    for j in range(27):
        k,b=divmod(j,3)
        source=2 if k==8 else 5*(k+1)
        check(a[43+j]==['gather',source,[(x//8**b)%8 for x in range(512)]],'field')
    if count==97:
        z=a[70][1]-43
        check(z in WIRES,'tap wire')
        for i in range(70,96):
            check(a[i]==['combine',43+z if i==70 else i-1,i-26],'accumulator')
        check(a[96]==['gather',95,[v//27 for v in range(190)]],'division by 27')
        spec=dict(kind='flat') if z==0 else dict(kind='tap',tap=z)
    else:
        check(a[70:72]==[['constant',8],['compare',1,70]],'frame end')
        step=8 if cells==21 else 3
        operands={43+v:[v] for v in WIRES}
        op=72
        for depth,q in enumerate((9,3,1)):
            layer={}
            for j in range(q):
                left=a[op+1][1]
                check(a[op][0]=='combine' and len(a[op])==3 and a[op+1]==['combine',left,op],'ternary sum')
                keys=[left]+a[op][1:]
                for t in keys:
                    check(t in operands,'read once')
                    layer.setdefault(op+step-1,[]).extend(operands.pop(t))
                if step==8:
                    cell=(op-72)//8+8
                    check(a[op+2:op+7]==[['read',cell],['combine',op+2,op+1],
                          ['gather',op+3,[v%3 for v in range(24)]],
                          ['select',71,op+4,op+2],['write',cell,op+5]],'remainder')
                check(a[op+step-1]==['gather',op+(3 if step==8 else 1),[v//3 for v in range(24)]],
                      'quotient')
                op+=step
            check(not operands,'unused operand')
            operands=layer
        spec=dict(kind='carry' if step==8 else 'drop',order=operands[p['out']])
    return spec,(count,cells,units)


def shape(s):
    """Unordered nesting, invariant to child order at every internal unit."""
    if 'order' not in s:
        return s['kind'],s.get('tap')
    w=s['order']
    check(sorted(w)==WIRES and all(type(i) is int for i in w),'permutation')
    for _ in range(3):
        w=[tuple(sorted(w[i:i+3])) for i in range(0,len(w),3)]
    return s['kind'],w[0]


def fitted(t,spec,a,name,directed,issues):
    method=name.removesuffix('-cold')
    n=32 if method!=name else 16
    model=a['spec']
    known=dict(flat=dict(kind='flat'),oracle=spec)
    known.update({'ordered-'+k:dict(kind=k,order=WIRES) for k in ('drop','carry')})
    if name in known:
        check(known[name]==model,'fixed specification')
        return
    x,y=t['x'][:n],t['y'][:n]
    check(a['prefix']==sig([x,y]),'fit prefix')
    c=fused(a['fit'],a['emission'])
    check(c==a['cost'],'fit plus export')
    w=a['work']
    if method in ('stars','rival'):
        selection,stats=directed[n]
        if method=='rival' and selection['kind']=='flat':
            check([stats[z] for z in ('coarse_batches','coarse_tests','or_tests')]==[3,12,8],
                  'physical coarse counts')
            stats=dict(stats,coarse_batches=2,coarse_tests=8,or_tests=4)
            issues['flat_counter_records']+=1
        check(stats==w,'directed work')
        if 'groups' in selection:
            check(model['kind']==selection['kind'],'dynamics')
            for j,(group,active) in enumerate(zip(selection['groups'],selection['alive'])):
                chunk=model['order'][9*j:9*j+9]
                check(sorted(chunk)==group,'coarse membership')
                partition=[chunk.index(v)//3 for v in group]
                check(1<<catalog()[0].index(partition)&active,'compatible lower membership')
        else:
            check(selection==model,'directed selection')
        return
    yy=np.asarray(y)
    if y[0][0]:
        yy=7-yy
    losses=[int((forecast(dict(kind='tap',tap=i),x)!=yy).sum()) for i in WIRES]
    check(w['flat_tap']==losses,'library fits')
    j=min(range(1,27),key=losses.__getitem__)
    tap=dict(kind='tap',tap=j)
    if method=='tap':
        check(model==tap,'tap')
        return
    options=[known['flat'],tap]+[known['ordered-'+k] for k in ('drop','carry')]
    errors=[losses[0],losses[j]]+[int((forecast(v,x)!=yy).sum()) for v in options[2:]]
    starts={'library':0,'ordinary':20,'wide':80}[method]
    check(w['natural']==errors[2:] and w['starts']==starts,'library')
    if starts:
        for law in ('drop','carry'):
            row=w[law]
            s=dict(kind=law,order=row['order'])
            shape(s)
            errors.append(int((forecast(s,x)!=yy).sum()))
            options.append(s)
            trials=starts*(500+27*26//2)
            check(row['loss']==errors[-1] and row['trials']==trials and 0<=row['noop']<=500*starts
                  and row['calls']==trials+starts-row['noop'] and 0<=row['accepted']<=trials-row['noop']
                  and row['frames']==n*4*row['calls'],'endpoint')
    i=errors.index(min(errors))
    check(w['index']==i and model==options[i] and w['errors']==errors[i],'chosen endpoint')


def fused(f,e):
    legal(f)
    legal(e)
    return dict(cpu=f['cpu']+e['cpu'],wall=f['wall']+e['wall'],kib=max(f['kib'],e['kib']))


def score(train,y,v,goal,ok,lock):
    direct=int(np.count_nonzero(train==y))
    flipped=int(np.count_nonzero(train==7-y))
    sign=int(flipped>direct)
    prediction=7-v if sign else v
    hits=(prediction==goal)&ok
    pairs=np.zeros((8,8),dtype=int)
    np.add.at(pairs,(v.ravel(),goal.ravel()),1)
    return dict(head=sign,artifact=lock,raw=sha(v.tobytes()),prediction=sha(prediction.tobytes()),
                training=sha(train.tobytes()),hits=int(hits.sum()),independent=int(hits[:64].sum()),
                walk=int(hits[64:].sum()),q=int(hits.sum())/1536,later=int(hits[:,1:].sum()),
                first=int(hits[:,0].sum()),paid_wrong=int(train.size-max(direct,flipped)),
                inverse=int(np.sum((7-prediction==goal)&ok)),head_floor=1536-sum(int(max(row)) for row in pairs),
                confusion=pairs.tolist(),ok=ok)


def audit(root):
    locks={}
    issues=Counter()
    totals=Counter()
    goals=get(root,'goals',locks)
    for g,t in zip(INDEX,goals):
        target,flip=truth(*g)
        check(fresh(t['g'])==t['x'] and forecast(target,t['x'],flip).tolist()==t['y'],'goal')
    output=dict(inputs=locks,counts=totals,qualifications=issues,star_prefix_misses=[],by_buyer={})
    for buyer in BUYERS:
        summary=dict(laws={k:{} for k in LAWS},work=Counter(),directed=[])
        output['by_buyer'][buyer]=summary
        bundle=[get(root,s+'-'+buyer,locks) for s in
                ('tapes','audit','base','simple','again-simple','deeper','grade')]
        for i,(t,rep,base,simple,again,deep,g) in enumerate(zip(*bundle)):
            key=INDEX[i]
            k=key[1]
            spec,flip=truth(*key)
            expected=exercise(t,rep,buyer)
            totals['orders']+=32
            totals['actions']+=t['prices']['32']['actions']
            check(all(u['sha']==t['sha'] for u in (base,simple,again,deep,g)),'paid identity')
            check(again['actions']==0 and again['ref']=={m:a['sha'] for m,a in simple['arms'].items()},
                  'rerun graph digests')
            w=summary['work']
            for which,v in [('buyer',t),('audit_buyer',rep),('audit_simple',again)]:
                legal(v['cost'],10)
                w[which+'_cpu']+=v['cost']['cpu']
            w['max_buyer_cpu']=max(w['max_buyer_cpu'],t['cost']['cpu'])
            check(set(base['arms'])=={'flat','ordered-drop','ordered-carry','oracle'},'base')
            for d,methods in [(simple,['tap','library']+([buyer] if expected else [])),(deep,['ordinary','wide'])]:
                check(set(d['arms'])=={m+s for m in methods for s in ('','-cold')},'solver arms')
            arms={**base['arms'],**simple['arms'],**deep['arms']}
            check(arms.keys()==g['arms'].keys() and {a['sha'] for a in arms.values()}==set(g['execution']),
                  'grade execution')
            for cost in g['execution'].values():
                legal(cost)
                w['execution_cpu']+=cost['cpu']
            for m,a in arms.items():
                lock=sha(a['raw'].encode())
                model,size=recover(a['raw'])
                totals['graphs']+=1
                check(a['sha']==lock and model==a['spec'] and size==(a['nodes'],a['cells'],a['units']),'byte semantics')
                fitted(t,spec,a,m,expected,issues)
                ok=legal(a['cost']) and legal(t['cost'],10)
                w['max_fit_cpu']=max(w['max_fit_cpu'],a['cost']['cpu'])
                w['peak_kib']=max(w['peak_kib'],a['cost']['kib'],t['cost']['kib'])
                w['fit_path_cpu']+=a['cost']['cpu']
                for field in ('nodes','cells','units'):
                    totals['max_'+field]=max(totals['max_'+field],a[field])
                z=forecast(model,t['x'])
                held=forecast(model,goals[i]['x'])
                actual=g['arms'][m]
                check(set(actual)==({'32'} if m.endswith('-cold') else {'16','32'}),'endpoint')
                for n,item in actual.items():
                    right=score(z[:int(n)],np.asarray(t['y'][:int(n)]),held,np.asarray(goals[i]['y']),ok,lock)
                    check(right=={h:v for h,v in item.items() if h!='cost'},('deployment',buyer,key,m,n))
                    totals['grades']+=1
                    totals['over_limit']+=int(not ok)
                    legal(item['cost'])
                    w['judge_cpu']+=item['cost']['cpu']
                    tag=m if m.endswith('-cold') else m+'-'+n
                    entry=summary['laws'][k].setdefault(tag,[0,0,0,0,0])
                    # Hits, exact unlabeled structure, paid errors, floor, service successes.
                    for j,value in enumerate((right['hits'],int(shape(model)==shape(spec)),right['paid_wrong'],
                                              right['head_floor'],int(right['q']>=.95))):
                        entry[j]+=value
                    if m in (buyer,buyer+'-cold') and k in ('Drop','Carry') and n=='16' and expected:
                        if buyer=='stars':
                            misses=np.argwhere((7-z[:16] if right['head'] else z[:16])!=t['y'][:16])
                            output['star_prefix_misses'].extend([[t['g'],k,int(j)+1,int(f)+1] for j,f in misses])
                        cold=expected[32][1]
                        summary['directed'].append([t['g'],k,right['hits'],a['work'].get('compatible'),
                                                    cold.get('used',cold.get('earliest_exact'))])
    return output


if __name__=='__main__':
    print(json.dumps(audit(sys.argv[1] if len(sys.argv)>1 else 'pyramid'),sort_keys=True,
                     separators=(',',':'),allow_nan=False))
