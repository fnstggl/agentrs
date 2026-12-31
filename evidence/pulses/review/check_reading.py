"""Independent bounded D01 readback, exact meter fit and six oracle scores."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from aliases.review.reference import Machine
from lab import pulse
if __package__:
    from . import check_traces as t
else:
    import check_traces as t

check=t.check


def execute(raw,words):
    check(all(t.valid(w) for w in words),'legal stream')
    vm=Machine(raw)
    check(vm.cost['nodes']<=128 and vm.cost['cells']<=8,'pulse limits')
    frame=np.full((len(words),1+max(map(len,words))),64,np.int64)
    for j,w in enumerate(words):
        frame[j,:len(w)]=w
    cells=np.tile(vm.initial,(len(words),1))
    history=np.empty_like(frame)
    for j,q in enumerate(frame.T):
        cells,history[:,j],_=vm.tick(cells,q)
    result=history[np.arange(len(words)),list(map(len,words))]
    check(int(result.min())>=0 and int(result.max())<=65536,'terminal range')
    return result.tolist(),vm.cost


def build(m):
    v=m['v']
    check(type(v) is list and len(v)==16 and all(type(j) is int and abs(j)<=32 for j in v),
          'displacements')
    if 'reads' in m:
        return pulse.routes(m['reads'],m['writes'],v,m['edit']).dump().encode()
    return pulse.build(m['kind'],v).dump().encode()


def channels(m,words):
    v=m['v']
    if 'reads' in m:
        reads=(0,0) if m['edit']=='cut' else m['reads']
        return [t.routes(reads,m['writes'],v,w) for w in words]
    return [t.energy(m['kind'],v,w) for w in words]


def refit(values,y):
    # Clear the sensor denominator first. Use exact normal equations
    # and take the archived floats as exact binary fractions.
    n=len(y)
    check(len(values)==n>0 and values[0]==0,'origin')
    rates=list(map(Fraction,y))
    prior=1 if rates[0]>=0 else -1
    total=sum(values)
    response=sum(rates)
    xy=sum(u*z for u,z in zip(values,rates))
    xx=sum(u*u for u in values)
    slope=(1024*(n*xy-total*response)+n*1024**2*prior)/(n*xx-total**2+n*1024**2)
    return (response-slope*total/1024)/n,slope


def assess(r,sig,values,y,target):
    n=len(y)
    check(r['sha']==sig and r['values']==values[:n]+values[32:],'counts')
    a,b=refit(values[:n],y)
    predicted=[a+b*e/1024 for e in values[32:]]
    errors=[abs(z-Fraction(u)) for z,u in zip(predicted,target,strict=True)]
    check(len(errors)==128,'goals')
    hits=sum(4*x<=3 for x in errors)
    check(hits==r['hits'] and abs(float(sum(errors))-r['absolute'])<1e-8,'score')
    head=max(abs(float(z)-q) for z,q in zip((a,b),r['head'],strict=True))
    pred=max(abs(float(z)-q) for z,q in zip(predicted,r['pred'],strict=True))
    margin=min(abs(float(z)-.75) for z in errors)
    check(head<1e-9 and pred<1e-8 and margin>1e-8,'rates or near boundary')
    return head,pred,margin


def witness(s,w):
    if s['k'] not in t.LAWS[3:]:
        check(w is None,'no witness')
        return
    short,long=w['short'],w['long']
    check(short==t.schedule('coverage')[2:4] and long==[[0,16]*6,[0]+[48]*11],'reversals')
    h=s['v'][0]**2
    all_words=short+long
    p=build(dict(kind='Plain',v=t.NORMAL))
    check(execute(p,all_words)[0]==[640,640,768,768],'plain collision')
    for law,rates in [('Follow',[37,2,45,2]),('Bridge',[10,37,12,45])]:
        graph=build(dict(kind=law,v=s['v']))
        a=execute(graph,all_words)[0]
        check(a==[t.energy(law,s['v'],word) for word in all_words]==[h*j for j in rates],'timing')
        b=t.display(s,a)
        check(w['models'][law]==dict(clean=b,values=a) and min(abs(b[i]-b[i+1])
              for i in (0,2))>1.5,'separation')


def targets(g,k):
    s=t.world(g,k)
    goals=t.goals(g)
    check(len(set(map(tuple,goals)))==128 and all(12<=len(q)<=16 for q in goals),'fresh goals')
    return s,goals,t.display(s,[t.energy(k,s['v'],w) for w in goals])


def oracle(row,item,buyer):
    x,y=t.evidence(row,buyer)
    g,k=row['g'],row['k']
    s,w,target=targets(g,k)
    check(item['goal_sha']==t.sha(w) and item['target']==target,'goals')
    p=dict(kind=k,v=s['v'])
    raw=build(p)
    z,c=execute(raw,x+w)
    check(z==channels(p,x+w),'reference')
    other=build(dict(kind=k,v=[-u for u in s['v']]))
    check(execute(other,x+w)[0]==z,'reversal')
    check((item['cells'],item['ops'],item['bytes'])==(c['cells'],c['nodes'],c['bytes']),'graph price')
    check(t.display(s,z[32:])==target and min(abs(a+a) for a in target)>.75 and
          item['exact']==128 and item['wrong']==0,'sentinels')
    witness(s,item['proof'])
    check(set(item['caps'])==set(map(str,t.BUDGETS)),'caps')
    stats=[]
    for n in t.BUDGETS:
        r=item['caps'][str(n)]
        a,b,edge=assess(r,t.sha(raw),z,y[:n],target)
        if n==1:
            check(r['head']==[y[0],float(1 if y[0]>=0 else -1)],'one purchase')
        stats.append([r['hits'],r['absolute'],a,b,edge])
    return stats,c


def read(folder,buyer):
    rows=t.archive(folder,'tapes',buyer)
    raw=t.archive(folder,'grade-oracle',buyer)
    groups={k:[] for k in t.LAWS}
    maximum=Counter()
    for q,r in zip(rows,raw,strict=True):
        t.allowed(r['cost'],float('inf'))
        values,c=oracle(q,r,buyer)
        groups[q['k']].append(values)
        for field,value in c.items():
            maximum[field]=max(maximum[field],value)
    totals={}
    for k,rows0 in groups.items():
        table=np.asarray(rows0)
        totals[k]=dict(hits=table[:,:,0].sum(0).astype(int).tolist(),
                  minimum=table[:,:,0].min(0).astype(int).tolist(),
                  solved=(table[:,:,0]>=104).sum(0).tolist(),
                  mean_absolute=np.round(table[:,:,1].sum(0)/1024,10).tolist())
    all_values=np.asarray(list(groups.values())).reshape(-1,5)
    return dict(archives=[t.sha(rows),t.sha(raw)],caps=t.BUDGETS,summary=totals,
                gauges=len(rows),terminals=320*len(rows)+16*12,
                max_head=float(all_values[:,2].max()),max_forecast=float(all_values[:,3].max()),
                min_margin=float(all_values[:,4].min()),graph_max=maximum,
                clock=t.clock([r['cost'] for r in raw]))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical({k:read(folder,k) for k in sys.argv[2:] or t.FIXED}).decode())
