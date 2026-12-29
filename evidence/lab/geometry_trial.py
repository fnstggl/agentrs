"""D09 development falsifier. The graph choice is frozen before 16 or 32 refits."""
import json,sys
from itertools import product
from random import Random
from copy import deepcopy
from dataclasses import asdict
import numpy as np
from .agent import step,train
from .cost import Meter
from .graph import Program,check
from .export import materialize,compile_table
from .refit import refit,geometry
from .decide import structural
from word_agent import deploy_from_arrays
from word_exact import _compare

ALL=list(product(range(4),repeat=4))
GOALS=list(product(range(4),repeat=3))
ENUM=[[list(row[:4]),list(row[4:])] for row in product(range(2),repeat=8)]
KINDS=('novel','keep','relabel')


def fixture(seed,kind,side):
    rng=Random(seed)
    a,b,c,d=rng.sample(range(4),4)
    label=rng.randint(1,3)
    root=[int(j==a) for j in range(4)]
    tail=[int(j==b and side==1) for j in range(4)]
    target=dict(graph=[root,tail],labels=[0,label])
    base=dict(graph=[[0]*4],labels=[0])
    if kind!='novel':
        base=deepcopy(target)
        if kind=='relabel':
            base['labels'][1]=1+label%3
        # Same old graph and labels across the two control recipients.
        base['graph'][1]=[0]*4
        target['graph'][1]=[0]*4
    run=deploy_from_arrays(target['graph'],target['labels'])
    words=[(a,),(a,a),(a,c),(a,d),(b,),(c,),(d,),(b,c)]
    offers=[(c,d),(a,b)]
    rng.shuffle(offers)
    more=rng.sample([w for w in GOALS if (a,b) not in (w[:2],w[1:])],7)
    more+=rng.sample([w for w in GOALS if w not in more],16)
    return base,[(w,run(w)) for w in words],offers,more,run,target


def select(tables,data,m):
    # Exhaustively optimize training mismatch over all four output symbols.
    def error(t):
        counts=[[0]*4 for _ in t]
        for w,y in data:
            s=0
            counts[s][y[0]]+=1
            for u,z in zip(w,y[1:]):
                s=t[s][u]
                counts[s][z]+=1
        return sum(sum(r)-max(r) for r in counts)
    best=min(tables,key=error)
    m.add('deployment',fits=len(tables),proposals=len(tables),rejected=len(tables)-1,
          simulations=len(tables)*sum(len(w)+1 for w,_ in data))
    return json.dumps(best,separators=(',',':'))


def trial(seed,kind,side,est,m):
    base,past,offers,more,run,target=fixture(seed,kind,side)
    def call(cut):
        events=[]
        result=step(deepcopy(base),deepcopy(past),offers,GOALS,deepcopy(est),run,m,events.append,cut)
        check(len(events)==1 and 'reply' not in events[0])
        geom=geometry(materialize(Program.load(result['artifact']),result['size']))
        check(geom==result['choice']['geometry'])
        record=(result['selected'],result['reply']) if result['selected'] else past[0]
        return result,geom,past+[record]+[(w,run(w)) for w in more]
    live,g,data=call(False)
    restart,rg,rd=call(False)
    sever,sg,sd=call(True)
    check(restart==live and g==rg and rd==data)
    rnd=Random(seed+986)
    cand=live['candidates']
    random_g=geometry(rnd.choice(cand))
    # Two-state geometries with only the repeat-letter continuation seen in practice.
    library=[base['graph']]
    for j in range(4):
        x=[int(k==j) for k in range(4)]
        library.extend([[x,[0]*4],[x,x]])
    lib=select(library,data[:16],m)
    enum=select(ENUM,data[:16],m)
    output=dict(seed=seed,kind=kind,side=side,selected=live['selected'],reply=live['reply'],
                logits=live['logits'],cut_selected=sever['selected'],geometry=g,
                rejected=len(live['rejected']),proposed=len(cand),covered=any(
                    _compare(target,t)['exact'] for t in cand))
    gold=[run(w)[-1] for w in ALL]
    def grade(c):
        p=compile_table(c['graph'],c['labels'])
        m.add('judging',calls=len(ALL),simulations=5*len(ALL))
        return sum(p.run(list(w)+[0])[-1]==y for w,y in zip(ALL,gold))/len(ALL)
    for k in (16,32):
        models={name:refit(key,(sd if name=='sever' else data)[:k],m) for name,key in
                [('live',g),('restart',rg),('sever',sg),('library',lib),('enumerate',enum),
                 ('random',random_g),('fixed',geometry(base))]}
        c=models['live']
        broken=deepcopy(c)
        changed=[(s,j) for s,row in enumerate(base['graph']) for j,old in enumerate(row)
                 if c['graph'][s][j]!=old]
        check(len(changed)<=1)
        if changed:
            s,j=changed[0]
            broken['graph'][s][j]=base['graph'][s][j]
        restored=deepcopy(broken)
        if changed:
            restored['graph'][s][j]=c['graph'][s][j]
        check(restored==c and c==models['restart'])
        output[str(k)]=dict(**{name:grade(v) for name,v in models.items()},
                edge=grade(broken),restore=grade(restored),changed=bool(changed),
                exact=_compare(target,c)['exact'])
    return output


def study(group):
    m=Meter()
    est=train(m)
    m.tick('training')
    pilot=asdict(m.bill())
    m=Meter()
    rows=[trial(931000000+group*10000+j*100+i,kind,side,est,m) for j,kind in enumerate(KINDS)
          for i in range(8) for side in (0,1)]
    m.tick('verification')
    return dict(group=group,training=pilot,work=asdict(m.bill()),rows=rows)


def reduce(groups):
    check([z['group'] for z in groups]==list(range(8)))
    boots=np.random.default_rng(902).integers(8,size=(20000,8))
    out={}
    restart,library,harm=[],[],[]
    edge=True
    for kind in KINDS:
        by=[[r for r in z['rows'] if r['kind']==kind] for z in groups]
        check(all(len(s)==16 for s in by))
        result=dict(coverage=sum(r['covered'] for g in by for r in g)/128,
                    purchases=sum(r['selected'] is not None for g in by for r in g),
                    severed_purchases=sum(r['cut_selected'] is not None for g in by for r in g))
        for k in ('16','32'):
            score={a:np.array([[r[k][a] for r in g] for g in by],float) for a in by[0][0][k]}
            check(np.array_equal(score['live'],score['restore']))
            def ci(x):
                return [float(x.mean()),*np.quantile(x.mean(1)[boots].mean(1),(.025,.975)).tolist()]
            delta={n:ci(score['live']-s) for n,s in score.items() if n not in ('changed','exact')}
            result[k]=dict(mean={n:float(s.mean()) for n,s in score.items()},delta=delta)
            if kind=='novel':
                restart.append(delta['restart'][1])
                library.append(delta['library'][1])
                edge &= delta['edge'][1]>0 and score['edge'].mean()<=score['library'].mean()
            else:
                harm.append(max(-delta[n][1] for n in ('restart','library','fixed')))
        out[kind]=result
    out['verdict']='pass' if structural(restart,library,harm,edge) else 'fail'
    return out


if __name__=='__main__':
    if sys.argv[1].endswith('.jsonl'):
        with open(sys.argv[1]) as f:
            print(json.dumps(reduce(list(map(json.loads,f))),indent=2))
    else:
        print(json.dumps(study(int(sys.argv[1])),separators=(',',':')))
