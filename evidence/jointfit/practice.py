"""Developer tests of an acquisition intervention. No retired environments."""
import json,random
from itertools import permutations,product
from collections import Counter
from lab.graph import Program
from palette import abstract,allocate,options,step,feature,lock,cold,remap,Margins
from copygraph import predict,compile_copy

def theorem():
    # All two-step maps on four nonzero colors of tag, with four assigned
    # positions. Check maximal intersection under all 4! bijections.
    checks=0
    for x,y in product(range(16),repeat=2):
        def f(code):
            return [i if code&(1<<(i-1)) else 0 for i in range(1,5)]
        pred=[f(x),f(y)]
        for holes in range(5):
            seen={0,*range(holes+1,25)}
            d=allocate([0]*4,pred,seen)
            best=max(len((set(remap(pred[0],t))&set(remap(pred[1],t)))-seen)
                     for t in permutations(range(1,5)))
            assert len(d['protect'])==best
            checks+=1
    return checks

def environment(seed):
    # A private practice graph draws a depth, a delayed transport and
    # a reset. No GUI, parser, historical solver or library adapter.
    rng=random.Random(13+100*seed)
    n=rng.randrange(2,10)
    rows=[[-2]+list(range(n-1)),list(range(1,n))+[-1],[-1]*n]
    rng.shuffle(rows)
    g=dict(table=rows,guard=[])
    code=compile_copy(g,list(range(25)))
    colors=[rng.randrange(4) for _ in range(25)]
    def observe(w,tags):
        x=[25*a+t for a,t in zip(w,tags,strict=True)]
        y=code.run(x)
        return y,[colors[z] for z in y]
    tape=[]
    for w in [[a]*3 for a in range(3)]+[[a,a,b,b] for a,b in list(permutations(range(3),2))[:5]]:
        tags=list(range(1,len(w)+1))
        tape.append((w,tags,observe(w,tags)))
    return tape,observe,rng

def value(tape,tests):
    g=lock(tape)
    p=Program.load(cold(g,tape).dump())
    return sum(a==b for x,y in tests for a,b in zip(p.run(x),y,strict=True))/sum(len(x) for x,_ in tests)

def train():
    xy=[[],[]]
    counts=Counter()
    for seed in range(12):
        tape,ask,rng=environment(seed)
        tests=[]
        for _ in range(4):
            w=[rng.randrange(3) for _ in range(14)]
            tags=rng.sample(range(1,25),14)
            tests.append(([25*a+t for a,t in zip(w,tags)],ask(w,tags)[1]))
        initial=value(tape,tests)
        _,actions=options(tape)
        for d in actions:
            w,tags=d['w'],d['tags']
            reward=value(tape+[(w,tags,ask(w,tags))],tests)-initial
            for j in [0,1]:xy[j].append((feature(d,bool(j)),reward))
            counts['forced']+=1
            counts['calls']+=len(w)
            counts['better' if reward>0 else 'worse' if reward<0 else 'same']+=1
    return [Margins().fit(a) for a in xy],dict(counts)

def test():
    trained,counts=train()
    report=dict(exhaustive=theorem(),practice=counts,weights=[sorted((repr(k),v) for k,v in m.w.items()) for m in trained],trace=[])
    for seed in range(50,54):
        tape,ask,rng=environment(seed)
        for mode in ['learned','blind','cover']:
            for neutral in ([False,True] if mode=='learned' else [False]):
                events=[]
                def measured(w,t):
                    assert len(events)==1 and events[0]['offer']['w']==w and events[0]['offer']['tags']==t
                    return ask(w,t)
                t,bought=step(tape,trained[int(mode=='blind')],lambda s:events.append(json.loads(s)),measured,mode,neutral=neutral)
                g=lock(t)
                obj=cold(g,t)
                visible=sorted({u for _,_,(y,_) in t for u in y})
                event=events[0]
                report['trace'].append(dict(seed=seed,mode=mode,neutral=neutral,bought=bought,
                     seen=visible,selected=event['offer'],considered=event['checked'],
                     reply=t[-1][2] if bought else None,states=len(obj.initial)))
        # Force the exact same intervention with different tags. Transfer
        # only the payload assignment, not architecture or answers.
        _,opts=options(tape)
        a=max(opts,key=lambda d:len(d['protect']))
        w=a['w']
        ts=[list(range(1,len(w)+1)),a['tags']]
        replies=[ask(w,tags) for tags in ts]
        assert abstract(w,ts[0],replies[0])==abstract(w,ts[1],replies[1])
        assert lock(tape+[(w,ts[0],replies[0])])==lock(tape+[(w,ts[1],replies[1])])
        st,buy=step(tape,trained[0],lambda s:None,lambda *_:1/0,price=100000)
        assert not buy and st==tape
    return report

if __name__=='__main__':
    print(json.dumps(test(),separators=(',',':')))
