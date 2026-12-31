"""Check the selected masks against D01 and regenerate the scored goal words."""
from collections import Counter
from random import Random
import numpy as np
from aliases.review.reference import Machine,check,sha,canonical
if __package__:
    from . import global_check as v
else:
    import global_check as v


def requests(g,excluded):
    seen=set()
    r=Random(g+200000)
    def draw(i):
        while True:
            length=3+4*int(i>=128)+r.randrange(4)
            clamps=r.sample(range(4),r.randrange(3))
            word=[(p<<1)|r.getrandbits(1) for p in clamps]
            for _ in range(length-len(clamps)):
                index=r.randrange(5)
                a,b=r.sample(range(4),2)
                word.append(8+16*index+4*a+b)
            r.shuffle(word)
            if tuple(word) not in seen:
                seen.add(tuple(word))
                return word
    initial=[draw(i) for i in range(256)]
    new=initial[:]
    dropped=[i for i,w in enumerate(initial) if tuple(w) in excluded]
    seen.update(excluded)
    for i in dropped:
        new[i]=draw(i)
    return initial,dropped,new


def execute(r,words):
    prog=Machine(r['raw'].encode())
    check(prog.cost['nodes']==r['nodes']<=256 and prog.cost['cells']==r['cells']<=32 and
          prog.cost['charge']<=65536 and prog.cost['bytes']==r['bytes'],'graph cap')
    seq=np.array([w+[88]*(11-len(w)) for w in words],dtype=np.int64)
    cells=np.tile(prog.initial,(len(words),1))
    bits=np.full(len(words),-1)
    lengths=np.array(list(map(len,words)))
    for i,step in enumerate(seq.T):
        cells,labels,_=prog.tick(cells,step)
        mask=(lengths==i)
        bits[mask]=labels[mask]
    expected=v.render(v.pack(words),[r['info']['best']['id']])[:,0]
    check(np.array_equal(bits,expected),'terminal behavior')
    return bits


def grade(r,x,y,values,target,record,cap,eligible):
    a,b=values[:cap],values[32:]
    check(sha(r['raw'].encode())==record['hash']==r['hash'] and
          record['prefix']==sha([x[:cap],y[:cap]]) and record['z']==b.tolist()
          and record['fit_z']==a.tolist(),'lock')
    probs=v.RATES[:,a]
    mass=np.where(y[:cap],probs,1-probs).prod(axis=1)
    head=np.average(v.RATES,axis=0,weights=mass)
    check(max(abs(head-record['head']))<1.e-13,'calibration')
    error=np.square(head[b]-target)
    valid=eligible and r['within'] and v.under(record['cost'])
    q=1-error.mean() if valid else 0.
    long=1-error[128:].mean() if valid else 0.
    check(valid==record['within'] and abs(q-record['q'])<1.e-13 and
          abs(long-record['long'])<1.e-13,'D01 score')
    return bool(valid),float(q),float(long)


def run():
    tapes={k:v.load('tapes-'+k) for k in v.BUYERS}
    fits={k:v.load('fit-'+k) for k in v.BUYERS}
    labels={k:v.load('grade-'+k) for k in v.BUYERS}
    goals=v.load('goals')
    count=Counter()
    quality={k:{n:[] for n in ('16','frozen','32')} for k in v.BUYERS}
    costs={k:Counter() for k in v.BUYERS}
    for j,(g,k) in enumerate(v.KEYS):
        row=goals[j]
        if j%5==0:
            group=[b[i] for b in tapes.values() for i in range(j,j+5)]
            banned={tuple(w) for t in group for w in t['data']['x']}
            first,excluded,words=requests(g,banned)
            count.update(excluded=len(excluded),unique_goals=256)
        check(row['initial']==first and row['x']==words and row['excluded']==excluded and
              row['digest']==sha(words) and row['purchases']==[r['sha'] for r in group],'pool')
        model,rates=v.fixture(g,k)
        exact=np.array([rates[v.ident.clean(model,w)] for w in words])
        check(exact.tolist()==row['truth'],'goal truth')
        for buyer in v.BUYERS:
            src=tapes[buyer][j]
            f=fits[buyer][j]
            t=labels[buyer][j]
            check(src['sha']==t['sha']==f['sha'] and t['goals']==row['digest'],'lineage')
            x,y=v.paid_history(src)
            costs[buyer].update(buy_cpu=src['cost']['cpu'],**v.ident.bill(x))
            for n in (16,32):
                obj=f['arms']['challenge'][str(n)]
                costs[buyer].update(fit_cpu=obj['cost']['cpu'])
                bits=execute(obj,x+words)
                count.update(executions=1,terminal_replies=len(bits))
                for arm,cap in ([('16',16),('frozen',32)] if n==16 else [('32',32)]):
                    result=t['arms']['challenge'][arm]
                    ok,q,long=grade(obj,x,y,bits,exact/20,result,cap,src['within'])
                    quality[buyer][arm].append([q,long])
                    count.update(grades=1,passed=int(ok),scored_words=256)
    summaries={b:{n:{k:np.mean(raw[i::5],axis=0).tolist() for i,k in enumerate(v.LAWS)}
                  for n,raw in t.items()} for b,t in quality.items()}
    return dict(counts=count,charges=costs,mean_Q_long=summaries)


if __name__=='__main__':
    print(canonical(run()).decode())
