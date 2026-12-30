"""Fresh table-based scorer. Product proof uses an independent carry implementation."""
from collections import Counter,deque
from random import Random
from .audit import require,stream,prove
from .world import sample
from .final import SOURCES,target,fit,policy
from lab.merge_transducer import compile_table
from hashlib import sha256
import sys,json
from statistics import mean

def certificate(seed,kind,g,head):
    if kind=='integer':return prove(g,head,seed)
    weights=Random(f'contributions/{seed}').sample(range(1,16),4)
    queue=deque([(0,0,0,0,[])])
    seen=set()
    while queue:
        i,carry,l,m,path=queue.popleft()
        if (i,carry,l,m) in seen:continue
        seen.add((i,carry,l,m))
        for x,b in enumerate(weights):
            h,z=divmod(carry+b,2)
            t,j=g[i][x]
            if head[t]!=(z^int(kind=='toggle' and l and m)):
                return dict(equal=False,witness=path+[x])
            queue.append((j,h,m,z,path+[x]))
    return dict(equal=True,pairs=len(seen))

def fits(r):
    seed,kind=r['seed'],r['kind']
    f=target(seed,kind)
    W=sample(seed,36,128,'held')
    Y=[f(w) for w in W]
    data=r['paid']
    require(len(data)==len({tuple(w) for w,y in data})==32)
    tape=sample(seed)
    require(all(list(f(w))==y for w,y in data))
    require(all(list(w)==data[i][0] for i,w in enumerate(tape) if i<8 or i>=16))
    for name,a in r['arms'].items():
        d=a['paid']
        require(len(d)==len(set(tuple(w) for w,y in d)) and d[:8]==data[:8])
        require(len(d)==(8 if name=='stop' else 16))
        require(all(list(f(w))==y==list(stream(a['graph'],w)) for w,y in d))
        q=[tuple(stream(a['graph'],w)) for w in W]
        require(a['score']==dict(whole=sum(y==p for y,p in zip(Y,q)),final=sum(y[-1]==p[-1] for y,p in zip(Y,q))))
    chosen=r['arms'][r['choices']['live']]
    require(chosen['paid']==data[:len(chosen['paid'])])
    proof={}
    for n in ('16','32'):
        tables=r['graphs'][n]
        require(tables['held']==tables['restore']==chosen['graph'])
        require(tables['initial']==r['arms']['stop']['graph'])
        proof[n]={}
        for k,g in tables.items():
            z=r['fits'][n][k]
            require(sha256(compile_table(g).encode()).hexdigest()==z['sha'])
            C=[[0,0],[0,0]]
            for w,y in data[:int(n)]:
                for p,b in zip(stream(g,w),y,strict=True):C[p][b]+=1
            h=[int(i<j) for i,j in C]
            require(z['counts']==C and h==z['head'])
            A=[tuple(h[i] for i in stream(g,w)) for w in W]
            require(z['whole']==sum(y==p for y,p in zip(Y,A)))
            require(z['final']==sum(y[-1]==p[-1] for y,p in zip(Y,A)))
            require(z['bits_right']==sum(i==j for y,p in zip(Y,A) for i,j in zip(y,p)))
            if kind in ('integer','shift','toggle'):
                proof[n][k]=certificate(seed,kind,g,h)
    return proof

def utility(r,a):
    q=r['arms'][r['choices'][a]]
    return q['score']['whole']/128-.01*(len(q['paid'])-8)

def summary(rows,training):
    require([(r['seed'],r['kind']) for r in rows]==[(i,k) for i in range(5100,5116) for k in SOURCES])
    live,blind=[fit(training,m) for m in ('live','blind')]
    verified={}
    total=0
    for i,r in enumerate(rows):
        m=r['meta']
        swap=rows[(i//6)*6+(i+1)%6]['meta']
        for j,(label,model) in enumerate([('live',live),('blind',blind),('swapped',live)]):
            decision,scores=policy(m,model,label,swap)
            require(decision==r['choices'][label])
            require(all(abs(scores[a]-v)<1e-10 for a,v in r['values'][j].items()))
        verified[str(r['seed'])+r['kind']]=fits(r)
        total+=sum(map(len,r['fits'].values()))
    report={}
    for k in SOURCES:
        cases=[r for r in rows if r['kind']==k]
        x=report[k]={}
        x['choices']=Counter(r['choices']['live'] for r in cases)
        x['change_blind']=sum(r['choices']['blind']!=r['choices']['live'] for r in cases)
        x['change_swap']=sum(r['choices']['swapped']!=r['choices']['live'] for r in cases)
        x['buyer']={}
        for a in cases[0]['choices']:
            deltas=[utility(r,'live')-utility(r,a) for r in cases]
            chosen=[r['arms'][r['choices'][a]] for r in cases]
            x['buyer'][a]=dict(whole=sum(q['score']['whole'] for q in chosen),
                words=sum(len(q['paid']) for q in chosen),net=mean(utility(r,a) for r in cases),
                wins=sum(d>0 for d in deltas),losses=sum(d<0 for d in deltas),delta=mean(deltas))
        x['unchanged']=sum(r['fits']['16']['held']['sha']==r['fits']['32']['held']['sha'] for r in cases)
        for n in ('16','32'):
            scores=[r['fits'][n] for r in cases]
            x[n]={}
            for a in scores[0]:
                x[n][a]={u:sum(q[a][u] for q in scores) for u in ('whole','final','bits_right')}
                x[n][a]['same_as_lock']=sum(q[a]['sha']==q['held']['sha'] for q in scores)
                if k in ('integer','shift','toggle'):
                    x[n][a]['exact']=sum(verified[str(r['seed'])+k][n][a]['equal'] for r in cases)
            x[n]['update_equals_cold']=sum(q['updated']['sha']==q['rebuild']['sha'] for q in scores)
        x['selected_rules']=Counter(str((r['arms'][r['choices']['live']]['detail'] or {}).get('rule')) for r in cases)
        x['reused32']=sum(r['work']['32']['update']['work'].get('reused',0) for r in cases)
        x['eq_limit']=sum(r['work'][n]['equations']['work'].get('limit',0) for r in cases for n in ('16','32'))
    return dict(fits=total,summary=report,proof=verified)

if __name__=='__main__':
    with open(sys.argv[1]) as a,open(sys.argv[2]) as b:
        print(json.dumps(summary(list(map(json.loads,a)),list(map(json.loads,b))),separators=(',',':')))
