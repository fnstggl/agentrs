"""Generate short experiments by tracing a disagreement to its origin."""
from collections import Counter,deque
from random import Random
from .spool import forecast,choose

def witness(m,n):
    # Traverse input positions right to left. An absorbing constant value
    # reveals a difference at reset as soon as the two origins disagree.
    todo=deque([(0,0,())])
    seen=set()
    while todo:
        i,j,w=todo.popleft()
        if (i,j) in seen:continue
        seen.add((i,j))
        if max(0,-1-i)!=max(0,-1-j):return w[::-1]
        for a in range(4):
            todo.append((m[i][a] if i>=0 else i,n[j][a] if j>=0 else j,w+(a,)))
    return None

def synthesize(pool,labels,key,bill,mode='target'):
    rng=Random(key)
    bank=pool[:16]
    # Generate the same 32 noise words as the old buyer. Reserve the last
    # half for disagreement witnesses. A shuffled prefix keeps its length
    # and command counts, leaving the remaining random commands unchanged.
    noise=[tuple(rng.choices(range(4),k=10)) for _ in range(32)]
    words=noise[:]
    pairs=[(i,j) for i in range(len(bank)) for j in range(i+1,len(bank))]
    rng.shuffle(pairs)
    pairs.sort(key=lambda z:z[0]!=0)
    details=[]
    for a,(i,j) in enumerate(pairs[:16],16):
        prefix=witness(bank[i],bank[j])
        assert prefix
        if len(prefix)>10:continue
        assert forecast(bank[i],prefix,labels)!=forecast(bank[j],prefix,labels)
        mix=list(prefix)
        rng.shuffle(mix)
        w=(tuple(mix) if mode=='shuffle' else prefix)+noise[a][len(prefix):]
        if mode!='random':words[a]=w
        details.append((a,i,j,prefix))
    predictions=[[forecast(m,w,labels) for m in bank] for w in words]
    def gini(col):
        return 1-sum(n*n for n in Counter(col).values())/len(col)**2 if col else 0.
    features=[[1.,gini(p),sum(gini(col) for col in zip(*p))/10,0.,0.] for p in predictions]
    j,ev=choose([.01,1.,.5,0.,0.],words,predictions,features,'live')
    ev['witnesses']=details
    bill.update(forecasts=32*len(bank),witnesses=len(details),
                selected=int(any(z[0]==j for z in details)))
    return words[j],ev,bank
