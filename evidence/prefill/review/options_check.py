"""Independent reset-level replay of selective-write practice and its eight alternatives."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys

LINES=(6,0,0,6,0,0,0)
OPEN=[[1],[1,12]]
FILES=('prefill/options.md','prefill/option_port.py','prefill/options.py','prefill/host.py',
       'prefill/inquiry.py','prefill/small.py','lab/prefill.py','lab/infix.py','infix/host.py',
       'rollup/practice.py','work/route.py')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def same(x,y,msg):
    check(encode(x)==encode(y),msg)


def digest(x):
    return sha256(x if isinstance(x,bytes) else encode(x)).hexdigest()


def draw(pool,n,rng):
    available=list(pool)
    result=[]
    for _ in range(n):
        k=rng.randrange(len(available))
        result.append(available[k])
        available[k]=available[-1]
        available.pop()
    return result


def setup(i,n):
    rng=Random(17096350+i)
    while True:
        writers=[rng.randrange(n) for _ in range(3*n)]
        if len(set(writers))==n:
            break
    readers=draw(list(range(n))*3,3*n,rng)
    return writers,readers,bool(rng.randrange(2)),bool(rng.randrange(2))


def op(k,a,b):
    return (min(a,b),max(a,b),min(6,a+b),max(0,a-b),abs(a-b),(a+b)//2,6-abs(a-b))[k%7]


def execute(device,word):
    writers,readers,total,flip=device
    memory=[0]*(len(writers)//3)
    val=word[0]
    for token in word[1:]:
        if token<7:
            val=token
            continue
        if token<154:
            j,v=divmod(token-7,7)
            dest=writers[j]
            memory[dest]=min(6,memory[dest]+v) if total else v
        else:
            j=token-154
            v=memory[readers[j]]
        val=op(j,val,v)
    return 6-val if flip else val


def request(reader,w,v):
    return [0]+[7*k+7+a for k,a in zip(w,v)]+[LINES[reader%7],154+reader]


def generate(i,n):
    width=3*n
    rng=Random(17196350+i)
    pair=draw(range(width),2,rng)
    x=OPEN.copy()
    exposure={}
    for j in range(14):
        reader=rng.randrange(width)
        if i%3==0:
            writers=pair
        elif i%3==1:
            count=2 if rng.randrange(4) else 1
            writers=[int(width*rng.random()) for _ in range(count)]
        else:
            writers=[pair[rng.randrange(2)],rng.randrange(width)]
        quantities=[2,4]
        if j%3:
            quantities=[rng.randrange(2-j%3,7) for _ in range(2)]
        x.append(request(reader,writers,quantities))
        prev=exposure.setdefault(reader,[])
        prev.extend(w for w in writers if w not in prev)

    def pick(a):
        return a[rng.randrange(len(a))]
    q=[]
    for j in range(16):
        t=j%4
        if t==3:
            reader,u,v=(rng.randrange(width) for _ in range(3))
        else:
            reader=pick(list(exposure))
            bag=exposure[reader]
            u=pick(bag)
            if t==0:
                v=u
            elif t==1:
                v=rng.randrange(width)
            else:
                v=pick([w for w in bag if w!=u] or [u])
        # The generator consumes both random values on every row, including fixed pairs.
        random_values=(rng.randrange(1,7),rng.randrange(7))
        amounts=((2,2),(4,0),(2,4),random_values)[j//4]
        q.append(request(reader,(u,v),amounts))
    return x,q


def charges(words,width):
    writes=breaks=defaults=0
    for word in words:
        check(1<=len(word)<=6 and type(word[0]) is int and 0<=word[0]<=6,'framing')
        for v in word[1:]:
            check(type(v) is int,'token')
            if 0<=v<7:
                breaks+=1
            elif 7<=v<7+width*7:
                writes+=1
            elif 154<=v<154+width:
                defaults+=1
            else:
                raise ValueError('key range')
    count=len(words)
    return dict(tokens=count+writes+breaks+defaults,ratings=count+writes+breaks,
                buttons=writes+defaults,defaults=defaults,breaks=breaks,resets=count,replies=count)


def alternatives(word,flip):
    r=word[-1]-154
    answer=[]
    allowed=[]
    for bit in range(8):
        a,b=bool(bit&2),bool(bit&1)
        legal=word[1]//7!=word[2]//7 or a==b
        if legal:
            allowed.append(bit)
        z=0
        for hit,token in zip((a,b),word[1:3],strict=True):
            if hit:
                z=min(6,(z if bit&4 else 0)+token%7)
        if r%7 in (3,6):
            z=6-z
        elif r%7==5:
            z//=2
        answer.append(6-z if flip else z)
    return answer,allowed


def inspect_future(x,q,forecast,observed,stats):
    pairs={(w[-1],t//7) for w in x[2:] for t in w[1:-2]}
    stats.update(early_unique_pairs=len(pairs),early_repeats=sum(
        len(w)==5 and w[1]//7==w[2]//7 for w in x[2:]))
    for j,(word,pred,y) in enumerate(zip(q,forecast,observed,strict=True)):
        u,v=word[1]//7,word[2]//7
        first=(word[-1],u) in pairs
        second=(word[-1],v) in pairs
        same_key=u==v
        if j%4<3:
            check(first,'missing first exposure')
        if j%4==0:
            check(same_key,'missed repeat')
        if j%4==2:
            check(second,'missing second exposure')
            if same_key:
                check(not any(a==word[-1] and b!=u for a,b in pairs),'unnecessary repeat')
        legal=[0,3,4,7] if same_key else list(range(8))
        outputs={pred[k] for k in legal}
        check(y in outputs,'no legal matching policy')
        stats.update(first_exposed=int(first),second_exposed=int(second),both_exposed=int(first and second),
                     neither_exposed=int(not first and not second),repeated=int(same_key),
                     second_zero=int(word[2]%7==0),later=1,forecasts=8,legal=len(legal),
                     neutral=int(len(outputs)==1),active=int(len(outputs)>1),
                     mode_sensitive=int(pred[3]!=pred[7]),matches=sum(pred[b]==y for b in legal))
        stats['answers_'+str(len(outputs))]+=1


def verify(row,i,counts,bills):
    n=3+(i//20)%3
    x,q=generate(i,n)
    device=setup(i,n)
    y=[execute(device,w) for w in x]
    forecast=[alternatives(w,y[0]==5)[0] for w in q]
    bill=charges(x+q,3*n)
    before=dict(i=i,slots=n,x=x,y=y,q=q,forecast=forecast,bill=bill)
    check(row['before']==digest(before),'commitment '+str(i))
    future=[execute(device,w) for w in q]
    same(row,dict(**before,before=digest(before),future=future),'row '+str(i))
    for w,p,z in zip(q,forecast,future,strict=True):
        links=[device[0][t//7-1]==device[1][w[-1]-154] for t in w[1:3]]
        action=4*device[2]+2*links[0]+links[1]
        check(p[action]==z,'local counterfactual')
    inspect_future(x,q,forecast,future,counts)
    counts.update(forms=1,early=len(x),reversed=int(device[3]),total_forms=int(device[2]))
    counts['slots_'+str(n)]+=1
    bills.update(bill)


def run(folder,root=Path('.')):
    source={f:digest((root/f).read_bytes()) for f in FILES}
    same(json.loads((folder/'key').read_bytes()),source,'sources')
    counts,bills=Counter(),Counter()
    hashes=[]
    before=[]
    for j in range(500):
        data,bill=json.loads((folder/f'{j}.json').read_bytes())
        check(len(data)==20,'block')
        check(len(bill['time'])==2 and all(0<=f<float('inf') for f in bill['time'])
              and bill['peak']>0,'timing')
        for k,row in enumerate(data):
            verify(row,20*j+k,counts,bills)
            before.append(row['before'])
        hashes.append(digest(data))
    same(hashes,json.loads((folder/'index').read_bytes()),'history')
    return dict(source=digest(source),history=digest(hashes),before=digest(before),
                blocks=len(hashes),counts=counts,bills=bills)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('prefill/.cache/options')
    print(encode(run(folder)).decode())
