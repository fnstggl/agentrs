"""Check coupled-machine traces, finite-state equality and a product obstruction."""
from grade import source,draw,shuffle,tape,Program,check,same_donor
from collections import deque
from itertools import product
from pathlib import Path
import json,sys,subprocess

HERE=Path(__file__).resolve().parent


def controller(i):
    ops=source(i)
    r=draw(i*22573+99)
    p=shuffle(r)
    keys=shuffle(r)
    target=r(3)
    initial=(0,r(2))
    def step(s,x):
        q,b=s
        k=keys.index(x)
        if k<2:
            b=k
        elif q==target:
            b=1-b
        return (ops[p[x]][q],b)
    def answer(w):
        s=initial
        y=''
        for x in map(int,w):
            s=step(s,x)
            y+=str(s[1])
        return y
    return initial,step,answer


def obstruction(i):
    # Acting with any fixed word defines one unary map on each local
    # state set. For size <=3 it satisfies f^8 = f^2. A phase that
    # alternates and flips a latch on one half of the cycle may not.
    init,step,f=controller(i)
    access={init:''}
    queue=deque([init])
    while queue:
        s=queue.popleft()
        for x in range(6):
            t=step(s,x)
            if t not in access:
                queue.append(t)
                access[t]=access[s]+str(x)
    for length in range(1,5):
        for v in product(range(6),repeat=length):
            for start,prefix in access.items():
                state=start
                for j in range(8):
                    for x in v:
                        state=step(state,x)
                    if j==1:
                        a=state
                if a[1]!=state[1]:
                    repeat=''.join(map(str,v))
                    w,z=prefix+repeat*2,prefix+repeat*8
                    check(f(w)[-1]!=f(z)[-1])
                    return [prefix,repeat,f(w)[-1],f(z)[-1]]
    return None


def exact(i,graph,head):
    init,step,f=controller(i)
    m=Program.load(graph)
    queue=deque([(init,m.initial,'')])
    done=set()
    while queue:
        s,t,w=queue.popleft()
        if (s,t) in done:
            continue
        done.add((s,t))
        for x in range(6):
            a=step(s,x)
            b,z=m.step(t,x)
            if head[z]!=a[1]:
                return w+str(x)
            queue.append((a,b,w+str(x)))
    return None


def grade(r):
    i=r['id']
    f=controller(i)[2]
    base=tape(3719*i+33)
    qs=tape(21787*i+13,128,24)
    truth=[f(w) for w in qs]
    rows=r['rows']+r['late']
    check(len(rows)==len(set(w for w,y in rows))==32)
    check(rows==[[w,f(w)] for w in base[:8]+[q['w'] for q in r['log']]+base[16:]])
    check(all(q['y']==f(q['w']) for q in r['log']))
    proof=obstruction(i)
    donor=r['d']['g']
    scores={}
    for n in (8,16,32):
        for name in ('eight','live','cut','sham','restore','cold','reverse','passive','flat','all'):
            if (n==8 and name!='eight') or (name=='all' and n!=32):
                continue
            raw=r['raw'].get(name)
            k=str(n)+'/'+name
            if not raw:
                scores[k]=None
                continue
            train=rows if name!='passive' else [[w,f(w)] for w in base]
            payload=json.dumps([raw,train[:n],qs])
            result=subprocess.run([sys.executable,'-I','-B',str(HERE.parent/'latent_lab'/'verify.py'),'--deploy'],
                                   input=payload,text=True,capture_output=True,check=True)
            head,answers=json.loads(result.stdout)
            scores[k]=[sum(x==y for x,y in zip(answers,truth,strict=True)),exact(i,raw,head),head]
    for n in ['16/','32/']:
        check(scores[n+'live']==scores[n+'sham']==scores[n+'restore'])
    return {'id':i,'donor_ok':bool(donor and same_donor(i,1,donor)), 'witness':proof,
            'width':len(r['bank'][0].split('/')[0]) if r['bank'] else 0,
            'restarts_identical':[r['raw'][k]==r['raw']['live'] for k in ('cold','reverse','all')],
            'scores':scores}


if __name__=='__main__':
    for line in open(sys.argv[1]):
        print(json.dumps(grade(json.loads(line))),flush=True)
