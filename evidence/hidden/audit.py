"""Resimulate devices, refit heads in new processes and certify finite equivalence."""
import json, sys, subprocess
from collections import deque
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'factors'))
from grade import check,draw,tape,source,shuffle,Program,canonical


def world(i,kind):
    h=dict(binary=2,ternary=3,keep=1,relabel=1)[kind]
    r=draw(41381*i+172)
    op=source(i)
    p=shuffle(r)
    rules=[(r(h), r(2), bool(r(4)), r(4), r(h)) for _ in range(18)]
    def step(s,x):
        q,z=s
        target,b,en,c,a=rules[6*q+x]
        v=(z,(z+1)%h,(z-1)%h,a)[c]
        return (op[p[x]][q],v), int(b ^ (en and target==z) ^ (kind=='relabel'))
    def answer(w):
        s=(0,0)
        out=''
        for x in map(int,w):
            s,y=step(s,x)
            out+=str(y)
        return out
    return step,answer,tape(i*58741+111),tape(i*19289+37,128,24)


def certify(step,m,head):
    queue=deque([((0,0),m.initial,'')])
    visited=set()
    while queue:
        a,b,w=queue.popleft()
        if (a,b) in visited:
            continue
        visited.add((a,b))
        for x in range(6):
            s,y=step(a,x)
            t,z=m.step(b,x)
            if head[z]!=y:
                return w+str(x)
            queue.append((s,t,w+str(x)))
    return None


def grade(world_data,raw,rows):
    step,f,_,queries=world_data
    if not raw:
        return dict(whole=0,bits=0,witness='missing')
    m=Program.load(raw)
    proc=subprocess.run([sys.executable,'-I','-B',str(HERE.parent/'latent_lab'/'verify.py'),'--deploy'],
                        input=json.dumps([raw,rows,queries]),text=True,capture_output=True,check=True)
    head,answers=json.loads(proc.stdout)
    def predict(w):
        return ''.join(str(head[x]) for x in m.run(list(map(int,w))))
    check(answers==list(map(predict,queries)))
    truth=list(map(f,queries))
    return dict(whole=sum(x==y for x,y in zip(answers,truth,strict=True)),
                bits=sum(x==y for x,y in zip(''.join(answers),''.join(truth),strict=True)),
                head=head,fit=sum(predict(w)==y for w,y in rows),witness=certify(step,m,head))


if __name__=='__main__':
    for line in (HERE/'passive.jsonl').read_text().splitlines():
        r=json.loads(line)
        i,k,n=r['id'],r['kind'],r['n']
        env=world(i,k)
        rows=[[w,env[1](w)] for w in env[2][:n]]
        result=grade(env,r['raw'],rows)
        if r['raw']:
            check(result['fit']==n)
        print(json.dumps(dict(id=i,kind=k,n=n,prior=canonical(source(i)) in r['bank'],**result)))
