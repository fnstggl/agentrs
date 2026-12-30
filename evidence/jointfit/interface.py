"""Public deterministic development interface. Only learner input is action and returned tags."""
import random,json
from itertools import permutations
from collections import deque
from matplotlib.cbook import _Stack
from copygraph import choose,induce,predict,compile_copy,refit
from time import process_time_ns
from hashlib import sha256

colors=[1,3,0,2]
def label(x):return colors[x%4]

def read(k,p,w,tags=None):
    d=_Stack() if k else deque()
    y=[]
    for a,x in zip(w,tags if tags is not None else range(1,len(w)+1),strict=True):
        op=p[a]
        if k:
            if op==0:d.push(x)
            elif op==1:d.back()
            else:d.forward()
            y.append(d() or 0)
        else:
            if op==0:d.append(x)
            elif op==1:
                if d:d.pop()
            else:d.clear()
            y.append(d[-1] if d else 0)
    return y

def initial():
    seed=random.Random(919)
    return [[i]*3 for i in range(3)]+[[seed.randrange(3) for _ in range(8)] for j in range(5)]

def late():
    seed=random.Random(920)
    return [[seed.randrange(3) for _ in range(16)] for j in range(16)]

def queries(p):
    seed=random.Random(921)
    for j in range(96):
        n=(12,24,48)[j%3]
        yield [seed.randrange(3) for _ in range(n)],[seed.randrange(1,5) for _ in range(n)]
    for n in [2,4,6,8,10,12,14,16]:
        for seq in ['0'*n+'1'*n+'2'*n,'0'*n+'1'*(n//2)+'0'+'2'*n+'1'*n,
                    '0'*n+'12'+'1'*n,'0'*n+'1'*n+'0'+'2'*n]:
            yield [p.index(int(a)) for a in seq],[seed.randrange(1,25) for _ in seq]

def compatible(tape):
    return [[k,p] for k in [0,1] for p in permutations(range(3)) if
            all(read(k,p,w)==y for w,y in tape)]

def case(k,p):
    timer=process_time_ns()
    rows=[(w,read(k,p,w)) for w in initial()]
    result={'source':k,'binding':p,'initial':rows.copy(),'actions':[],'locks':{}}
    result['library8']=compatible(rows)
    for _ in range(8):
        order=json.dumps(choose(rows),sort_keys=True)
        w=json.loads(order)['w']
        assert 0<len(w)<=24 and all(w!=v for v,_ in rows)
        y=read(k,p,w)
        result['actions'].append([json.loads(order),y])
        rows.append((w,y))
    result['library16']=compatible(rows)
    lock,proof=induce(rows)
    result['time16']=process_time_ns()-timer
    result['proof']=proof
    assert len(lock['table'][0])<=32
    assert induce(rows)[0]==lock
    rev=induce(rows[::-1])[0]
    assert rev==lock
    result['locks']['live']=lock
    result['locks']['initial']=induce(rows[:8])[0]
    result['locks']['no_growth']=dict(table=[[t[0] if t[0]<0 else -1] for t in lock['table']],guard=lock['guard'])
    result['locks']['forward']=induce(rows,False)[0]
    for a,t in enumerate(lock['table']):
        if t[0]>0:
            cut=json.loads(json.dumps(lock))
            cut['table'][a][0]=-1
            result['locks']['delete']=cut
            restored=json.loads(json.dumps(cut))
            restored['table'][a][0]=t[0]
            assert restored==lock
            result['locks']['restore']=restored
            result['edge']=[a,t[0]]
            break
    result['late']=[(w,read(k,p,w)) for w in late()]
    rows=rows+result['late']
    result['library32']=compatible(rows)
    result['locks']['all32']=induce(rows)[0]
    result['tape']=[(w,y,list(map(label,y))) for w,y in rows]
    result['calls']=[sum(len(w) for w,y in rows[:i]) for i in (8,16,32)]
    result['time32']=process_time_ns()-timer
    return result

if __name__=='__main__':
    for k in [0,1]:
        p=random.Random(82627+k).sample(range(3),3)
        print(json.dumps(case(k,p),separators=(',',':')),flush=True)
