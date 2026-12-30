"""External-to-JS reproduction of references and grading. Not independent signoff."""
from collections import deque
from pathlib import Path
import itertools, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lab"))
from graph import Program


def check(ok):
    if not ok:
        raise ValueError("inconsistent record")


def draw(seed):
    def sample(n):
        nonlocal seed
        seed = (1664525 * seed + 1013904223) % 2**32
        return seed * n // 2**32
    return sample


def tape(seed, n=32, width=12):
    r = draw(seed)
    out = {}
    while len(out)<n:
        out["".join(str(r(6)) for _ in range(width))] = None
    return list(out)


def shuffle(r):
    a = list(range(6))
    for i in reversed(range(1,6)):
        j = r(i+1)
        a[i], a[j] = a[j], a[i]
    return a


def source(i):
    r = draw(813411+59107*i)
    ops = {}
    while len(ops)<6:
        ops[tuple(r(3) for _ in range(3))] = True
    return list(ops)


def canonical(a):
    return min('/'.join(sorted(''.join(str(p.index(op[j])) for j in p)
                               for op in a)) for p in [[0,1,2],[0,2,1]])


def same_donor(i, n, g):
    ops = source(i)
    r = draw(6047*i+419*n)
    perm = shuffle(r)
    noise = [(r(2),r(2)) for _ in range(6)]
    emit = [[r(2) for x in range(6)] for _ in range(6)]
    queue = deque([(0,0,0)])
    seen = set()
    while queue:
        s,z,c = queue.popleft()
        if (s,z,c) in seen:
            continue
        seen.add((s,z,c))
        for x in range(6):
            if g['emit'][6*c+x] != emit[2*s+z][x]:
                return False
            queue.append((ops[perm[x]][s], noise[x][z], g['dest'][6*c+x]))
    return True


def donors(t):
    i = t['id']
    truth = canonical(source(i))
    check(t['truth']==truth)
    proof = []
    for key, field in [('active','bank'), ('passive','reference')]:
        a,b = t[key]
        chosen = {q[0] for q in a['learned']} & {q[0] for q in b['learned']}
        check(sorted(chosen)==t[field])
        evidence = []
        for n,d in enumerate(t[key],1):
            check(len(d['log'])==len(t['active'][n-1]['log'])<=24)
            g = d['g']
            if g:
                # Recertify every reported partition against the acquired graph.
                for _,part in d['learned']:
                    links = {}
                    for j,s in enumerate(part):
                        for x in range(6):
                            y=part[g['dest'][j*6+x]]
                            check(links.setdefault((s,x),y)==y)
                evidence.append(same_donor(i,n,g))
            else:
                evidence.append(None)
        proof.append([truth in chosen,evidence,sum(len(z['log']) for z in t[key])])
    return [i,proof]


def world(i,kind):
    ops = source(i)
    r = draw(15671*i+19)
    wiring = [shuffle(r) for _ in range(3)]
    table = [r(2) for _ in range(27)]
    n = {'two':2,'three':3}.get(kind,1)
    init = (0,)*n
    def step(state,x):
        ns = tuple(ops[wiring[j][x]][u] for j,u in enumerate(state))
        cell = sum(a*3**p for p,a in enumerate(reversed(ns)))
        return ns,table[cell] ^ int(kind=='relabel')
    def f(w):
        state=init
        out=''
        for x in map(int,w):
            state,bit=step(state,x)
            out+=str(bit)
        return out
    return init,step,f


def exact(i,kind,raw,head):
    start,step,_ = world(i,kind)
    m=Program.load(raw)
    seen=set()
    q=deque([(start,m.initial,'')])
    while q:
        a,b,path=q.popleft()
        if (a,b) in seen:
            continue
        seen.add((a,b))
        for x in range(6):
            p,j=step(a,x)
            s,k=m.step(b,x)
            if head[k]!=j:
                return path+str(x)
            q.append((p,s,path+str(x)))
    return None


def score(task):
    i,kind,name,n,raw,data,qs,truth=task
    if raw is None:
        return [i,kind,name,n,None]
    payload=json.dumps([raw,data[:n],qs])
    p=subprocess.run([sys.executable,'-I','-B',str(HERE.parent/'latent_lab'/'verify.py'),'--deploy'],
                     text=True,input=payload,capture_output=True,check=True)
    head,preds=json.loads(p.stdout)
    check(len(preds)==128 and all(len(w)==24 for w in preds))
    whole=sum(w==y for w,y in zip(preds,truth))
    bits=sum(x==y for x,y in zip(''.join(preds),''.join(truth)))
    witness=exact(i,kind,raw,head)
    return [i,kind,name,n,[whole,bits,head,witness]]


def collect(records):
    pairs=set()
    for r in records:
        i,k=r['id'],r['kind']
        check((i,k) not in pairs)
        pairs.add((i,k))
        _,_,f=world(i,k)
        words=tape(90001*i+3127)
        qs=tape(47917*i+701,128,24)
        truth=list(map(f,qs))
        data=r['data']
        expected=words[:8]+[x['w'] for x in r['live']['log']]+words[16:]
        check(len(set(expected))==len(expected)==32)
        check(data==[[w,f(w)] for w in expected])
        check(r['passive']==[[w,f(w)] for w in words[8:16]])
        check([x['y'] for x in r['live']['log']]==[y for _,y in data[8:16]])
        check(r['raw']['live']==r['raw'].get('restore'))
        for n in [16,32]:
            for name in ['live','eight','cut','sham','restore','cold','reverse','passive','flat','wrongOnly','guardedWrong','single','all']:
                if name=='all' and n==16:
                    continue
                rows=data if name!='passive' else data[:8]+r['passive']+data[16:]
                yield i,k,name,n,r['raw'].get(name),rows,qs,truth
    check(pairs==set(itertools.product(range(101,109),['two','three','keep','relabel'])))


def main(path):
    records=list(map(json.loads,open(path)))
    check(len(records)==40)
    for r in records[:8]:
        print(json.dumps(donors(r['training'])), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(score,collect(records[8:])):
            print(json.dumps(result),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
