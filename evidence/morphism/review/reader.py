"""Independent historical dialogue reconstruction. No simulator or screen imports."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import numpy as np

KINDS = ('compound','nested','keep','relabel')


def check(cond,why):
    if not cond:
        raise ValueError(why)


def sha(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def minimal(g,y):
    pairs = {(i,j) for i in range(len(g)) for j in range(len(g)) if i!=j and y[i]==y[j]}
    while pairs:
        left = {(i,j) for i,j in pairs if all(a==b or (a,b) in pairs for a,b in zip(g[i],g[j]))}
        if len(left)==len(pairs):
            return False
        pairs = left
    return True


def same_shape(g,h):
    queue = [(0,0)]
    direct,reverse = {0:0},{0:0}
    for s,t in queue:
        for i,j in zip(g[s],h[t]):
            if i in direct and direct[i]!=j or j in reverse and reverse[j]!=i:
                return False
            if i not in direct:
                direct[i],reverse[j] = j,i
                queue.append((i,j))
    return True


def shortcut(g,h):
    old = [row[:] for row in g]
    for i in range(len(g)):
        for j in range(4):
            for k in range(len(g)):
                old[i][j] = k
                if same_shape(old,h):
                    return True
            old[i][j] = g[i][j]
    return False


def hits(a,y,b,z,n=9):
    # Backward finite-horizon dynamic program on all state pairs.
    count = [[int(u==v) for v in z[:len(b)]] for u in y[:len(a)]]
    for _ in range(n):
        count = [[count[p][q]+count[r][s]+count[t][u]+count[v][w]
                  for q,s,u,w in b] for p,r,t,v in a]
    return count[0][0]


@lru_cache(128)
def source(key):
    pre = 'patchbay-v1/held/'+str(key)
    rng = Random(pre+'/source')
    n,colors = rng.randrange(6,9),rng.randrange(2,4)
    while True:
        y = [i%colors for i in range(n)]
        rng.shuffle(y)
        g = [[(i+1)%n,(i+n-1)%n,rng.randrange(n),rng.randrange(n)] for i in range(n)]
        if minimal(g,y):
            break
    rng = Random(pre+'/interface')
    letters = rng.sample(range(4),4)
    codes = rng.sample(range(4),4)
    names = [0]+rng.sample(range(1,n),n-1)+[n]
    def public(graph,labels):
        return dict(graph=[[names.index(graph[i][j]) for j in letters] for i in names[:len(graph)]],
                    labels=[codes[labels[i]] for i in names[:len(graph)]])
    return pre,g,y,colors,public


def world(key,kind):
    pre,g,y,k,public = source(key)
    base = public(g,y)
    if kind in KINDS[2:]:
        return base,public(g,[(v+int(kind=='relabel'))%k for v in y])
    n = len(g)
    rng = Random(pre+'/change/'+kind)
    for _ in range(1024):
        h = [row[:] for row in g]
        z = y[:]
        s,a = rng.randrange(n),rng.randrange(1,4)
        v = rng.choice([i for i in range(n) if i not in (s,g[s][a])])
        if kind=='compound':
            h[s][a] = v
            t,b = v,rng.randrange(1,4)
            h[t][b] = rng.choice([i for i in range(n) if i!=g[t][b]])
        else:
            t = rng.choice([i for i in range(n) if i!=s])
            b = rng.randrange(1,4)
            h[s][a] = h[t][b] = n
            h.append(g[v][:])
            j = rng.randrange(1,4)
            h[n][j] = rng.choice([i for i in range(n) if y[i]!=y[g[v][j]]])
            z.append(y[v])
        if not minimal(h,z) or same_shape(g,h) or hits(g,y,h,z,6)/4096>.945:
            continue
        for i,j in ((s,a),(t,b)):
            cut = [row[:] for row in h]
            cut[i][j] = g[i][j]
            if hits(h,z,cut,z,6)/4096>.985:
                break
        else:
            if kind!='compound' or not shortcut(g,h):
                return base,public(h,z)
    raise ValueError('historical target')


def archive():
    raw = lzma.decompress(base64.b64decode(Path('morphism/screen.xz.b64').read_bytes()))
    return list(map(json.loads,raw.splitlines())),sha256(raw).hexdigest()


def script_bank(base):
    # Enumerate by destination, taking the product only of legal ways
    # to enter that destination and legal modifications to its row.
    g,y = base['graph'],base['labels']
    n = len(g)
    flat = sum(g,[])
    each = []
    for v,row in enumerate(g):
        first = [j for j,w in enumerate(flat) if j//4!=v and w!=v]
        for clone in (False,True):
            if clone:
                entry = [(a,b) for a in first for b in range(4*n) if a//4!=b//4]
                change = [(4*n+j,k) for j,w in enumerate(row) for k in range(n) if y[w]!=y[k]]
                filler = row+[y[v]]
            else:
                entry = [(a,a) for a in first]
                change = [(4*v+j,k) for j,w in enumerate(row) for k in range(n) if w!=k]
                filler = [0]*4+[4]
            if not entry:
                continue
            rows = np.tile(np.array(flat+filler,dtype=np.uint8),(len(entry)*len(change),1))
            i = np.arange(len(rows))
            a,b = np.repeat(entry,len(change),axis=0).T
            j,k = np.tile(change,(len(entry),1)).T
            rows[i,a] = rows[i,b] = n if clone else v
            rows[i,j] = k
            each.append(rows)
    return np.vstack(each)


def path(g,word):
    s = 0
    out = [s]
    for a in word:
        s = g[s][a]
        out.append(s)
    return out


def observe(g,y,word):
    return [y[s] for s in path(g,word)]


def transcript(fixed,key,target):
    def original(n,count):
        ids = Random(100*(key+5)+n).sample(range(4**n),count)
        return [[(i//4**j)%4 for j in range(n)] for i in ids]
    chosen = [e['w'] for e in fixed['events']]
    check(len(set(map(tuple,chosen)))==len(chosen)==8,'paid count')
    check(all(len(w)==6 and all(type(a) is int and 0<=a<4 for a in w) for w in chosen),'word')
    bill = fixed['bill']
    check(sum(e['j']==-1 for e in fixed['events'])==bill['passive'],'stops')
    stopped = False
    for e in fixed['events']:
        check(-1<=e['j']<24 and 0<=e['generated']<=12,'choice')
        stopped = stopped or e['top']==0
        check(stopped==(e['j']==-1),'stop')
        check((e['other'] is None)==(e['votes']==1),'disagreement')
        if 0<=e['j']<e['generated']:
            check(e['votes']>1,'separation')
    check(bill['letters']==48 and bill['fee']==8 and bill['passive']+bill['active']==8,'fee')
    words = original(5,8)+chosen+original(7,16)
    return [[w,observe(target['graph'],target['labels'],w)] for w in words]


def filter_bank(base,bank,data):
    y = np.array(base['labels'],dtype=np.uint8)
    live = np.arange(len(bank),dtype=np.int32)
    lamp = np.r_[y,np.uint8(4)]
    steps = 0
    for w,labels in data:
        if labels[0]!=y[0]:
            return bank[:0],steps
        pos = np.zeros(len(live),dtype=np.uint8)
        for letter,expected in zip(w,labels[1:],strict=True):
            steps += len(live)
            pos = bank[live,4*pos+letter]
            out = lamp[pos]
            copy = out==4
            if copy.any():
                out[copy] = bank[live[copy],-1]
            keep = out==expected
            if not keep.all():
                live,pos = live[keep],pos[keep]
            if not len(live):
                return bank[:0],steps
    return bank[live],steps


def refit(g,data):
    counts = [[0]*4 for _ in g]
    for w,labels in data:
        for state,y in zip(path(g,w),labels,strict=True):
            counts[state][y] += 1
    return [c.index(max(c)) for c in counts]


def matches(g,head,data):
    return all(observe(g,head,w)==labels for w,labels in data)


def split(g,head,h,other,prefix=()):
    start = (path(g,prefix)[-1],path(h,prefix)[-1])
    frontier = {start:[]}
    seen = set()
    while frontier:
        later = {}
        for (a,b),w in frontier.items():
            if head[a]!=other[b]:
                return w
            seen.add((a,b))
            for j in range(4):
                pair = g[a][j],h[b][j]
                if pair not in seen and pair not in frontier:
                    later.setdefault(pair,w+[j])
        frontier = later
    return None


def grade(g,data,target):
    check(all(len(row)==4 and all(0<=x<len(g) for x in row) for row in g),'graph')
    head = refit(g,data)
    h,other = target['graph'],target['labels']
    shortest = split(g,head,h,other)
    q = hits(g,head,h,other)/(4**9)
    out = dict(q=q,exact=shortest is None,shortest=shortest,head=head)
    if shortest is not None:
        out['observed_fit'] = matches(g,head,data)
    return out


@lru_cache(None)
def design():
    rng = Random(41673091)
    return np.array([[rng.randrange(4) for _ in range(9)] for _ in range(256)],dtype=np.uint8)


def rank(base,bank,data,initial):
    n = len(base['graph'])
    ordered = sorted({bytes(q[:-1]) for q in bank})
    keep = matches(base['graph'],refit(base['graph'],data),data)
    if keep:
        ordered.insert(0,bytes(sum(base['graph'],[])+[0]*4))
    check(ordered,'survivors')
    codes = b''.join(ordered)
    matrix = np.frombuffer(codes,dtype=np.uint8).reshape(len(ordered),4*n+4)
    active = np.arange(len(ordered))
    head = np.full((len(active),n+1),4,dtype=np.uint8)
    # Every kept graph is consistent, so the fitted majority is exactly
    # its observed lamp where available. Zero is the default otherwise.
    for w,y in data:
        state = np.zeros(len(active),dtype=np.uint8)
        for j,v in enumerate(y):
            if j:
                state = matrix[active,4*state+w[j-1]]
            prior = head[active,state]
            check(((prior==4)|(prior==v)).all(),'conflict')
            head[active,state] = v
    unseen = head==4
    head[unseen] = 0
    pred = np.empty((len(active),256),dtype=np.uint8)
    for start in range(0,len(active),256):
        rows = active[start:start+256,None]
        state = np.zeros((len(rows),256),np.uint8)
        for col in design().T:
            state = matrix[rows,4*state+col]
        pred[start:start+len(rows)] = head[rows,state]
    counts = np.stack([(pred==i).sum(0) for i in range(4)])
    scores = counts[pred,np.arange(256)].sum(1)
    best = int(scores.argmax())
    chosen = 0 if keep else best
    size = np.where((matrix==n).any(1),n+1,n)
    def graph(i):
        return matrix[i].reshape(-1,4)[:size[i]].tolist()
    bill = dict(scripts=initial,consistent=len(bank),survivors=len(active),base=keep,
                short=int((size==n).sum()),index=chosen,best=best,zeros=int(unseen[chosen,:size[chosen]].sum()),
                bank=sha256(codes).hexdigest(),votes=int(scores[chosen]),
                ranking_steps=len(active)*(sum(len(w) for w,y in data)+9*256))
    return dict(main=graph(chosen),vote=graph(best),first=graph(0)),bill,set(ordered)


def files():
    original = {}
    for i,k in product(range(8),KINDS):
        records = list(map(json.loads,Path(f'dialogue_{i}_{k}.jsonl').read_bytes().splitlines()))
        check(len(records)==16,'historical allocation')
        for j,record in enumerate(records):
            key = 862000+100*i+j
            check((record['key'],record['kind'])==(key,k),'historical unit')
            original[key,k] = record
    rows,digest = archive()
    check([(q['key'],q['kind']) for q in rows]==list(original),'membership')
    return original,{(q['key'],q['kind']):q for q in rows},digest


def inspect(source,row,base,bank,target):
    check(row['source']==sha(source),'historical source')
    fixed = source['fixed']
    data = transcript(fixed,row['key'],target)
    check(row['paid']==sha(data),'observations')
    graphs = dict(start=base['graph'],reference=target['graph'],historical=fixed['g'])
    steps = 0
    initial = len(bank)
    all_scripts = bank
    for n in (16,32):
        key = str(n)
        bank,cost = filter_bank(base,bank,data[n-16:n])
        steps += cost
        if n==32:
            full,single_pass = filter_bank(base,all_scripts,data)
            check(single_pass==steps and np.array_equal(full,bank),'restart')
        selected,bill,graphs_kept = rank(base,bank,data[:n],initial)
        if row['kind'] in KINDS[:2]:
            full_target = bytes(sum(target['graph'],[])+([target['labels'][-1]]
                      if row['kind']=='nested' else [0]*4+[4]))
            check(full_target in set(map(bytes,bank)),'target script')
        if n==32:
            graphs['historical32'] = fixed['checks']['revised']['g']
        graphs.update({name+('32' if n==32 else ''):g for name,g in selected.items()})
        raw = bytes(sum(target['graph'],[])).ljust(4*(len(base['graph'])+1),b'\0')
        check(raw in graphs_kept,'target coverage')
        bill.update(filter_steps=steps,covered=True)
        logged = {k:v for k,v in row['stats'][key].items() if k!='cpu'}
        check(logged==bill,'bank or costs')
        grades = {name:grade(g,data[:n],target) for name,g in graphs.items()}
        check(grades==row['caps'][key],f'grade or witness {key}')
        old = fixed['start' if n==16 else 'late']
        check(old==[grades['historical'][s] for s in ('q','exact')],'historical score')
        if n==32:
            check(fixed['checks']['revised']['q']==[grades['historical32'][s] for s in
                    ('q','exact')],'historical refit')
    check(graphs==row['graphs'],'selections')


def summarize(sub):
    output = {}
    for n in ('16','32'):
        scores = [r['caps'][n] for r in sub]
        stats = [r['stats'][n] for r in sub]
        names = scores[0].keys()
        total = {k:[sum(round(v[k]['q']*4**9) for v in scores),sum(v[k]['exact'] for v in scores)]
                 for k in names}
        output[n] = dict(grades=total,multiple=sum(s['survivors']>1 for s in stats),
            max_survivors=max(s['survivors'] for s in stats),
            max_work=max(s['filter_steps']+s['ranking_steps'] for s in stats),
            over10m=sum(s['filter_steps']+s['ranking_steps']>10**7 for s in stats),
            reference_unseen=[r['key'] for r in sub if not r['caps'][n]['reference']['exact']])
    return output


def verify():
    original,records,digest = files()
    for key in sorted({k for k,_ in records}):
        bank = script_bank(world(key,'keep')[0])
        for k in KINDS:
            base,target = world(key,k)
            inspect(original[key,k],records[key,k],base,bank,target)
    return dict(screen_sha=digest,commands=200*len(records),by_kind={k:summarize(
        [r for (j,b),r in records.items() if b==k]) for k in KINDS})


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
