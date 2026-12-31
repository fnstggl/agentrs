"""A receiver collision bound from signed tapes and independent goal labels."""
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import lzma
from pathlib import Path
from random import Random
import sys


KINDS = ('keep','invert','route','latch','recheck')
SHAPES = [('12342','0013'), ('123242','0013'),
          ('41232434','0012'), ('1234253642','000143')]


def require(v):
    if not v:
        raise ValueError('receiver premise mismatch')


def digest(x):
    if not isinstance(x, bytes):
        x = json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False).encode()
    return sha256(x).hexdigest()


def archive(home):
    index = json.loads((home/'manifest.json').read_bytes())
    parts = []
    for j,h in enumerate(index['pieces']):
        p = (home/f'{j}.xz.b64').read_bytes()
        require(digest(p)==h)
        parts.append(b64decode(p))
    data = lzma.decompress(b''.join(parts))
    require(len(data)==index['size'] and digest(data)==index['sha'])
    records = json.loads(data)
    require(len(records)==index['files']==486)
    return records,index['sha']


def goals(g):
    r = Random(18296350+g)
    for order,parents in SHAPES:
        for _ in range(64):
            tokens = [64*(7*i+int(parent))+2*r.randrange(32)+r.randrange(2)
                      for i,parent in enumerate(parents,1)]
            yield tuple(tokens[int(t)-1] for t in order)


def policy(g):
    r = Random(18196350+g)
    def table():
        ix = r.sample(range(8),6)
        signs = [r.randrange(2) for i in ix]
        yes = set()
        for p,q in product(range(32),repeat=2):
            b = [(p^q)&16==0,(p^q)&8==0]+[bool(m&k) for k in (4,2,1) for m in (p,q)]
            hits = [b[i]==v for i,v in zip(ix,signs)]
            if any(hits[j] and hits[j+1] for j in (0,2,4)):
                yes.add((p,q))
        require(len(yes)==592)
        return yes
    return table(),table(),r.randrange(2)


def raw(mode, a, d, word):
    # State code 0 unseen, 1 live pending, 2 dead, 3 committed.
    state = [3]+[0]*6
    cur = meta = bit = 0
    repeated = {}
    for token in word:
        key,v = divmod(token,64)
        i,parent = divmod(key,7)
        m,val = divmod(v,2)
        require(type(token)==int and 0<=parent<i<=6 and
                repeated.setdefault(i,token)==token)
        if state[parent]!=3 or state[i]>=2:
            continue
        if parent!=cur:
            if mode in KINDS[:3]:
                state[i]=2
                continue
            allow = (meta,m) in a
            retain = (meta,m) in d
            prior = state[i]==1
            if prior and mode=='recheck' and not retain:
                state[i]=2
                continue
            if not allow:
                state[i]=1 if prior or retain else 2
                continue
        state[i] = 3
        cur,meta,bit = i,m,val
    return bit ^ int(mode=='route' and not meta&2 and cur>0)


def lower(rows):
    """Ignore head feasibility and minimize misses on shared goal inputs."""
    by_word = defaultdict(list)
    for i,(words,labels) in enumerate(rows):
        require(len(words)==len(labels))
        for w,y in zip(words,labels):
            by_word[w].append((i,y))
    def loss(sign):
        n = 0
        for terms in by_word.values():
            v = sum(y^sign[i] for i,y in terms)
            n += min(v,len(terms)-v)
        return n
    usual = loss((0,)*len(rows))
    if not usual:
        return 0
    # Simultaneous reversal of every sign does not change loss.
    return min(loss((0,)+s) for s in product((0,1),repeat=len(rows)-1))


def class_bounds(cases, lock):
    groups = defaultdict(list)
    for c in cases.values():
        groups[c['x'][:lock],c['y'][:lock]].append(c)
    result = Counter(classes=len(groups),lower=0,oracle=0,paired=0,
                     max_paid_misses=0,sign_changes=0)
    for same in groups.values():
        ref = same[0]
        require(all(c['locks'][str(lock)]==ref['locks'][str(lock)] for c in same))
        require(all(c['before'][:lock]==ref['before'][:lock] for c in same))
        bound = lower([(c['goals'],c['labels']) for c in same])
        result['lower'] += bound
        if bound:
            require(len(same)==2 and {c['kind'] for c in same}==set(KINDS[3:]))
            result['paired'] += 1
        # Hindsight feasibility only. Use one actual policy for the entire
        # class, even where another member's later tape becomes different.
        m,a,d = ref['kind'],ref['a'],ref['d']
        for n in sorted({lock,32}):
            total = 0
            for c in same:
                cost = sum(raw(m,a,d,w)!=y for w,y in zip(c['x'][:n],c['y']))
                flip = int(cost*2>n)
                result['sign_changes'] += int(flip!=ref['sign'])
                result['max_paid_misses'] = max(result['max_paid_misses'],min(cost,n-cost))
                total += sum((raw(m,a,d,w)^flip)!=v
                             for w,v in zip(c['goals'],c['labels']))
            require(total==bound)
        result['oracle'] += total
    return dict(result)


def panel(data,buyer,all_goals,all_rules):
    cases = {}
    for g,k in product(range(16),KINDS):
        def record(stage):
            return data[f'{stage}/{buyer}/{g}-{k}.json'][0]
        bought = record('buy')
        t = bought['tape']
        require(len(t['x'])==len(t['y'])==len(t['events'])==32)
        x,y = tuple(map(tuple,t['x'])), tuple(t['y'])
        require(x[:2]==((453,),(449,)) and all(1<=len(w)<=4 for w in x))
        a,d,f = all_rules[g]
        sign = f if k in KINDS[2:] else int(k=='invert')
        require(all(type(b)==int and b==(raw(k,a,d,w)^sign) for w,b in zip(x,y)))
        for j,e in enumerate(t['events']):
            require(e['before']==digest([x[:j],y[:j],x[j],e['stats']]))
        words = all_goals[g]
        labels = tuple(raw(k,a,d,w)^sign for w in words)
        for n in (16,32):
            require(bought['locks'][str(n)]['prefix']==digest([x[:n],y[:n]]))
            final = record(n)
            require(final['lock']==digest(bought['locks']) and final['truth']==digest(labels))
        cases[g,k] = dict(kind=k,sign=sign,a=a,d=d,x=x,y=y,goals=words,labels=labels,
                          locks=bought['locks'],before=tuple(e['before'] for e in t['events']))
    columns = []
    by_time = {16:[0]*4,32:[0]*4}
    largest_change = 0
    for g in range(16):
        left,right = (cases[g,k] for k in KINDS[3:])
        delta = [u!=v for u,v in zip(left['labels'],right['labels'])]
        first = None
        for i in range(32):
            require(left['x'][i]==right['x'][i])
            if left['y'][i]!=right['y'][i]:
                first=i+1
                break
        require(sum(delta)<=128)
        for n in by_time:
            if first is None or first>n:
                for j in range(4):
                    by_time[n][j] += sum(delta[j*64:j*64+64])
        if first is None or first>16:
            for case,other in ((left,right),(right,left)):
                errors = sum((raw(case['kind'],case['a'],case['d'],w)^case['sign'])!=v
                             for w,v in zip(other['x'],other['y']))
                largest_change=max(largest_change,errors)
        columns.append([sum(delta),first])
    require(largest_change<16)
    result = dict(twins=columns,by_template=by_time,max_cross_errors=largest_change)
    for n in by_time:
        stats = class_bounds(cases,n)
        require(stats['lower']==sum(by_time[n]) and not stats['sign_changes'])
        # Can assign an entire pair's errors to either structural law by
        # selecting one of its two true graphs. Compute best such split.
        reachable = {0}
        for diff,first in columns:
            if first is None or first>n:
                reachable|={v+diff for v in reachable}
        stats['minimax'] = min(max(v,stats['lower']-v) for v in reachable)
        require(stats['minimax']==(stats['lower']+1)//2)
        result[str(n)]=stats
    return result


def run(home):
    data,tag = archive(Path(home))
    gs = [list(goals(g)) for g in range(16)]
    rs = [policy(g) for g in range(16)]
    # Number of raw forks that would distinguish the paired policies.
    witnesses = [sum(sum((p,q) in d-a for p in range(32)) *
                     sum((s,q) in a-d for s in range(32)) for q in range(32))
                 for a,d,_ in rs]
    require(all(witnesses))
    return dict(archive=tag,distinguishing_forks=witnesses,
                **{b:panel(data,b,gs,rs) for b in ('entropy','fixed')})


if __name__=='__main__':
    result = run(sys.argv[1] if len(sys.argv)>1 else 'receiver/records')
    print(json.dumps(result,sort_keys=True,separators=(',',':')))
