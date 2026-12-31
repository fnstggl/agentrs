"""Held and paid stream replay, paired prefixes, work and comparison incidence."""
from collections import Counter
import math
from random import Random

if __package__:
    from . import pilot_source as s
else:
    import pilot_source as s

BUYERS = ('blind','climb','triples','rival')
check = s.check


def eligible(c, cap):
    return c['cpu']<=cap and c['kib']<=512*1024


def timing(seq):
    rows = list(seq)
    for c in rows:
        check(all(type(c[k]) in (float,int) and math.isfinite(c[k]) and c[k]>=0
                  for k in ('cpu','wall')) and type(c['kib']) is int and c['kib']>0, 'meter')
    return dict(cpu=math.fsum(t['cpu'] for t in rows), wall=math.fsum(t['wall'] for t in rows),
                peak_cpu=max(t['cpu'] for t in rows), peak_kib=max(t['kib'] for t in rows))


def tariff(n):
    return dict(actions=11*n,tokens=9*n,fields=9*n,resets=n,requests=n,replies=8*n)


class Incidence:
    """Measure comparisons encountered along the true path, ignoring idle and ties."""
    def __init__(self,appeal,ranks):
        self.appeal = appeal
        self.wins = s.tournament(ranks)
        self.leader, self.previous, self.pivots = set(),set(),set()
        self.seen = Counter()

    def __call__(self,high,old,c,hit,appealed):
        self.seen['accepted'] += int(hit or appealed)
        self.seen['appealed'] += int(appealed)
        self.seen['ties'] += int(c==high)
        if c==high or c==0:
            return
        prim = min(high,c),max(high,c)
        sec = min(old,c),max(old,c)
        alt = bool(self.wins[c] & (1<<old))
        if high!=0:
            self.leader.add(prim)
            if not self.appeal or old==high or not alt:
                self.pivots.add(prim)
        if self.appeal and old not in (0,c):
            self.previous.add(sec)
            if not hit or old==high:
                self.pivots.add(sec)

    def counts(self):
        return {**self.seen, 'leader_pairs':len(self.leader), 'prior_pairs':len(self.previous),
                'union_pairs':len(self.leader|self.previous),'pivotal_pairs':len(self.pivots)}


def held(root):
    targets = s.read(root,'goals')
    counters = {k:Counter() for k in s.CASES}
    splits = []
    for g in s.GROUPS:
        x = s.goals(g)
        twins = []
        for k in s.CASES:
            sample = targets[g,k]
            s.same(sample['x'],x,'fresh orders')
            p = s.prices(g,k,x)
            s.same(sample['p'],[list(p[i:i+24]) for i in range(0,3072,24)],'target probabilities')
            state = s.world(g,k)[:2]
            inc = Incidence(*state)
            signals = s.signals(x,*state,inc)
            counters[k].update(inc.counts())
            if k in s.CASES[-2:]:
                twins.append(signals)
        splits.append([sum(l!=r for l,r in zip(*[z[i:i+1536] for z in twins])) for i in (0,1536)])
    return targets,dict(archive=s.digest(list(targets.values())),incidence=counters,
                         different=splits,cost=timing(t['cost'] for t in targets.values()))


def verify(t):
    g,k = t['g'],t['k']
    x,y = t['x'],t['y']
    check(len(x)==32 and x[:2]==s.OPEN,'paid history')
    s.word_format(x,9)
    s.same(y,s.noisy(g,k,x),'paid displays')
    s.same(t['prices'],{str(n):tariff(n) for n in s.CLOCKS},'purchases')
    check(t['sha']==s.digest([x,y]),'ordered prefix lock')
    allow,order,levels = s.world(g,k)
    inc = Incidence(allow,order)
    by_cap = {}
    for i,n in ((0,16),(16,32)):
        s.signals(x[i:n],allow,order,inc)
        by_cap[str(n)] = inc.counts()
    z = s.signals(x,allow,order)
    check(z[:16]==bytes(8)+bytes([1])+bytes(7),'opening signals')
    noise = sum(a^b^int(levels[0]>levels[1]) for a,b in zip(z,s.flatten(y)))
    return by_cap,z,noise


def first(x,y):
    t = next((i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v), None)
    return None if t is None else [1+t//8,1+t%8]


def measurements(root, buyer, policy):
    tapes = s.read(root,'tapes-'+buyer)
    whole = {k:Counter() for k in s.CASES}
    incidence = {k:{str(n):Counter() for n in s.CLOCKS} for k in s.CASES}
    truth, decisions = {},{}
    paid = {str(n):Counter() for n in s.CLOCKS}
    record = []
    for (g,k),tape in tapes.items():
        x,y = tape['x'],tape['y']
        block,clean,flips = verify(tape)
        policy(buyer,tape,decisions)
        whole[k].update(noise=flips,repeats=len(x)-len(set(map(tuple,x))))
        truth[g,k] = clean
        for n in block:
            incidence[k][n].update(block[n])
            paid[n].update(tape['prices'][n])
        record.append(block)
    splits = []
    for g in s.GROUPS:
        keys = [(g,name) for name in s.CASES[-2:]]
        before = first(*(truth[key] for key in keys))
        visible = first(*(s.flatten(tapes[key]['y']) for key in keys))
        stop = visible[0] if visible is not None else 32
        a,b = [tapes[key]['x'][:stop] for key in keys]
        check(a==b,'distinguished twins before evidence')
        if visible is not None:
            check(before is not None and before<=visible and visible[0]>2,'first useful difference')
        splits.append(dict(g=g,clean=before,displayed=visible))
    return tapes,dict(sha=s.digest(list(tapes.values())),prices=paid,measurements=whole,
                      incidence=incidence,incidence_sha=s.digest(record),first=splits,
                      distinct_histories=len(decisions),
                      failures=sum(not eligible(t['cost'],10) for t in tapes.values()),
                      costs=timing(t['cost'] for t in tapes.values()))


def votes(tape,n):
    changes = Counter()
    observations = Counter()
    x,y = tape['x'],tape['y']
    flip = sum(a!=b for a,b in zip(s.flatten(y[:2]),[0]*8+[1]+[0]*7))>8
    for w,bits in zip(x[:n],y[:n],strict=True):
        for role,b in zip(w[1:],bits,strict=True):
            if role!=0:
                observations[role] += 1
                changes[role] += 1 if b!=flip else -1
    return observations,changes


def score(tape,n):
    from fractions import Fraction
    hits,net = votes(tape,n)
    # Ordering by posterior vote equals ordering by centered signed margin.
    ratio = {i:Fraction(net[i],2+hits[i]) for i in range(1,25)}
    order = sorted(ratio,key=ratio.get)
    return [[0]+[order.index(i)+1 for i in range(1,25)]]


def plan(name,tape):
    r = Random(382601+BUYERS.index(name))
    x = list(s.OPEN)
    for n in range(2,32):
        if name=='blind':
            w = [1+r.randrange(24) for _ in range(9)]
        elif name=='triples':
            w = s.sample(r,3)*3
        else:
            check(name=='climb','buyer name')
            if n<=3:
                i,j = s.sample(r,2)
                w = [i,0,j,0]*2+[i]
            else:
                scores = votes(tape,n)[1]
                w = sorted(s.sample(r,9),key=scores.__getitem__)
        x.append(w)
    return x


def policy(name,tape,decisions):
    x,y = tape['x'],tape['y']
    if name!='rival':
        s.same(x,plan(name,tape),'query design')
    check(len(tape['log'])==30,'decision count')
    for n,r in enumerate(tape['log'],start=2):
        work = r['work']
        h = s.digest([x[:n],y[:n],x[n],work])
        check(r['before']==h,'prefix commitment')
        prior = s.digest([x[:n],y[:n]])
        check(decisions.setdefault(prior,h)==h,'deterministic prefix')
        if name=='climb' and n>=4:
            counts = votes(tape,n)[1]
            s.same(work,dict(scores=[counts[i] for i in s.ROLES]),'climb priorities')
        elif name!='rival':
            check(work=={},'fixed order work')
        else:
            s.same(work['word'],x[n],'rival recommendation')


def baseline(tape,arms):
    check(set(arms)=={'start','oracle','score','score-cold'},'base variants')
    allow,ranks,_ = s.world(tape['g'],tape['k'])
    natural,oracle = arms['start'],arms['oracle']
    s.same([natural[k] for k in ('appeal','ranks','work')],[False,[s.ROLES],{}],'start')
    s.same([oracle[k] for k in ('appeal','ranks','work')],
           [allow,ranks,dict(privileged=True)],'privileged deployment')
    for tag,n in [('score',16),('score-cold',32)]:
        played = s.flatten(w[1:] for w in tape['x'][:n])
        replies = s.flatten(tape['y'][:n])
        sign = int(sum(replies[:16])+1-2*replies[8]>8)
        win = Counter(v for v,u in zip(played,replies) if u!=sign)
        details = dict(flip=sign,plays=[played.count(i) for i in s.ROLES],
                       wins=[win[i] for i in s.ROLES])
        s.same([arms[tag][k] for k in ('appeal','ranks','work')],
               [False,score(tape,n),details],'score and count')
