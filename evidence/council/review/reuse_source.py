"""Recover arbitration recipient data, messages and order commitments."""
from collections import Counter
from functools import lru_cache
import gzip
import itertools
import json
from pathlib import Path
from random import Random

from council.review import pilot_source as s, pilot_orders as o, pilot_forecast as p
from council.review import synth_grade as executor
from joints.review.integer_read import Interpreter

check = s.check
KEYS = tuple(itertools.product(range(376500,376508),s.CASES))
DONORS = dict(both=('smoothfit','smoothgrade','live'),
              original=('ballots','evaluated','live'),
              challenge=('strong','competition','challenge'))


def read(root,name):
    raw = gzip.decompress((Path(root)/(name+'.json.gz')).read_bytes())
    rows = json.loads(raw)
    check(s.canonical(rows)==raw and [(r['g'],r['k']) for r in rows]==list(KEYS),'recipient order')
    return dict(zip(KEYS,rows))


def rank_bytes(v):
    return bytes(a for row in s.ranks(v) for a in row[1:])


def recover(raw):
    graph = Interpreter(raw)
    table = {}
    for name,args in graph.instructions:
        if name!='gather' or graph.instructions[args[0]][0]!='input':
            continue
        item = args[1].tolist()
        check(len(item)==26 and item[-1] not in table,'input tables')
        table[item[-1]] = item[:-1]
    check(set(table)==set(range(len(table))),'contiguous voters')
    return s.ranks([table[i] for i in range(len(table))])


def source(model):
    v = recover(model['raw'])
    s.same(v,model['ranks'],'input voter tables')
    executor.topology(model['raw'],model['appeal'],v,'intact')
    return v


def treatments(g,v):
    r = Random(395020+g)
    swap = (0,2,1,*range(3,25))
    reverse = [(0,*(25-u for u in row[1:])) for row in v]
    near = [tuple(row[j] for j in swap) for row in v]
    random = [(0,*s.sample(r,24)) for _ in v]
    return {k:s.ranks(t) for k,t in [('intact',v),('reverse',reverse),
                                        ('near',near),('random',random)]}


def messages(root):
    rows = s.read(root,'packets')
    tapes = s.read(root,'tapes-rival')
    send = {key:{} for key in s.KEYS}
    bills = {}
    for donor,(fit,grade,arm) in DONORS.items():
        models,judged = (s.read(root,tag+'-rival') for tag in (fit,grade))
        meters = {k:[] for k in ('donor','fee','generate')}
        counts = Counter()
        wrong = []
        for key,row in rows.items():
            g,k = key
            check(set(row['items'])==set(DONORS),'donor coverage')
            packet = row['items'][donor]
            model = models[key]['arms'][arm]
            tape = tapes[key]
            check(s.digest([tape['x'],tape['y']])==tape['sha']==models[key]['sha']==judged[key]['sha'],
                  'donor lock')
            check(packet['artifact']==judged[key]['arms'][arm]['16']['artifact']==
                  s.digest(model['raw'].encode()),'graded 16 bytes')
            v = source(model)
            check(packet['bytes']==len(rank_bytes(v)),'size')
            s.same(model['cost'],packet['donor'],'prior fit meter')
            for meter in meters:
                meters[meter].append(packet[meter])
            choices = treatments(g,v)
            s.same(packet['messages'],{a:rank_bytes(w).hex() for a,w in choices.items()},'payloads')
            send[key][donor] = choices
            counts['bytes'] += packet['bytes']
            counts['triples'] += int(len(v)==3)
            for a,t in choices.items():
                difference = s.differences((False,v),(False,t))[0]
                counts[a+'_changes'] += difference
                if a=='near':
                    check(1<=difference<=45 and difference%2==1,'near change')
                    wrong.append(difference)
                if a=='reverse':
                    check(difference==276,'reverse')
        bills[donor] = dict(counts=counts,range_near=[min(wrong),max(wrong)],
            costs={k:o.timing(v) for k,v in meters.items()})
    return send,rows,dict(archive=s.digest(list(rows.values())),stage=bills)


@lru_cache(None)
def binding(g):
    r = Random(g)
    while True:
        forward = (0,*s.sample(r,24))
        if all(j!=value for j,value in enumerate(forward) if j):
            return forward


def physical(g,ranks):
    mapping = binding(g)
    rows = []
    for rank in ranks:
        row = [0]*25
        for i,j in enumerate(mapping):
            row[j] = rank[i]
        rows.append(row)
    return s.ranks(rows)


def logical(g,x):
    reverse = {b:a for a,b in enumerate(binding(g))}
    return [[reverse[t] for t in w] for w in x]


def receiver(g,k):
    a,v,levels = s.world(g-1000,k)
    cycle = {3:92,8:85,15:97,97:8,92:15,85:3}
    return a^(k in ('Leader','Appeal')),physical(g,v),tuple(cycle[z] for z in levels)


def displayed(g,k,x):
    a,v,pair = receiver(g,k)
    z = s.signals(x,a,v)
    prior = s.world(g-1000,k)[1]
    check(z==s.signals(logical(g,x),a,prior),'logical physical equivalence')
    return [pair[v] for v in z]


def goals(root):
    rows = read(root,'rec-goals')
    for (g,k),item in rows.items():
        x = s.goals(g)
        s.same(item['x'],x,'held inputs')
        p = displayed(g,k,x)
        s.same(item['p'],[p[i:i+24] for i in range(0,len(p),24)],'recipient percentages')
    return rows,dict(sha=s.digest(list(rows.values())),cost=o.timing(r['cost'] for r in rows.values()))


def fixed():
    r = Random(383615)
    return s.OPEN+[[1,0,2,0,1,0,2,0,1]]+[s.sample(r,9) for _ in range(3)]


def purchases(root,tag):
    items = read(root,'rec-'+tag)
    seen,errors,totals = {},Counter(),Counter()
    for (g,k),row in items.items():
        x,y = row['x'],row['y']
        s.same(row['p'],binding(g),'physical labels')
        s.word_format(x,9)
        check(len(x)==len(y)==len(row['probes'])==6 and x[:2]==s.OPEN,'purchases')
        s.same(row['prices'],o.tariff(6),'tariff')
        check(row['sha']==s.digest([row['p'],x,y]),'history hash')
        rr = Random(g+100000)
        bits = []
        for price in displayed(g,k,x):
            a,b = rr.random().as_integer_ratio()
            bits.append(int(100*a<b*price))
        s.same(y,[bits[i:i+8] for i in range(0,48,8)],'draws')
        if tag=='fixed':
            s.same(x,fixed(),'predetermined orders')
        w = logical(g,x)
        for n,line in enumerate(row['probes']):
            info = line['work']
            check(s.digest([x[:n],y[:n],x[n],info])==line['before'],'pre-reply commitment')
            if tag=='active' and n>=2:
                s.same(info['word'],w[n],'rebound action')
                check(info['queries']==n,'order budget')
                key = s.digest([w[:n],y[:n]])
                check(seen.setdefault(key,s.digest(info))==s.digest(info),'shared prefix')
                replies = s.flatten(y[:n])
                p.chooser(w[:n],replies,info,errors)
                p.totals(info,True)
                p.forecast(w[:n],replies,info,errors)
                totals.update(orders=1,forecasts=8,menu=info['menus'])
            else:
                check(info=={},'fixed action')
        totals.update(row['prices'])
    return items,dict(errors=errors,totals=totals,distinct_prefixes=len(seen),
                      archive=s.digest(list(items.values())),cost=o.timing(t['cost'] for t in items.values()))
