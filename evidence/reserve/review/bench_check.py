"""Reservation program readback, exact equivalence, fresh heads and endpoint grades."""
import argparse
from collections import Counter,defaultdict
import math
from pathlib import Path

if __package__:
    from . import bench_records as r,bench_vm as vm
else:
    import bench_records as r,bench_vm as vm

h,check = r.h,r.check


def grade(raw,a,z,paid,truth,ok):
    v = r.head(a,paid)
    literal = r.classify(v,z)
    bins = Counter(zip(z,truth,strict=True))
    wrong = sum(u!=b for u,b in zip(r.classify(v,a),paid,strict=True))
    hit = bytes(u==b for u,b in zip(literal,truth,strict=True))
    x,y = sum(hit[:1536]),sum(hit[1536:])
    check(len(z)==3072,'goal support')
    return dict(head=v,train_wrong=wrong,ok=ok,
        q=(x+y)/3072 if ok else 0.,inverse=(3072-x-y)/3072 if ok else 0.,
        full=x/1536 if ok else 0.,subset=y/1536 if ok else 0.,
        train=r.digest(a),goal=r.digest(z),prediction=r.digest(literal),
        confusion=[[bins[i,j] for j in range(2)] for i in range(2)],
        unavoidable=r.minimum_errors(z,truth),artifact=r.digest(raw.encode()))


def verify(row,expected):
    r.same({k:v for k,v in row.items() if k!='cost'},expected,'application')


def charge(m):
    path,terms = m['cost'],[m[k] for k in ('fit','emission')]
    check(all(path[k]==sum(v[k] for v in terms) for k in ('cpu','wall'))
          and path['kib']==max(q['kib'] for q in terms),'fit charge')


def deploy(key,t,goal,m,results,name):
    oracle,sign = h.world(*key)
    graph = vm.released(m['kind'],m['jobs'])
    if name=='oracle':
        check(graph==oracle,'privileged graph')
    if name=='start':
        check(graph==h.world(key[0],'Keep')[0],'starting rule')
    raw = m['raw']
    check(m['edit']=='intact','unedited graph')
    hardware = vm.prove(raw,graph)
    r.same([m['nodes'],m['cells'],m['units']],
           [hardware[t] for t in ('nodes','cells','charge')],'resource record')
    eligible = r.eligible(t['cost'],10) and r.eligible(m['cost'],5)
    a = vm.execute(raw,tuple(map(tuple,t['x'])))
    z = vm.execute(raw,tuple(map(tuple,goal['x'])))
    check(a==h.evaluate(t['x'],graph) and z==h.evaluate(goal['x'],graph),
          'integer and Hall decisions')
    paid = b''.join(map(bytes,t['y']))
    truth = b''.join(map(bytes,goal['y']))
    split = h.witness(graph,oracle)
    if split is not None:
        # Show the same difference in the actual executed bytes, using idle padding.
        test = split+(0,)*(14-len(split))
        check(vm.execute(raw,(test,))!=h.play(test,oracle),'VM witness')
    scores = {}
    caps = ('32',) if name.endswith('-cold') else ('16','32')
    check(set(results)==set(caps),'grade coverage')
    for n in caps:
        size = 14*int(n)
        rec = grade(raw,a[:size],z,paid[:size],truth,eligible)
        verify(results[n],rec)
        trained = rec['head']==[sign,1-sign]
        if name=='oracle':
            check(trained and rec['q']==int(eligible) and rec['train_wrong']==0,'oracle replay')
        if split is None:
            check(trained and rec['q']==int(eligible),'equivalent behavior')
        scores[n] = {k:rec[k] for k in ('q','full','subset','inverse','train_wrong','unavoidable')}
        scores[n].update(equivalent=split is None,policy=graph[0]!=oracle[0],head_correct=trained,
            passed=eligible,hit=rec['q']>=.97,consistent=rec['train_wrong']==0)
    return scores,hardware,split


def group(units):
    by_case = {}
    for k in h.CASES:
        block = [units[g,k] for g in h.GROUPS]
        methods = {}
        for name,scores in block[0].items():
            methods[name] = {}
            for n in scores:
                rows = [q[name][n] for q in block]
                data = {f:sum(v[f] for v in rows) for f in rows[0]}
                for field in ('q','full','subset','inverse'):
                    data[field] = math.fsum(v[field] for v in rows)/8
                data['wins'] = sum(q[name][n]['q']>q['start'][n]['q'] for q in block)
                data['harm'] = sum(q[name][n]['q']<q['start'][n]['q']-.02 for q in block)
                methods[name][n] = data
        by_case[k] = methods
    return by_case


def audit(root,name,held,complete):
    tapes,buy = r.tapes(root,name)
    stages = ['base','checks']+(['fit','grade'] if complete else [])
    tables = {a:r.read(root,a+'-'+name) for a in stages}
    measurements,counts = defaultdict(list),Counter()
    maxima = defaultdict(Counter)
    units,examples,seen = {},{},{}
    for key,t in tapes.items():
        check(all(table[key]['sha']==t['sha'] for table in tables.values()),'tape binding')
        models = {}
        judged = {}
        for a,b in zip(stages[::2],stages[1::2]):
            chosen,reported = tables[a][key]['arms'],tables[b][key]['arms']
            tags = {'start','oracle'} if a=='base' else {'rival','rival-cold','first','first-cold'}
            check(set(chosen)==set(reported)==tags,'models')
            models.update(chosen)
            judged.update(reported)
        units[key] = {}
        for method,m in models.items():
            table,hw,token = deploy(key,t,held[key],m,judged[method],method)
            if method.startswith(('first','rival')):
                charge(m)
                if method.startswith('rival'):
                    measurements['fit'].append(m['fit'])
                else:
                    base = models[method.replace('first','rival')]
                    r.same((base['work'],base['fit']),(m['work'],m['fit']),'shared cold search')
                    first = m['work']['first']
                    r.same((first['kind'],first['jobs']),(m['kind'],m['jobs']),'first choice')
                measurements['emission'].append(m['emission'])
                n = 32 if method.endswith('-cold') else 16
                sig = r.digest([t['x'][:n],t['y'][:n]])
                check(seen.setdefault((method,sig),m['raw'])==m['raw'],'same prefix')
                if token is not None:
                    examples.setdefault(key[1]+'-'+method,dict(g=key[0],word=token))
            units[key][method] = table
            maxima[m['kind']] |= Counter(hw)
            measurements[method].append(m['cost'])
            measurements['assess'].extend(z['cost'] for z in judged[method].values())
            counts.update(programs=1,grades=len(table),paid=sum(14*int(n) for n in table),
                         held=3072*len(table),ineligible=sum(not q['passed'] for q in table.values()))
    return dict(tapes=buy,locks={k:r.digest(list(v.values())) for k,v in tables.items()},
                counts=counts,meters={k:r.timing(v) for k,v in measurements.items()},
                hardware=maxima,units=r.digest(list(units.values())),examples=examples,
                results=group(units))


def witness(root):
    records = r.read(root,'witness')
    models = r.read(root,'base-uniform')
    totals = Counter()
    for key,v in records.items():
        m,sign = h.world(*key)
        prefixes = [[1,1],[1,0]] if key[1]=='Fill' else [[1],[11]]
        words = h.OPEN+[[1,1]+[0]*12]+[w+[1]+[0]*(13-len(w)) for w in prefixes]
        actual = h.display(h.evaluate(words,m),sign)
        r.same(v['x'],words,'diagnostic history')
        r.same(v['y'],[list(actual[i:i+14]) for i in range(0,len(actual),14)],'diagnostic bits')
        r.same(v['histories'],prefixes,'tested prefixes')
        r.same(v['continuation'],[1],'common task')
        r.same(v['prices'],dict(actions=80,resets=5,orders=5,tokens=70,replies=70),'diagnostic fee')
        totals.update(v['prices'])
        for arm,tag in [('start','start'),('oracle','reference')]:
            machine = vm.Interpreter(models[key]['arms'][arm]['raw'])
            for pos,w in enumerate(prefixes):
                state = list(machine.initial)
                for token in w:
                    state,_ = machine.step(token,state)
                r.same([int(x) for x in state],v[tag][pos],'VM state')
                if arm=='oracle':
                    check(v['reply'][pos]==(int(machine.step(1,state)[1])^sign),'continuation bit')
        check(v['start'][0]==v['start'][1] and
              v['conflict'] is (v['reply'][0]!=v['reply'][1]),'state collision')
        if m[0]!='single':
            check(v['conflict'] and v['reference'][0]!=v['reference'][1],'separation')
    return dict(archive=r.digest(list(records.values())),totals=totals,
                meter=r.timing(v['cost'] for v in records.values()))


def report(root,names,complete):
    held,ledger = r.cases(root)
    return dict(goals=ledger,witness=witness(root),buyers={name:audit(root,name,held,complete) for name in names})


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base',action='store_true')
    ap.add_argument('buyer',nargs='*')
    args = ap.parse_args()
    print(r.canonical(report(Path('reserve'),args.buyer or (*r.FIXED,'rival','mix'),not args.base)).decode())
