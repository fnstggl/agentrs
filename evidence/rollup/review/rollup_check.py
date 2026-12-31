"""Independent reconstruction of saved rollup measurements. No native search."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np

from lab.rollup import build
if __package__:
    from . import rollup_math as m
else:
    import rollup_math as m

ROOT = Path(sys.modules[build.__module__].__file__).resolve().parents[1]
BUYERS = ('dense','paired','active')
PRIMARY = ('16','32')
PROBE = m.profiles()
BASE = ('rollup/source.py','rollup/short.py','rollup/trial.py','rollup/search.py',
        'rollup/search.cpp','rollup/plan.md','rollup/screen.md','lab/rollup.py',
        'lab/graph.py','lab/integer_batch.py','bookflow/compile.py')
POOL = ('rollup/union.md','rollup/union.py','rollup/trial.py','lab/rollup.py')
CATEGORIES = ('enumerated','merged','random','mutated','crossed','local','replaced')


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return sha256(x if type(x) is bytes else encode(x)).hexdigest()


def same(x,y,context):
    # Require exact integer/Boolean types and reject unaccounted fields.
    m.check(encode(x)==encode(y),context)


def read(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    # Archived keys sort as strings. Live acquisition counts sort numerically.
    if raw.rstrip(b'\n')!=encode(data):
        numeric = json.loads(raw,object_hook=lambda d:{int(k) if k.isdecimal() else k:v
                                                      for k,v in d.items()})
        m.check(raw.rstrip(b'\n')==encode(numeric),'noncanonical '+path.name)
    return data


def keys(home,dirs):
    common = {p:sha((ROOT/p).read_bytes()) for p in BASE}
    extra = {p:sha((ROOT/p).read_bytes()) for p in POOL}
    for key in dirs:
        expected = (dict(base=sha(common),files=extra) if key.startswith('union/') else common)
        same(read(home/key/'key'),expected,'source key '+key)


def charges(receipts,names,peak=False):
    m.check(set(receipts)==set(names)|({'peak_kib'} if peak else set()),'bill entries')
    for name in names:
        row = receipts[name]
        m.check(len(row)==2 and all(type(x) in (float,int) and x>=0 and math.isfinite(x)
                                    for x in row),'timing '+name)
    if peak:
        m.check(type(receipts['peak_kib']) is int and receipts['peak_kib']>0,'RSS')


def counters(info,scale,x,y):
    stats = {k:v for k,v in info.items() if k not in ('costs','signs','survivors','complete')}
    names = ('attempts','rejected','duplicates','evaluations','merge_skips','nodes','windows',
             *CATEGORIES,'retained','profiles','profile_nodes','exact_hits','restarts',
             'rounds','contexts','scale','node_rows')
    m.check(set(names)==set(stats) and all(type(z) is int and z>=0 for z in stats.values()),
            'native work counters')
    m.check(info['complete'] is False and stats['scale']==scale,'native scope')
    n = len(y)
    exact_raw = any(np.array_equal(x[...,j],s*y) for j in range(6) for s in (1,-1))
    m.check(stats['enumerated']==m.population(2 if exact_raw else 3),'small tree population')
    restart,r = stats['restarts'],stats['rounds']
    if exact_raw:
        m.check(restart==0 and stats['evaluations']==stats['enumerated'],'channel shortcut')
    else:
        m.check(2<=restart<=4*scale,'restart count')
        if not stats['exact_hits']:
            m.check(restart==4*scale and r==24*restart,'budget on miss')
    m.check(9*restart<=r<=24*restart and stats['random']==1500*restart,'generations')
    m.check(stats['mutated']+stats['crossed']==1100*r,'child attempts')
    m.check(stats['attempts']==sum(stats[k] for k in CATEGORIES)==
            stats['rejected']+stats['duplicates']+stats['evaluations'],'attempt accounting')
    m.check(stats['node_rows']==stats['nodes']*8*n+128*stats['profile_nodes'],'node rows')
    m.check(stats['exact_hits']<=stats['evaluations'] and
            (stats['exact_hits']>0)==(min(info['costs'])==0),'exact fits')
    m.check(len(info['survivors'])<=stats['profiles']<=288 and
            stats['profiles']<=stats['profile_nodes']<=15*stats['profiles'],'profile allowance')
    m.check(stats['windows']<=stats['nodes']<=15*(stats['evaluations']+stats['contexts']),
            'native node charges')
    return stats


def survivors(info,x,y,scale=1):
    stats = counters(info,scale,x,y)
    ordering,profiles = [],set()
    pool = info['survivors']
    m.check(1<=len(pool)<=16,'shortlist size')
    for t,c,s in zip(pool,info['costs'],info['signs'],strict=True):
        cols,unary = m.shape(t)
        m.check(len(cols)<=7 and unary<=2,'grammar')
        v = m.arithmetic(t,x)
        head,loss = m.orientation(v,y)
        same([s,c],[head,min(loss)],'sign and loss')
        prior = len(cols)==7 and len(set(cols))==6 and unary==2 and not m.stacked(t)
        priority = (int(t!=0) if type(t) is int else 2 if prior else 3)
        ordering.append((c,np.count_nonzero(y!=s*v),priority,2*len(cols)-1+unary))
        profiles.add((s*m.arithmetic(t,PROBE)).tobytes())
    m.check(len(profiles)==len(pool),'repeated signed profile')
    m.check(ordering==sorted(ordering),'native survivor ranking')
    stats['survivors'] = len(pool)
    return stats


def block(g,n,bank):
    lots = m.draw(8661710+100*g+n,32)
    loss = np.asarray(bank['costs'])
    p = np.exp((loss.min()-loss)/8)
    p /= p.sum()
    responses = [dict() for _ in lots]
    for t,s,w in zip(bank['survivors'],bank['signs'],p,strict=True):
        for dist,forecast in zip(responses,(s*m.arithmetic(t,np.array(lots))).tolist(),strict=True):
            key = tuple(forecast)
            dist[key] = dist.get(key,0.) + float(w)
    rows = []
    for i,dist in enumerate(responses):
        h = math.fsum(-a*math.log(a) for a in dist.values() if a>0)
        rows.append(dict(index=i,entropy=h,answers=list(dist.items())))
    order = sorted(rows,key=lambda d:d['entropy'],reverse=True)
    take = 4 if n<16 else 8
    event = dict(options=sha(lots),ranked=order,selected=take,weights=p.tolist())
    return [lots[r['index']] for r in order[:take]],event


def itinerary(g,buyer,tape):
    bank,events = tape['bank'],tape['events']
    m.check(set(tape)=={'x','y','bank','events','locks','commit'},'tape fields')
    m.check(set(tape['locks'])==set(PRIMARY),'freeze points')
    needed = {'8','12','16','24'} if buyer=='active' else set()
    m.check(set(bank)==set(PRIMARY)|needed and set(events)==needed,'queues and fits')
    x,y = tape['x'],tape['y']
    expected = m.blind(buyer,g)
    if needed:
        expected = expected[:8]
        for n in (8,12,16,24):
            choices,ranking = block(g,n,bank[str(n)])
            expected.extend(choices)
            same(events[str(n)],ranking,'forecast and order')
    same(x,expected,'submitted logs')
    same(tape['commit'],[sha([x[:n],y[:n],lot,events.get(str(n)),bank.get(str(n))])
                         for n,lot in enumerate(x)],'prefix sequence')


def image(t):
    raw = build(t).dump().encode()
    body = json.loads(raw)
    table = sum(len(n[2]) for n in body['nodes'] if n[0]=='gather')
    meta = dict(tree=t,sha=sha(raw),size=len(raw),nodes=len(body['nodes']),
                cells=len(body['initial']),tables=table)
    return meta,body


def mark(yhat,truth):
    hit = yhat==truth
    return dict(hits=int(hit.sum()),loss=int(abs(yhat-truth).sum()),answers=yhat.tolist(),
                last=int(hit[:,-1].sum()),complete=int(hit.all(axis=1).sum()))


class Case:
    """One acquired case. Generate the source only after reading its stored evidence."""
    def __init__(self,g,k,buyer,tape):
        itinerary(g,buyer,tape)
        self.x = np.array(tape['x'])
        self.test = np.array(m.draw(8361710+g,128,13))
        self.cache = {}
        self.tree,self.polarity = m.device(g,k)
        _,paid,fresh = self.execute(self.tree)
        self.truth = self.polarity*fresh
        self.y = self.polarity*paid
        same(tape['y'],self.y.tolist(),'measured responses')
        self.bank = tape['bank']

    def execute(self,t):
        index = sha(t)
        if index not in self.cache:
            graph,body = image(t)
            preds = []
            for x in (self.x,self.test):
                y = m.arithmetic(t,x)
                m.check(np.array_equal(m.d01(body,x),y),'D01 emitted values')
                preds.append(y)
            self.cache[index] = graph,*preds
        return self.cache[index]

    def grade(self,t,cap):
        graph,paid,fresh = self.execute(t)
        s,cost = m.orientation(paid[:cap],self.y[:cap])
        return dict(mark(s*fresh,self.truth),sign=s,fit=cost,key=graph['sha'])

    def both(self,t):
        return {n:self.grade(t,int(n)) for n in PRIMARY}

    def locks(self,tape):
        scores = {}
        for n in PRIMARY:
            i = int(n)
            proposals,stats = m.short(self.x[:i],self.y[:i])
            proposals['search'] = self.bank[n]['survivors'][0]
            graphs = {label:self.execute(t)[0] for label,t in proposals.items()}
            prefix = sha([self.x[:i].tolist(),self.y[:i].tolist()])
            same(tape['locks'][n],dict(prefix=prefix,library=stats,graphs=graphs),'program lock')
            for label,t in proposals.items():
                scores[label+'-'+n] = self.both(t) if i==16 else {'32':self.grade(t,i)}
        return dict(scores=scores,sentinel=mark(-self.truth,self.truth),
                    known=self.both(self.tree),truth=sha(self.truth.tolist()))

    def pooled(self):
        ordered,trees = [],[]
        for n in ('32','16'):
            for j,t in enumerate(self.bank[n]['survivors']):
                sign,errs = m.orientation(m.arithmetic(t,self.x),self.y)
                trees.append(t)
                ordered.append([n,j,sign,min(errs)])
        winner = int(np.argmin([r[-1] for r in ordered]))
        t = trees[winner]
        graph = self.execute(t)[0]
        return dict(choices=ordered,index=winner,graph=graph,grade=self.grade(t,32),
                    evidence=sha([self.x.tolist(),self.y.tolist()]))


def visibility(g):
    lots = m.draw(8761710+g,32)
    for j in range(1,len(lots),2):
        lots[j][-1] = lots[j-1][-1].copy()
    checks = {}
    dense = {}
    for kind in m.KINDS:
        tree,s = m.device(g,kind)
        graph,body = image(tree)
        x = np.array(lots)
        y = m.arithmetic(tree,x)
        m.check(np.array_equal(m.d01(body,x),y),'visibility VM')
        y = s*y
        hit = np.flatnonzero(y[::2,-1]!=y[1::2,-1]).tolist()
        witness = None
        if hit:
            pair = slice(2*hit[0],2*hit[0]+2)
            witness = [lots[pair],y[pair].tolist()]
        checks[kind] = dict(replies=y.tolist(),memory=hit,witness=witness,vm=graph['sha'],
                            **{k:graph[k] for k in ('nodes','cells','size')})
        if kind in ('branch','path'):
            dense[kind] = (s*m.arithmetic(tree,np.array(m.blind('dense',g)))).tolist()
    first = next((j+1 for j,(b,p) in enumerate(zip(dense['branch'],dense['path'])) if b!=p),None)
    return dict(cases=checks,twin=dense,first=first,inputs=sha(lots),clone_lots=5*36+64)


def row(data):
    fit = data.get('fit')
    return [data['last'],data['hits'],data['complete'],data['loss'],
            int(fit is not None and min(fit)>0),
            int(fit is not None and min(fit)==0 and data['last']<128),
            int(fit is not None and min(fit)==0 and data['complete']<128)]


def run(folder):
    dirs = (*BUYERS,'extended',*('union/'+b for b in BUYERS))
    keys(folder,dirs)
    receipts = {}
    timings = defaultdict(Counter)
    counts = defaultdict(Counter)
    metrics = defaultdict(lambda:defaultdict(lambda:np.zeros(7,dtype=int)))
    provenance = {b:[] for b in BUYERS}
    inclusion = {}
    for b in BUYERS:
        for g in range(16):
            for k in m.KINDS:
                name = f'{g}-{k}.json'
                tape,cost = read(folder/b/name)
                grade,rates = read(folder/b/f'{g}-{k}-grade.json')
                group = f'{b}/{k if k in m.KINDS[3:] else "control"}'
                case = Case(g,k,b,tape)
                marker = sha([tape,grade])
                stats = counts[b]
                stats['cases'] += 1
                stats['resets'] += len(tape['x'])
                stats['settings'] += case.x.size
                stats['replies'] += case.y.size
                stats['tokens'] += case.x.size//3
                stats['options'] += 32*len(tape['events'])
                stats['fixed'] += 2340*2
                for n,info in tape['bank'].items():
                    counts[b+'/native'].update(survivors(info,case.x[:int(n)],case.y[:int(n)]))
                    stats['searches'] += 1
                for rec in tape['events'].values():
                    stats['zero_blocks'] += int(all(d['entropy']==0 for d in rec['ranked']))
                expected = case.locks(tape)
                same(grade,expected,'official grades '+b+'/'+name)
                charges(cost,[*(f'buy{j}' for j in range(1,33)),
                              *('fit'+n for n in case.bank),*('queue'+n for n in tape['events']),
                              'fixed16','fixed32'])
                charges(rates,['grade'],True)
                for label,(cpu,_) in cost.items():
                    timings[b][label.rstrip('0123456789')] += cpu
                timings[b]['grade'] += rates['grade'][0]
                for key,data in grade['scores'].items():
                    for cap,scored in data.items():
                        metrics[group][key+'/'+cap] += row(scored)
                    if '16' in data:
                        stats['sign_changes'] += int(data['16']['sign']!=data['32']['sign'])
                        stats['sign_ties'] += sum(d['fit'][0]==d['fit'][1] for d in data.values())
                for cap,known in grade['known'].items():
                    metrics[group]['known/'+cap] += row(known)
                metrics[group]['sentinel'] += row(grade['sentinel'])
                union,bill = read(folder/'union'/b/name)
                same(union,case.pooled(),'pooled ranking or grade')
                charges(bill,['search16','search32','pool','grade'],True)
                for n in PRIMARY:
                    same(bill['search'+n],cost['fit'+n],'shared search cost')
                timings[b]['union_pool'] += bill['pool'][0]
                timings[b]['union_grade'] += bill['grade'][0]
                winner = union['choices'][union['index']]
                stats['union_scored'] += len(union['choices'])
                metrics[group]['union/32'] += row(union['grade'])
                early = grade['scores']['search-16']
                late = grade['scores']['search-32']['32']
                exposed = [n for n in PRIMARY if any(t==case.tree for t in case.bank[n]['survivors'])]
                included = counts[group+'/diagnosis']
                included['cases'] += 1
                included['true_syntax16'] += int('16' in exposed)
                included['true_syntax32'] += int('32' in exposed)
                included['fresh_lost_complete'] += int(early['32']['complete']==128 and late['complete']<128)
                included['fresh_gain_last'] += late['last']-early['32']['last']
                included['union_from16'] += int(winner[0]=='16')
                included['union_gain_last'] += union['grade']['last']-late['last']
                included['refit_last'] += early['32']['last']-early['16']['last']
                included['frozen_search_sign_changes'] += int(early['16']['sign']!=early['32']['sign'])
                if b=='active' and k in m.KINDS[3:]:
                    ext,extra = read(folder/'extended'/name)
                    counts['extended/native'].update(survivors(ext['info'],case.x[:16],case.y[:16],10))
                    charges(extra,['fit','grade'],True)
                    receipts['extended/'+name] = sha(extra)
                    for op in ('fit','grade'):
                        timings['extended'][op] += extra[op][0]
                    t = ext['info']['survivors'][0]
                    same(ext,dict(info=ext['info'],graph=case.execute(t)[0],scores=case.both(t)),
                         'extended grades')
                    for cap,r in ext['scores'].items():
                        metrics[group]['extended/'+cap] += row(r)
                    counts['extended']['cases'] += 1
                    counts['extended']['changed_program'] += int(t!=case.bank['16']['survivors'][0])
                    counts['extended']['additional_restarts'] += ext['info']['restarts']-case.bank['16']['restarts']
                    provenance[b].append(sha(ext))
                stats['distinct_executions'] += len(case.cache)
                provenance[b].extend([marker,sha(union)])
                inclusion[b+'/'+name] = sha([case.x.tolist(),case.y.tolist()])
                receipts[b+'/'+name] = sha([cost,rates,bill])
    # Only inspect the independent diagnostics after all acquisitions have been checked.
    diagnostic = [visibility(g) for g in range(16)]
    same(read(ROOT/'rollup/visibility.json'),diagnostic,'clone checks')
    counts['clones'].update(resets=sum(d['clone_lots'] for d in diagnostic),
                            distinguishable=sum(d['first'] is not None for d in diagnostic))
    for k in m.KINDS:
        counts['clones'][k] = sum(bool(d['cases'][k]['memory']) for d in diagnostic)
    return dict(rows=['last','hits','complete','absolute_error','fit_misses',
                      'perfect_fit_last_misses','perfect_fit_trajectory_misses'],
                grade={g:{k:v.tolist() for k,v in a.items()} for g,a in metrics.items()},
                cpu_seconds={k:{t:round(v,6) for t,v in r.items()} for k,r in timings.items()},
                counts=dict(counts),measurements_sha256=sha(inclusion),
                results_sha256=sha(provenance),timings_sha256=sha(receipts))


if __name__=='__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'rollup/.cache'
    print(json.dumps(run(path),sort_keys=True,separators=(',',':')))
