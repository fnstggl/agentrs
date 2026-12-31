"""Downstream replay of capture evidence and reference decisions. No search calls."""
from collections import Counter,defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import visibility_check as v
else:
    import visibility_check as v

check,encode,digest = v.check,v.encode,v.digest
DESIGNS = ('dense','paired','active','axis')
CAPS = (16,32)
OPTIONS = (8,12,16,24)
OPEN = np.zeros((2,8,6),dtype=int)
OPEN[1,-1] = 3


def load(p):
    return json.loads(p.read_bytes())


def same(x,y,message):
    check(encode(x)==encode(y),message)


def row_predictions(tree,x):
    if type(tree) is int:
        check(0<=tree<6,'column')
        return x[...,tree]
    a,b = tree
    if [a[1],a[3],b[1],b[3]]==[1,0,0,1]:
        law = 'guard'
    else:
        check([a[1],a[3],b[1],b[3]]==[-1,1,-1,0],'routings')
        law = 'copy'
    return v.observe(law,tree,x)[0]


def terminals(pool,signs,x):
    return np.array([s*row_predictions(t,x)[:,-1] for t,s in zip(pool,signs,strict=True)])


def utility(z,mass):
    """Thirteen separate weighted indicator sums, exact integer arithmetic."""
    m = np.array(mass,dtype=np.int64)
    check(all(type(i) is int and i>0 for i in mass) and sum(mass)*z.shape[1]<2**63,'mass')
    check(z.shape[0]==len(mass) and abs(z).max()<=6,'vote shape and bounds')
    hist = np.array([m@(z==i) for i in range(-6,7)])
    votes = hist[z+6,np.arange(z.shape[1])].sum(axis=1)
    peak = hist.max(0)
    check(np.all(hist.sum(0)==sum(mass)),'vote weight')
    return dict(unanimous=int((peak==sum(mass)).sum()),utility=votes.tolist(),
                ceiling=int(peak.sum()),denominator=sum(mass)*z.shape[1],
                answers=digest(z.astype('<i2').tobytes()),best=int(votes.argmax()))


def native_inputs():
    # MT19937 in libstdc++'s multiply-and-reject mapping to seven outcomes.
    gen = np.random.RandomState(24972385)
    count = 512*13*6
    x = gen.randint(2**32,size=count+32,dtype=np.uint64)*7
    use = x[x%(2**32)>=2**32%7][:count]
    return (use>>32).astype(np.int64).reshape(512,13,6)-3


def rank_native(bank,panel=None):
    """Use the full, ordered support for the 16 and 32 choices if available."""
    if panel is None and not bank['full_support']:
        return False
    b = panel['stats'] if panel else bank
    pool = panel['support'] if panel else bank['survivors']
    masses,signs = b['masses'],b['signs']
    count = len(pool)
    check(bank['canonical']==count and bank['total_mass']==sum(masses),'proxy prior')
    if count==1:
        same([bank['survivors'],bank['masses'],bank['signs'],bank['agreement'],bank['represented']],
             [pool,masses,signs,[1.],[1.]],'singleton choice')
        return True
    z = terminals(pool,signs,native_inputs())
    check(bank['probes']==512*count,'proxy probes')
    h = np.zeros((13,512))
    w = np.array([n/sum(masses) for n in masses])
    idx = np.arange(512)
    for i in range(count):
        h[z[i]+6,idx] += w[i]
    score = np.cumsum(h[z+6,idx]/512,axis=1)[:,-1]
    distance = np.full(count,513,dtype=int)
    owners = np.full(count,-1,dtype=int)
    order = []
    visits = 0
    for j in range(min(count,16)):
        index = max(range(count),key=lambda i:(distance[i],score[i],masses[i]))
        order.append(index)
        distance[index] = -1
        owners[index] = j
        visits += int(np.sum(distance>0))
        d = np.sum(z!=z[index],axis=1)
        owners[d<distance] = j
        distance = np.minimum(distance,d)
    same([bank['survivors'],bank['masses'],bank['signs']],
         [[seq[i] for i in order] for seq in (pool,masses,signs)],'native proxy rank')
    represented = [w[owners==j].sum() for j in range(len(order))]
    check(np.allclose(score[order],bank['agreement'],atol=1e-12,rtol=0.) and
          np.allclose(represented,bank['represented'],atol=1e-12,rtol=0.) and
          visits==bank['distances'],'native agreement or coverage')
    return True


def verify_bank(bank,x,y,scale,pool):
    check(bank['scale']==scale and len(pool)==len(bank['masses']),'scope')
    mass = bank['masses']
    check(all(type(a) is int and a>0 for a in mass),'positive retained mass')
    same(bank['weights'],[a/sum(mass) for a in mass],'normalized weights')
    for t,s,c in zip(pool,bank['signs'],bank['costs'],strict=True):
        values = row_predictions(t,x)
        head,errors = v.orientation(values,y)
        same([s,c],[head,min(errors)],'bank orientation')
    check(min(bank['costs'])==bank['costs'][0],'paid cost')


def block(g,n,bank):
    lots = v.draw(13074310+100*g+n,256).reshape(32,8,6)
    weights = np.array(bank.get('weights',[]),dtype=float)
    fallback = not (weights.shape==(len(bank['survivors']),) and np.all(np.isfinite(weights)) and
                    np.all(weights>=0) and weights.sum()>0)
    if fallback:
        r = np.asarray(bank['costs'])
        weights = (r==r.min()).astype(float)
    weights /= weights.sum()
    tables = [defaultdict(float) for _ in lots]
    for t,s,w in zip(bank['survivors'],bank['signs'],weights,strict=True):
        for table,result in zip(tables,(s*row_predictions(t,lots)).tolist(),strict=True):
            table[tuple(result)] += float(w)
    rows = [dict(i=i,answers=list(table.items()),
                 entropy=math.fsum(-p*math.log(p) for p in table.values() if p>0))
            for i,table in enumerate(tables)]
    order = sorted(rows,key=lambda a:a['entropy'],reverse=True)
    select = [row['i'] for row in order[:4 if n<16 else 8]]
    return lots[select].tolist(),dict(options=digest(lots.tolist()),selected=select,ordered=order,
                                      weights=weights.tolist(),fallback=fallback)


def itinerary(g,buyer,tape):
    x = OPEN.tolist()
    if buyer=='paired':
        source = v.draw(12974310+g,80).reshape(5,2,8,6)
        for a,b in source:
            x.append(a.tolist())
            for col in range(6):
                changed = a.copy()
                changed[:,col] = b[:,col]
                x.append(changed.tolist())
        x = x[:32]
    else:
        x.extend(v.draw(12874310+g,240).reshape(30,8,6).tolist())
        if buyer=='axis':
            for j in range(12):
                x[j+2][0] = [(-1)**j*int(k==j//2) for k in range(6)]
    events = tape['events']
    bank = tape['bank']
    planned = OPTIONS if buyer=='active' else ()
    check(set(events)==set(map(str,planned)) and set(bank)==set(map(str,CAPS+planned)),
          'fit and decision locations')
    if planned:
        x = x[:8]
        for n in planned:
            logs,info = block(g,n,bank[str(n)])
            same(events[str(n)],info,'forecast ranking')
            x.extend(logs)
    same(tape['x'],x,'lot schedule')
    same(tape['commit'],[digest([x[:j],tape['y'][:j],lot,bank.get(str(j)),events.get(str(j))])
                         for j,lot in enumerate(x)],'input commitments')
    return np.array(x)


def fixed_matrix(x):
    """Enumerate raw choices plus two tensor products, four axes of six columns."""
    data = x.astype(np.int8)
    channels = np.moveaxis(data,-1,0)
    parts = [channels]
    for guard in (True,False):
        u = w = np.zeros((6,6,6,6,len(x)),np.int8)
        out = []
        for r in channels.transpose(2,0,1):
            g = r[:,None,None,None,:]
            p = r[None,:,None,None,:]
            h = r[None,None,:,None,:]
            q = r[None,None,None,:,:]
            if guard:
                a,b = g>w,h>u
                u,w = u+(p-u)*a,w+(q-w)*b
            else:
                a,b = g>0,h>0
                u,w = w+(p-w)*a,u+(q-u)*b
            out.append(np.maximum(u,w).reshape(6**4,len(x)))
        parts.append(np.stack(out,axis=2))
    return np.concatenate(parts)


def fixed_tree(index):
    if index<6:
        return index
    k = index-6
    a,b,c,d = [k//(6**j)%6 for j in (3,2,1,0)]
    return [[a,1,b,0],[c,0,d,1]] if k<1296 else [[a,-1,b,1],[c,-1,d,0]]


def fixed(z,y):
    n = len(y)
    a = z[:,:n]
    costs = np.column_stack([abs(a-s*y.astype(np.int8)).sum((1,2)) for s in (1,-1)])
    best = costs.min(1)
    ids = [0,int(best[:6].argmin()),int(best.argmin())]
    stats = dict(tried=2598,indices=ids,ties=int((best==best.min()).sum()),
                 errors=costs[ids].tolist(),distinct=len({v.tobytes() for v in a}))
    return dict(zip(('start','raw','fixed'),map(fixed_tree,ids))),stats


def image(t):
    raw = v.build(t).dump().encode()
    body = json.loads(raw)
    table = sum(len(n[2]) for n in body['nodes'] if n[0]=='gather')
    return dict(tree=t,sha=digest(raw),size=len(raw),nodes=len(body['nodes']),
                cells=len(body['initial']),tables=table),body


def mark(a,y):
    ok = a==y
    return dict(answers=a.tolist(),last=int(ok[:,-1].sum()),hits=int(ok.sum()),
                complete=int(ok.all(1).sum()),loss=int(abs(y-a).sum()))


class Case:
    def __init__(self,g,k,buyer,tape):
        self.x = itinerary(g,buyer,tape)
        self.query = v.draw(12374310+g,128*13).reshape(128,13,6)
        self.cache = {}
        self.reference,s = v.laws(g)[k]
        _,a,z = self.run(self.reference)
        self.y,self.truth = s*a,s*z
        same(tape['y'],self.y.tolist(),'purchased replies')
        self.truth_sha = digest(self.truth.tolist())
        self.prefix = {n:digest([tape['x'][:n],tape['y'][:n]]) for n in CAPS}
        self.trees = {}
        self.banks = tape['bank']
        self.active = buyer=='active' and k in ('guard','copy')
        if buyer=='axis':
            # Each raw signal gives opposite unit values in its own two probes.
            detectable = [i for i in range(6) if abs(self.y[2+2*i,0])==1 and
                          self.y[2+2*i,0]==-self.y[3+2*i,0]]
            same(detectable,[self.reference] if type(self.reference) is int else [],
                 'raw exclusion')

    def run(self,t):
        key = digest(t)
        if key not in self.cache:
            graph,body = image(t)
            preds = []
            for x in (self.x,self.query):
                pred = row_predictions(t,x)
                check(np.array_equal(pred,v.d01(body,x)),'compiled trace')
                preds.append(pred)
            self.cache[key] = graph,*preds
        return self.cache[key]

    def grade(self,t,n):
        graph,trace,test = self.run(t)
        s,cost = v.orientation(trace[:n],self.y[:n])
        return dict(mark(s*test,self.truth),sign=s,errors=cost,sha=graph['sha'])

    def check_tape(self,tape,panel,stats,skip,g,k):
        stats['purchases'] += len(self.x)
        stats['proposals'] += 2*2598
        stats['menus'] += len(tape['events'])
        for event in tape['events'].values():
            stats['fallback'] += int(event['fallback'])
            stats['no_disagreement'] += int(all(len(r['answers'])==1 for r in event['ordered']))
        for n,bank in self.banks.items():
            cap = int(n)
            verify_bank(bank,self.x[:cap],self.y[:cap],1,bank['survivors'])
            if not rank_native(bank,panel.get(n)):
                skip.append([g,k,cap])
            stats['banks'] += 1
            stats['survivors'] += len(bank['survivors'])
            stats['truncated'] += int(not bank['full_support'])
        z = fixed_matrix(self.x)
        check(set(tape['locks'])=={'16','32'},'lock counts')
        for n in CAPS:
            trees,info = fixed(z,self.y[:n])
            trees['search'] = self.banks[str(n)]['survivors'][0]
            graphs = {key:self.run(t)[0] for key,t in trees.items()}
            same(tape['locks'][str(n)],dict(prefix=self.prefix[n],fixed=info,graphs=graphs),
                 'library and lock')
            self.trees[n] = trees

    def check_extended(self,record,stats):
        check(set(record)=={'16','32'},'extended coverage')
        self.ext = {}
        for n in CAPS:
            bank = record[str(n)]['bank']
            verify_bank(bank,self.x[:n],self.y[:n],10,bank['survivors'])
            check(rank_native(bank),'extended proxy')
            stats['banks'] += 1
            stats['survivors'] += len(bank['survivors'])
            t = bank['survivors'][0]
            same(record[str(n)],dict(prefix=self.prefix[n],graph=self.run(t)[0],bank=bank),
                 'extended graph')
            self.ext[n] = dict(extended=t)

    def benchmark(self,n,extended):
        trees = self.ext if extended else self.trees
        scores = {f'{arm}-{j}':self.grade(tree,n) for j in CAPS if j<=n
                  for arm,tree in trees[j].items()}
        if not extended:
            scores['witness-'+str(n)] = self.grade(self.reference,n)
        return dict(scores=scores,prefix=self.prefix[n],truth=self.truth_sha)

    def check_panel(self,panel,toy,stats):
        self.selected = {}
        check(set(panel)=={'16','32'},'support coverage')
        for n in CAPS:
            p = panel[str(n)]
            b,pool = p['stats'],p['support']
            # These receipts assert complete, determinate banks everywhere.
            check(pool and p['fallback'] is None and b['limit']==4096 and len(pool)<=4096,
                  'support unavailable')
            check(b['complete'] and not b['limited'] and b['posterior_complete'] and
                  b['canonical']==len(pool) and sum(b['masses'])==b['total_mass'] and
                  not b['sign_tie'] and self.y[:n].any() and all(a==0 for a in b['costs']),
                  'support qualification')
            verify_bank(b,self.x[:n],self.y[:n],10,pool)
            z = terminals(pool,b['signs'],toy)
            mock = utility(z,b['masses'])
            i = mock['best']
            self.selected[n] = pool[i]
            expected = dict(prefix=self.prefix[n],stats=b,support=pool,fallback=None,
                            forecast=mock,synthetic=digest(toy.astype('i1').tobytes()),
                            graph=self.run(pool[i])[0])
            same(p,expected,'support-medoid decision')
            stats['full_banks'] += 1
            stats['canonical'] += len(pool)
            stats['singleton_'+str(n)] += int(len(pool)==1)

    def support(self,panel,n):
        scores = {str(j):self.grade(t,n) for j,t in self.selected.items() if j<=n}
        p = panel[str(n)]
        b = p['stats']
        z = terminals(p['support'],b['signs'],self.query)
        check((z==self.truth[:,-1]).all(1).any(),'reference terminal behavior missing')
        bound = utility(z,b['masses'])
        picked = p['forecast']['best']
        check(np.array_equal(z[picked],np.asarray(scores[str(n)]['answers'])[:,-1]),
              'selected behavior')
        bound.update(chosen=picked,exact_value=bound['utility'][picked],
                     best_graph=max(bound['utility']))
        return dict(scores=scores,bound=bound,truth=self.truth_sha)


def costs(summary,bill,keys):
    check(set(bill)==set(keys)|{'peak_kib'} and type(bill['peak_kib']) is int and
          bill['peak_kib']>0,'timing coverage')
    def record(q):
        check(len(q)==2 and all(type(a) in (float,int) and 0<=a<math.inf for a in q),'timer')
        summary['cpu'] += q[0]
    for k in keys:
        if type(bill[k]) is dict:
            check(set(bill[k])=={'search','select','audit'},'support cost fields')
            for t in bill[k].values():
                record(t)
        else:
            record(bill[k])
    summary['records'] += 1


def collect(metrics,group,n,key,r):
    totals = [r[k] for k in ('last','hits','complete','loss')]
    miss = min(r.get('errors',[0]))>0
    totals.extend([int(miss),int(not miss and 'errors' in r and r['last']!=128)])
    metrics[group][key+'/'+str(n)] += totals


def audit(root):
    metrics = defaultdict(lambda:defaultdict(lambda:np.zeros(6,dtype=np.int64)))
    counts,bounds = defaultdict(Counter),defaultdict(Counter)
    timing,receipts = defaultdict(Counter),{}
    skipped,ambiguous = [],[]
    toy = np.random.default_rng(13174310).integers(-3,4,size=(2048,13,6),dtype=np.int64)
    def fetch(path):
        if path not in receipts:
            z = load(root/path)
            receipts[path] = digest(z)
            return z
        raise ValueError('duplicate receipt')
    for d in (*DESIGNS,'extended'):
        for stage in ('','judge16/','judge32/','support/fit/','support/16/','support/32/'):
            if stage.startswith('support') and d=='extended':
                continue
            lock = fetch(stage+d+'/key')
            code = ('c032dc647175cc8314b71ebbb2dfd6a2d629c38d4d204db2383e3c1bb487b73e'
                    if stage.startswith('support') else
                    '83143c60e737a9bcc813abb269868944516abd99e83d29b76df0c7b04c752d01')
            check(digest(lock)==code,'source commitments')
    for d in DESIGNS:
        stats = counts[d]
        for g in range(16):
            for k in v.KINDS:
                name = f'{g}-{k}.json'
                key = d+'/'+name
                group = d+'/'+(k if k in ('guard','copy') else 'control')
                tape,bill = fetch(key)
                case = Case(g,k,d,tape)
                panel,fit = fetch('support/fit/'+key)
                case.check_tape(tape,panel,stats,skipped,g,k)
                case.check_panel(panel,toy,stats)
                keys = [f'lot{i}' for i in range(1,33)]
                keys.extend(t+n for t in ('search','audit') for n in tape['bank'])
                keys.extend('rank'+n for n in tape['events'])
                keys.extend(k+str(n) for k in ('library','freeze') for n in CAPS)
                costs(timing['acquisition'],bill,keys)
                costs(timing['pooled_fit'],fit,('16','32'))
                if case.active:
                    extension,work = fetch('extended/'+name)
                    case.check_extended(extension,counts['extended'])
                    costs(timing['extended_fit'],work,('search16','search32','check_freeze16','check_freeze32'))
                for n in CAPS:
                    for folder in ([d,'extended'] if case.active else [d]):
                        ref = case.benchmark(n,folder=='extended')
                        observed,charges = fetch(f'judge{n}/{folder}/'+name)
                        same(observed,ref,'ordinary deployment')
                        costs(timing['grade'],charges,['host',*ref['scores']])
                        for arm,r in ref['scores'].items():
                            collect(metrics,group,n,arm,r)
                    judged,charged = fetch(f'support/{n}/'+key)
                    expected = case.support(panel,n)
                    same(judged,expected,'posterior or pooled deployment')
                    costs(timing['pooled_grade'],charged,['host','diagnosis',
                          *('apply'+j for j in expected['scores'])])
                    for j,r in expected['scores'].items():
                        collect(metrics,group,n,'pooled-'+j,r)
                    bound = expected['bound']
                    topic = d+'/'+str(n)
                    for field in ('ceiling','exact_value','best_graph'):
                        bounds[topic][field] += Fraction(bound[field],bound['denominator'])
                    bounds[topic]['unanimous'] += bound['unanimous']
                    if bound['unanimous']<128:
                        ambiguous.append([d,g,k,n,len(bound['utility']),bound['unanimous']])
                collect(metrics,group,16,'reverse',mark(-case.truth,case.truth))
                collect(metrics,group,16,'offset',mark(case.truth+1,case.truth))
                stats['executed'] += len(case.cache)
    check(len(receipts)==2043,'archive coverage')
    at = {topic:{k:int(z) if k=='unanimous' else str(z/80) for k,z in fields.items()}
          for topic,fields in bounds.items()}
    return dict(files=len(receipts),record=digest(receipts),counts=counts,
                native_rank_unavailable=skipped,posterior=at,nonunanimous=ambiguous,
                timings={k:[z['records'],round(z['cpu'],6)] for k,z in timing.items()},
                fields=['last','hits','complete','loss','fit_misses','fit_exact_last_misses'],
                scores={g:{a:z.tolist() for a,z in r.items()} for g,r in metrics.items()})


if __name__=='__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else v.ROOT/'capture/.cache'
    print(json.dumps(audit(folder),sort_keys=True,separators=(',',':')))
