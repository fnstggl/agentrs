"""Interval benchmark replay given the native compatible lists and prior counts."""
from collections import defaultdict,Counter
from fractions import Fraction
from pathlib import Path
import json
import math
import sys
import numpy as np
if __package__:
    from . import interval_check as v
    from . import slates
else:
    import interval_check as v
    import slates
check,equal,sha = v.check,v.equal,v.sha
DESIGNS = ('dense','fixed','active')
CAPS = (16,32)
MENUS = ('8','12','16','24')
LOCK = '35e0fd6e4613b27f321462f66ba24615f3094d448c858c8a8e8cb219ce8f376a'


def synthetic():
    # Reconstruct the MT19937 proxy used by the native chooser, apart from the pooled arm.
    gen = np.random.RandomState(58337871)
    count = 512*13*6
    values = gen.randint(2**32,size=count+8,dtype=np.uint64)*7
    accepted = values[values%2**32>=2**32%7][:count]
    return (accepted>>32).astype(np.int64).reshape(512,13,6)-3


def terminals(pool,signs,x):
    return np.stack([s*v.totals(t,x)[:,-1] for t,s in zip(pool,signs,strict=True)])


def score(z,masses):
    """Sort by both goal and output. Sum mass over each run of equal keys."""
    n,p = z.shape
    check(n==len(masses) and all(type(t) is int and t>0 for t in masses) and abs(z).max()<=234,
          'forecast mass and range')
    denom = sum(masses)*p
    check(denom<2**63,'exact integer utility')
    keys = (z.T.astype(np.int64)+234+469*np.arange(p)[:,None]).ravel()
    idx = keys.argsort(kind='stable')
    ordered = keys[idx]
    boundaries = np.r_[True,ordered[1:]!=ordered[:-1]]
    totals = np.add.reduceat(np.array(masses,dtype=np.int64)[idx%n],np.flatnonzero(boundaries))
    credits = np.zeros_like(keys)
    credits[idx] = totals[boundaries.cumsum()-1]
    matrix = credits.reshape(p,n)
    values = matrix.sum(0)
    best = matrix.max(1)
    return dict(first=int(values.argmax()),utility=values.tolist(),ceiling=int(best.sum()),
                denominator=denom,unanimous=int((best==sum(masses)).sum()),
                answers=sha(z.astype('<i2').tobytes()))


def verify_bank(bank,x,y,trees,scale):
    check(bank['scale']==scale and len(trees)==len(bank['masses']),'bank fields')
    m = bank['masses']
    check(all(type(a) is int and a>0 for a in m),'nonzero compatible prior')
    equal(bank['weights'],[a/sum(m) for a in m],'shortlist normalization')
    for t,s,c in zip(trees,bank['signs'],bank['costs'],strict=True):
        orientation,costs = v.orientation(v.totals(t,x),y)
        equal([s,c],[orientation,min(costs)],'paid fit')
    check(min(bank['costs'])==bank['costs'][0],'best reported cost')


def native(bank,panel=None):
    """Use full 16/32 banks to recover proxy choice and farthest-profile ordering."""
    if panel is None and not bank['full_support']:
        return False
    b = panel['stats'] if panel else bank
    trees = panel['trees'] if panel else bank['survivors']
    mass,s = b['masses'],b['signs']
    n = len(trees)
    check(bank['canonical']==n and bank['total_mass']==sum(mass) and not bank['sampled_strata'],
          'native chooser support')
    if n==1:
        equal([bank['survivors'],bank['signs'],bank['masses'],bank['agreement'],bank['represented']],
              [trees,s,mass,[1.],[1.]],'sole survivor')
        return True
    check(bank['probes']==512*n,'proxy work')
    z = terminals(trees,s,synthetic())
    weights = np.array([a/sum(mass) for a in mass])
    h = np.zeros((469,512))
    cols = np.arange(512)
    for row,w in zip(z,weights,strict=True):
        h[row+234,cols] += w
    means = np.cumsum(h[z+234,cols]/512.,axis=1)[:,-1]
    order,visits = [],0
    distance = np.full(n,513)
    owner = np.full(n,-1)
    for j in range(min(16,n)):
        i = max(range(n),key=lambda a:(distance[a],means[a],mass[a]))
        order.append(i)
        distance[i],owner[i] = -1,j
        visits += int(np.count_nonzero(distance>0))
        change = np.sum(z!=z[i],axis=1)
        owner[change<distance] = j
        distance = np.minimum(distance,change)
    equal([bank['survivors'],bank['signs'],bank['masses']],
          [[a[i] for i in order] for a in (trees,s,mass)],'native order')
    represented = [weights[owner==j].sum() for j in range(len(order))]
    check(np.allclose(means[order],bank['agreement'],rtol=0.,atol=1e-12)
          and np.allclose(represented,bank['represented'],rtol=0.,atol=1e-12)
          and visits==bank['distances'],'native proxy agreement')
    return True


def block(g,n,bank):
    lots = v.draw(14596350+100*g+n,32)
    hist = [defaultdict(float) for _ in lots]
    for t,s,w in zip(bank['survivors'],bank['signs'],bank['weights'],strict=True):
        for table,row in zip(hist,(s*v.totals(t,lots)).tolist(),strict=True):
            table[tuple(row)] += w
    ranks = [dict(i=j,answers=list(d.items()),
                  entropy=math.fsum(-p*math.log(p) for p in d.values() if p>0))
             for j,d in enumerate(hist)]
    ranks.sort(key=lambda a:-a['entropy'])
    picked = [d['i'] for d in ranks[:4 if n<16 else 8]]
    return lots[picked].tolist(),dict(inputs=sha(lots.tolist()),picked=picked,ranked=ranks)


def itinerary(g,d,tape,stats):
    dense = np.concatenate([v.OPEN,v.draw(14296350+g,30)]).tolist()
    x = dense if d!='fixed' else v.read(v.ROOT/'intervals/probes.json')
    check(np.array(x).shape==(32,8,6) and x[:2]==v.OPEN.tolist() and np.abs(x).max()<=3,
          'schedule legality')
    y = tape['y']
    if d=='active':
        x = x[:8]
        bank,offers = tape['bank'],tape['offers']
        check(set(bank)==set(offers)==set(MENUS),'feedback schedule')
        for n in MENUS:
            logs,info = block(g,int(n),bank[n])
            equal(info,offers[n],'forecast ranking and choice')
            stats['unanimous_menus'] += int(all(len(r['answers'])==1 for r in info['ranked']))
            x.extend(logs)
        keys = [sha([x[:n],y[:n],a,bank.get(str(n)),offers.get(str(n))]) for n,a in enumerate(x)]
    else:
        keys = [sha([x[:n],y[:n],a]) for n,a in enumerate(x)]
    equal([x,keys],[tape['x'],tape['keys']],'logs and commitments')
    stats['purchased' if d!='dense' else 'reused'] += len(x)
    return np.array(x)


def image(t):
    raw = v.build(t).dump().encode()
    body = json.loads(raw)
    return dict(tree=t,sha=sha(raw),size=len(raw),nodes=len(body['nodes']),
                cells=len(body['initial']),tables=sum(len(a[2]) for a in body['nodes']
                                                   if a[0]=='gather')),body


class Case:
    def __init__(self,g,k,d,src,stats):
        self.g,self.k,self.d,self.src,self.stats = g,k,d,src,stats
        self.x = itinerary(g,d,src['tape'],stats)
        self.goals = v.draw(14196350+g,128,13)
        self.store = {}
        truth,s = v.laws(g)[k]
        _,x,y = self.execute(truth)
        self.y,self.truth = s*x,s*y
        equal(src['tape']['y'],self.y.tolist(),'device')
        self.programs = {}

    def execute(self,t):
        key = sha(t)
        if key not in self.store:
            graph,body = image(t)
            self.store[key] = (graph,v.execute(t,body,self.x),v.execute(t,body,self.goals))
        return self.store[key]

    def bank(self,b,n,panel=None,scale=1):
        verify_bank(b,self.x[:n],self.y[:n],b['survivors'],scale)
        self.stats['native'] += 1
        self.stats['native_exposed'] += len(b['survivors'])
        self.stats['native_truncated'] += int(not b['full_support'])
        self.stats['native_sampled'] += int(b['sampled_strata']>0)
        if not native(b,panel):
            self.stats['native_unavailable_'+str(n)] += 1

    def fit(self,mock):
        models = self.src['models']
        check(set(models)=={'16','32'},'lock coverage')
        for n,b in self.src['tape'].get('bank',{}).items():
            if n=='16':
                equal(b,models[n]['bank'],'paid reuse')
            else:
                self.bank(b,int(n))
        signals = slates.terms(self.x)
        for n in CAPS:
            rec = models[str(n)]
            a,y = self.x[:n],self.y[:n]
            equal(sha([a.tolist(),y.tolist()]),rec['prefix'],'prefix')
            proposals,info = slates.solve(signals,y,a)
            equal(info,rec['local'],'slate commitments')
            self.stats.update(moves=sum(len(t['moves']) for t in info['starts']),
                              optimizer_ticks=info['work_ticks'],optimizer_evals=info['evaluated'],
                              restarts=len(info['starts']),raw_evals=info['raw_count'])
            b,trees = rec['stats'],rec['trees']
            check(bool(trees) and b['posterior_complete'] and b['complete'] and b['full_support']
                  and not b['sign_tie'] and b['canonical']==len(trees)<=4096 and
                  b['limit']==4096 and sum(b['masses'])==b['total_mass'] and
                  all(c==0 for c in b['costs']) and y.any(),'unqualified posterior')
            verify_bank(b,a,y,trees,10)
            self.stats['singleton_'+str(n)] += int(len(trees)==1)
            self.stats['canonical_'+str(n)] += len(trees)
            mock_values = score(terminals(trees,b['signs'],mock),b['masses'])
            equal(rec['forecast'],mock_values,'pooled utility and choice')
            proposals['pool'] = trees[mock_values['first']]
            self.bank(rec['bank'],n,rec)
            proposals['search'] = rec['bank']['survivors'][0]
            if self.d=='active' and self.k in v.KINDS[3:]:
                self.bank(rec['extended'],n,rec,10)
                proposals['extended'] = rec['extended']['survivors'][0]
            else:
                check(rec['extended'] is None,'extra arm coverage')
            graphs = {label:self.execute(t)[0] for label,t in proposals.items()}
            equal(rec['graphs'],graphs,'submitted graph commitments')
            self.programs[n] = proposals

    def grades(self,n):
        scores = {}
        for lock,programs in self.programs.items():
            if lock>n:
                continue
            for arm,t in programs.items():
                graph,measured,test = self.execute(t)
                head,loss = v.orientation(measured[:n],self.y[:n])
                pred = head*test
                correct = pred==self.truth
                scores[f'{arm}-{lock}'] = dict(sha=graph['sha'],sign=head,errors=loss,answers=pred.tolist(),
                    hits=int(correct.sum()),last=int(correct[:,-1].sum()),complete=int(correct.all(1).sum()),
                    loss=int(abs(pred-self.truth).sum()))
        plan = self.src['models'][str(n)]
        prior = plan['stats']
        z = terminals(plan['trees'],prior['signs'],self.goals)
        check(np.any((z==self.truth[:,-1]).all(1)),'actual behavior absent')
        chosen = plan['forecast']['first']
        equal(z[chosen].tolist(),[r[-1] for r in scores[f'pool-{n}']['answers']],'pooled deployment')
        return dict(scores=scores,bound=dict(score(z,prior['masses']),chosen=chosen),
                    truth=sha(self.truth.tolist()),lock=sha(self.src))


def cost(a,expected):
    check(set(a)==set(expected)|{'peak'} and type(a['peak']) is int and a['peak']>0,'meter fields')
    def cpu(o):
        if type(o) is dict:
            return sum(map(cpu,o.values()))
        check(type(o) is list and len(o)==2 and
              all(type(t) in (float,int) and 0<=t<math.inf for t in o),'elapsed fields')
        return o[0]
    return sum(cpu(a[k]) for k in expected)


def cost_fit(b,d,k):
    fields = ['16','32']
    if d=='active':
        fields.extend(f'lot{i}' for i in range(1,33))
        fields.extend(label+n for n in MENUS for label in ('fit','offers'))
    else:
        fields.append('reload' if d=='dense' else 'acquire')
    for n in ('16','32'):
        names = {'repair','support','pool','freeze'}
        if d=='active' and k in v.KINDS[3:]:
            names.add('extended')
        if d!='active' or n=='32':
            names.add('base')
        check(set(b[n])==names,'solver charges')
    return cost(b,fields)


def audit(folder):
    counts = defaultdict(Counter)
    totals = defaultdict(lambda:defaultdict(lambda:np.zeros(6,dtype=np.int64)))
    posterior = defaultdict(Counter)
    discrepancies = []
    stamps,cpu = {},Counter()
    mock = np.random.default_rng(14696350).integers(-3,4,size=(2048,13,6),dtype=np.int64)
    for d in DESIGNS:
        for stage in ('fit','16','32'):
            lock = v.read(folder/stage/d/'key')
            check(sha(lock)==LOCK,'pilot source commitment')
            for filename in ('intervals/probes.json','lab/intervals.py'):
                check(lock[filename]==sha((v.ROOT/filename).read_bytes()),'shared inputs')
        for g in range(16):
            for k in v.KINDS:
                key = d+f'/{g}-{k}.json'
                src,b = v.read(folder/'fit'/key)
                cpu['fit'] += cost_fit(b,d,k)
                case = Case(g,k,d,src,counts[d])
                if d=='dense' and (folder/'visibility').exists():
                    equal(v.read(folder/'visibility'/f'{g}-{k}.json')[0]['dense'],src['tape'],
                          'dense transcript reuse')
                case.fit(mock)
                counts[d]['distinct_bodies'] += len(case.store)
                group = d+'/'+('control' if k in v.KINDS[:3] else k)
                for n in CAPS:
                    data,bills = v.read(folder/str(n)/key)
                    expected = case.grades(n)
                    equal(data,expected,'grade '+key)
                    cpu[str(n)] += cost(bills,['reference','bound',*data['scores']])
                    stamps[str(n)+'/'+key] = sha(data)
                    for label,r in data['scores'].items():
                        missed = min(r['errors'])>0
                        totals[group][f'{label}/{n}'] += [r['last'],r['hits'],r['complete'],r['loss'],
                                                          int(missed),int(not missed and r['last']<128)]
                        if n==32 and label.endswith('-16'):
                            prior = early[label]
                            counts[d]['sign_changes'] += int(r['sign']!=prior['sign'])
                            check(prior['sha']==r['sha'],'refit changed executable')
                    if n==16:
                        early = data['scores']
                    bound = data['bound']
                    perf = posterior[f'{d}/{n}']
                    perf['unanimous'] += bound['unanimous']
                    perf['ceiling'] += Fraction(bound['ceiling'],bound['denominator'])
                    for name in ('first','chosen'):
                        perf[name] += Fraction(bound['utility'][bound[name]],bound['denominator'])
                    if bound['unanimous']<128:
                        discrepancies.append([d,g,k,n,len(bound['utility']),bound['unanimous']])
    return dict(receipts=sha(stamps),counts=counts,recorded_cpu={k:round(f,6) for k,f in cpu.items()},
                conditional={d:{k:(z if k=='unanimous' else str(z/80)) for k,z in r.items()}
                             for d,r in posterior.items()},
                ambiguous=discrepancies,fields=['last','hits','complete','loss','fit_miss','fit_exact_last_miss'],
                scores={g:{a:z.tolist() for a,z in r.items()} for g,r in totals.items()})


if __name__=='__main__':
    f = Path(sys.argv[1]) if len(sys.argv)>1 else v.ROOT/'intervals/.cache'
    print(v.canonical(audit(f)).decode())
