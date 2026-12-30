"""Independent utility and edit follow-up check. Reuse is audited separately."""
from functools import reduce
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
import numpy as np

if __package__:
    from . import development as d
else:
    import development as d

r = d.r
DESIGN = r.words(8857)
WIDTH = np.array([i.bit_count() for i in range(256)])
POSSIBLE = np.array([sum(1<<j for j in row) for n in (2,4) for row in combinations(range(8),n)])
FAMILIES = np.array([((POSSIBLE>>j)&1).astype(bool)&(WIDTH[POSSIBLE]==n)
                     for n in (2,4) for j in range(8)])


def evaluate(models,design):
    # Vector of final jobs after replenishment. Clear consumed stock by XOR
    # because every needed slot is present on successful executions.
    a,x,b,y,c,z = np.array(design).T
    take = models[:,5,None].astype(bool)
    actual = lambda stock,i: stock ^ np.where(take&((stock&models[:,i])==models[:,i]),models[:,i],0)
    last = actual(actual(a,x)|b,y)|c
    return (last&models[:,z])==models[:,z]


def features(pool):
    pred = evaluate(pool,DESIGN)
    votes = pred[:128].mean(0)
    gap = np.square(pred-votes)
    masks = pool[:,:5]
    flags = (masks[:,:,None]>>np.arange(8))&1
    dev = np.square(flags-flags[:128].mean(0)).mean(2)
    overlap = np.array([WIDTH[masks[:,i]&masks[:,j]] for i,j in combinations(range(5),2)]).T
    width = WIDTH[masks]
    yes = votes>=.5
    x = np.column_stack((gap.mean(1),gap.max(1),gap.std(1),pred.mean(1),
        (pred&~yes).mean(1),(~pred&yes).mean(1),dev.mean(1),dev.max(1),dev.std(1),
        overlap.mean(1),overlap.std(1),overlap.max(1),WIDTH[np.bitwise_and.reduce(masks,axis=1)],
        width.mean(1),width.std(1),width.max(1)))
    return np.column_stack((x,x*pool[:,5:6],x**2,pool[:,5]))


def edited(data):
    state = r.posterior(data,True)
    pool = r.draws(state)
    if state[1][-1]:
        return True,np.array(pool)
    rng = np.random.default_rng(77736)
    stations = rng.integers(5,size=128)
    bits = rng.integers(8,size=128)
    new = []
    for spec,i,j in zip(pool,stations,bits):
        edit = list(spec)
        edit[i] ^= 1<<int(j)
        if all(r.answer(edit,key,data[0][1][0])==obs for key,obs in data):
            new.append(edit)
    return False,np.array(pool+new)


def rank(data,prior,receipt):
    keep,pool = edited(data)
    x = features(pool)
    vals = x@prior['live']
    logged = dict(size=len(pool),unique=len(set(map(tuple,pool.tolist()))),
                  rejected=0 if keep else 256-len(pool),pool=r.sha(pool.tolist()),
                  scores=r.sha(vals.tolist()),forecast=len(pool)*128*3)
    r.check(receipt==logged,'proposal and score commitment')
    models = {}
    for n,name in ((128,'utility'),(len(pool),'expanded')):
        for prefix,score in [('',x[:n]@prior['live']),('fixed_',-x[:n,0]),
                             ('shuffle_',x[:n]@prior['shuffle'])]:
            models[prefix+name] = r.OLD if keep else tuple(pool[score.argmax()].tolist())
    models['reverse'] = r.OLD if keep else tuple(pool[np.flatnonzero(vals==vals.max())[-1]].tolist())
    return models


def cut(spec,data,goals):
    effective = list(spec)
    for i,m in enumerate(spec[:5]):
        slots = [j for j in range(8) if (m>>j)&1]
        if len(slots)>=3:
            effective[i] -= 1<<slots[2]
    tally = [0,0]
    for key,ys in data:
        for bit,y in zip(r.answer(effective,key),ys):
            tally[bit] += 2*y-1
    fit = [int(t>0) for t in tally]
    packed = 0
    for j,word in enumerate(goals):
        stock = 0
        for m,i in zip(word[::2],word[1::2]):
            stock |= m
            ok = int(stock&effective[i]==effective[i])
            if ok and spec[5]:
                stock &= ~spec[i]
        packed |= fit[ok]<<j
    digest,size = d.artifact(spec,'cut')
    return [digest,fit,packed,size*(4*len(data)+6*len(goals))]


def inspect(row,base,prior):
    h,k = row['group'],row['kind']
    r.check((h,k)==(base['group'],base['kind']),'order')
    r.check(row['early']==row['audit'],'identity')
    data = base['rows']
    trees = {}
    for n,receipt in ((16,'early'),(32,'late')):
        current = rank(data[:n],prior,row[receipt])
        suffix = '' if n==16 else '32'
        r.check(list(current['fixed_utility'])==base['trees']['medoid'+suffix],'fixed medoid')
        trees.update({name+suffix:t for name,t in current.items()})
        main = trees['expanded']
        trees['identity'] = main
        goals = r.words(533000+2*h)
        gold = base['caps'][str(n)]['gold']
        out = {key:d.output(t,'',data[:n],goals) for key,t in trees.items()}
        out.update(cut=cut(main,data[:n],goals),sham=d.output(main,'sham',data[:n],goals),
                   restore=out['expanded'])
        scores = {key:128-(v[2]^gold).bit_count() for key,v in out.items()}
        r.check(dict(outputs=out,gold=gold,score=scores)==row['caps'][str(n)],f'grades {n}')
    r.check({key:list(v) for key,v in trees.items()}==row['trees'],'solver')


def batch(data,rng):
    # Priors over width, mode and common tool are uniform. Each condition
    # has 7^5 or 35^5 latent bindings. Use a common integer denominator.
    viable = np.ones((2,5,len(POSSIBLE)),bool)
    for (i,stock,refill),(a,b) in data:
        viable[:,i] &= ((POSSIBLE&stock)==POSSIBLE)==a
        if not refill and a:
            viable[b,i] = False
    pool = (viable[:,None]&FAMILIES[None,:,None]).reshape(32,5,-1)
    size = pool.sum(2)
    count = size.prod(1)*np.tile(np.repeat([5**5,1],8),2)
    category = rng.choice(32,size=128,p=count/count.sum())
    idx = (rng.random((128,5))*size[category]).astype(int)
    picks = (pool[category].cumsum(2)<=idx[:,:,None]).sum(2)
    return np.column_stack([POSSIBLE[picks],category//16])


def train(h,record):
    rng = Random(66187+h)
    draw = np.random.default_rng(12311+h)
    mix = np.random.default_rng(3394+h)
    gram = np.eye(49)
    rhs = np.zeros((49,2))
    for j in range(1000):
        seed = 2100000+h*1000+j
        env = Random(56000+seed*3)
        common = env.randrange(8)
        rest = [k for k in range(8) if k!=common]
        k = 1 if j%4<2 else 3
        masks = [sum(1<<slot for slot in [common,*env.sample(rest,k)]) for _ in range(5)]
        truth = (*masks,int(j%2==0))
        keys = [[i%5,255*(i%2),1] for i in range(8)]
        for _ in range(8):
            omitted = sum(1<<i for i in rng.sample(range(8),rng.randint(1,3)))
            keys.append([rng.randrange(5),255-omitted,0])
        pool = batch([(key,r.answer(truth,key)) for key in keys],draw)
        design = r.words(533000+2*seed,32)
        gold = r.prediction(truth,design)
        target = np.array([(gold>>i)&1 for i in range(32)])
        scores = (evaluate(pool,design)==target).mean(1)
        scores -= scores.mean()
        x = features(pool)
        x -= x.mean(0)
        gram += x.T@x
        rhs += x.T@np.column_stack([scores,mix.permutation(scores)])
    r.check(np.linalg.solve(gram,rhs).T.tolist()==[record['live'],record['shuffle']],'ridge')
    bill = dict(episodes=1000,bench=16000,mixed=32000,charge=16000*14+32000*29,
                candidate_jobs=128*160*1000)
    r.check(all(record[k]==v for k,v in bill.items()),'practice bill')


def totals(group):
    out = {}
    for n in ('16','32'):
        scores = [x['caps'][n]['score'] for x in group]
        out[n] = {k:sum(s[k] for s in scores) for k in scores[0]}
    plants = [x['trees'] for x in group]
    out['edits'] = sum(t['utility']!=t['expanded'] for t in plants)
    out['same_reverse'] = sum(t['expanded']==t['reverse'] for t in plants)
    out['changed_without_anchor'] = sum(any(m.bit_count()>1 for m in t['expanded'][:5])
             and not reduce(int.__and__,t['expanded'][:5]) for t in plants)
    return out


def verify():
    files = {name:Path('inventory',name+'.jsonl').read_bytes() for name in ('rows','extended','utility')}
    digests = {k:sha256(v).hexdigest() for k,v in files.items()}
    r.check(digests['rows']=='e6e85c834a55237ddabf80bbeee70f689240c21ff75b5a375e3278f03b4911a2',
            'original study')
    base,rows,practice = [list(map(json.loads,raw.splitlines())) for raw in files.values()]
    r.check([p['group'] for p in practice]==list(d.GROUPS),'prior order')
    for p in practice:
        train(p['group'],p)
    for row,source in zip(rows,base,strict=True):
        inspect(row,source,practice[source['group']-20])
    bill = dict(practice_units=sum(v['charge'] for v in practice),
                practice_candidates=sum(v['candidate_jobs'] for v in practice),
                design=sum(row[step]['forecast'] for row in rows for step in ('early','late')),
                replay=sum(row['audit']['forecast'] for row in rows),
                rejected=sum(row[step]['rejected'] for row in rows for step in ('early','late')))
    return dict(digests=digests,bill=bill,by_kind={k:totals(rows[j::4]) for j,k in enumerate(r.KINDS)})


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
