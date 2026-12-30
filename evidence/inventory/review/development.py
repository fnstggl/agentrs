"""Independent reconstruction of the 0e2988ca equipment study, using reader.py."""
from functools import lru_cache
from itertools import product
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import numpy as np

if __package__:
    from . import reader as r
else:
    import reader as r

GROUPS = range(20,28)
BUDGETS = (100,1000,10000)
RNG = np.random.default_rng(77631)
MAP,BIAS = RNG.normal(size=(16,128)),RNG.normal(size=(1,128))
MEMBERS = (r.MASKS[:,None]>>np.arange(8))&1


def episode(g,j):
    # Counterfactual: omitting slot k fails iff the required mask includes k.
    env = Random(56000+3*(900000+g*10000+j))
    common = env.randrange(8)
    free = [i for i in range(8) if i!=common]
    size = 1 if j%4<2 else 3
    plant = [sum(1<<k for k in [common,*env.sample(free,size)]) for _ in range(5)]
    rng = Random(762111+g*10000+j)
    n = rng.randint(1,24)
    tape = []
    for _ in range(n):
        i = rng.randrange(5)
        removed = sum(1<<k for k in rng.sample(range(8),rng.randint(1,3)))
        tape.append([i,255-removed,int(not (plant[i]&removed))])
    targets = [m>>k&1 for m in plant for k in range(8)]
    return tape+[[-1,0,0]]*(24-n),targets,n+40


def features(batch):
    array = np.array(batch)
    missing = ((255-array[:,:,1])[:,:,None]>>np.arange(8))&1
    asked = (array[:,:,0,None]==np.arange(5)).astype(np.int64)
    passed = asked*array[:,:,2,None]
    failed = asked-passed
    count = lambda x:np.einsum('bni,bnk->bik',x,missing)
    absent,miss = count(passed),count(failed)
    unique = count(failed*(missing.sum(2,keepdims=True)==1))
    keep = (absent==0)
    terms = [asked.sum(1)[:,:,None],passed.sum(1)[:,:,None],absent,miss,unique,keep,
             keep*miss,miss/failed.sum(1)[:,:,None].clip(min=1)]
    local = np.stack(np.broadcast_arrays(*terms),axis=3)
    peer = (local.sum(1,keepdims=True)-local)/4
    return np.concatenate([local,peer],axis=3).reshape(-1,16)


def expand(features,peer=True):
    z = features.copy()
    if not peer:
        z[:,8:] = 0
    return np.tanh((z@MAP)*.28+BIAS)


def training(group,records):
    shuffle = np.random.default_rng(89715+group)
    grams = {k:np.eye(128) for k in ('live','solo','shuffle')}
    sums = {k:np.zeros(128) for k in grams}
    paid = 0
    for start in range(0,10000,100):
        batch = [episode(group,j) for j in range(start,start+100)]
        data,y,cost = zip(*batch)
        paid += sum(cost)
        z = features(data)
        full = expand(z)
        y = np.array(y,float).ravel()
        for k in grams:
            x = full if k!='solo' else expand(z,False)
            grams[k] += x.T@x
            sums[k] += x.T@(shuffle.permutation(y) if k=='shuffle' else y)
        if start+100 in BUDGETS:
            expected = records[start+100]
            r.check(expected['last']==r.sha(batch),'practice examples')
            r.check(expected['price']==14*paid and expected['tests']==paid,'practice price')
            fitted = {k:np.linalg.solve(grams[k],sums[k]).tolist() for k in grams}
            r.check(expected['weights']==fitted,'ridge coefficients')


def score(data,weight,peer=True):
    flip = data[0][1][0]
    inputs = [[i,m,x^flip] for (i,m,_),(x,y) in data[8:]] or [[-1,0,0]]
    return (expand(features([inputs]),peer)@weight).reshape(5,8)


def read_training():
    train = list(map(json.loads,Path('inventory/practice.jsonl').read_bytes().splitlines()))
    r.check([(x['group'],x['n']) for x in train]==list(product(GROUPS,BUDGETS)),'practice order')
    return {h:{x['n']:x for x in train if x['group']==h} for h in GROUPS}


def select(state,score,reverse=False,scalar=False):
    groups,counts,_ = state
    if counts[-1]:
        return r.OLD
    values = score@MEMBERS.T
    options = []
    for j,local in enumerate(groups):
        if not counts[j]:
            continue
        chosen = []
        for i,possible in enumerate(local):
            if scalar:
                def val(a):
                    return sum(score[i,k] for k in range(8) if r.TRIPLES[a]>>k&1)
            else:
                val = values[i].__getitem__
            k = max(reversed(possible) if reverse else possible,key=val)
            chosen.append((val(k),r.TRIPLES[k]))
        options.append((sum(v for v,m in chosen),tuple(m for v,m in chosen)+(2*j//len(groups),)))
    return max(reversed(options) if reverse else options,key=lambda x:x[0])[1]


def active(row,weights):
    # Independently check all questions and response probabilities. The
    # original binary64 probabilities are retained for commitment verification.
    data = row['rows']
    r.check(len(row['pre'])==24,'pre length')
    traces = [[a,p,r.sha(data[:n])] for n,(a,p,t,h) in enumerate(row['pre'],8)]
    case = dict(policy='shared',forecast=traces,rows=data,price=row['charge'])
    spec,flip = r.law(row['group'],row['kind'])
    r.replay(case,spec,flip)
    for n,(_,_,tree,h) in enumerate(row['pre'],8):
        features = score(data[:n],weights)
        r.check(h==r.sha([data[:n],features.tolist()]),f'commitment {n}')
        r.check(tree==list(select(r.posterior(data[:n],True),features)),f'proposal {n}')
    r.check(row['replay']==row['original']==r.sha([data,row['pre']]),'identity')
    return data


@lru_cache(None)
def artifact(spec,op):
    ops = [['input'],['constant',0],['constant',1],*[['read',j] for j in range(8)]]
    def mux(u,v,w):
        node = len(ops)
        ops.extend([['compare',u,2],['select',node,v,w]])
        return node+1
    future = []
    for i in range(8):
        table = [x>>i&1 for x in range(256)]
        ops.append(['gather',0,table+[0]*5+table])
        future.append(mux(len(ops)-1,2,3+i))
    out = 1
    for station,m in enumerate(spec[:5]):
        need = [k for k in range(8) if m>>k&1]
        test = 2
        for position,j in enumerate(need):
            u = j+3
            if op and position==2:
                u = len(ops)
                ops.append(['read',j if op=='sham' else need[0]])
            test = mux(u,test,1)
        event = len(ops)
        ops.extend([['constant',station+256],['compare',0,event],['select',event+1,test,1],
                    ['combine',out,event+2]])
        out = event+3
        if spec[5]:
            for j in need:
                future[j] = mux(event+2,1,future[j])
    ops.extend([['write',j,v] for j,v in enumerate(future)])
    r.check(len(ops)<=180,'nodes')
    return r.sha(dict(initial=[0]*8,nodes=ops,out=out)),len(ops)


def output(spec,op,data,goals):
    signature,nodes = artifact(spec,op)
    reduced = list(spec)
    if op=='cut':
        for i,m in enumerate(spec[:5]):
            if m.bit_count()==3:
                reduced[i] ^= 1<<(m.bit_length()-1)
    # On unrefilled repeats any successful depleted job loses at least one
    # tested tool. On mixed trajectories consumption retains all original writes.
    fit = [0,0]
    for a,ys in data:
        for b,y in zip(r.answer(reduced,a),ys):
            fit[b] += 2*y-1
    head = [int(v>0) for v in fit]
    packed = 0
    for j,word in enumerate(goals):
        stock = 0
        for m,i in zip(word[::2],word[1::2]):
            stock |= m
            hit = int(stock&reduced[i]==reduced[i])
            if hit and spec[5]:
                stock &= ~spec[i]
        packed |= head[hit]<<j
    return [signature,head,packed,nodes*(4*len(data)+6*len(goals))]


def compare(row,report,models,data):
    goals = r.words(533000+2*row['group'])
    spec,flip = r.law(row['group'],row['kind'])
    gold = r.prediction(spec,goals)^(((1<<128)-1) if flip else 0)
    r.check(report['gold']==gold,'goal')
    raw = {k:output(t,k if k in ('cut','sham') else '',data,goals) for k,t in models.items()}
    scores = {k:128-(v[2]^gold).bit_count() for k,v in raw.items()}
    r.check(raw==report['outputs'],'artifact or output')
    r.check(scores==report['score'],'grade')


def inspect(row,records):
    w = records[10000]['weights']['live']
    h,k = row['group'],row['kind']
    spec,flip = r.law(h,k)
    data = active(row,w)
    first = tuple(row['pre'][8][2])
    trees = dict(start=r.OLD,identity=first,live=first)
    design = r.words(8857)
    sizes = []
    for n in (16,32):
        suffix = '' if n==16 else '32'
        seen = data[:n]
        slots = score(seen,w)
        r.check(slots.tolist()==row['slots'][str(n)],'activations')
        joint = r.posterior(seen,True)
        local = r.posterior(seen,False)
        if k in r.KINDS[:2]:
            sizes.append(r.distinct(joint))
        trees['strong'+suffix] = r.stronger(joint)
        for key,z in (('independent',local),('medoid',joint)):
            candidates = r.draws(z)
            trees[key+suffix] = r.OLD if z[1][-1] else candidates[r.medoid(candidates,design)]
        trees['reorder'+suffix] = select(joint,slots,reverse=True)
        trees['pooled'+suffix] = select(joint,slots,scalar=True)
        if n==16:
            for key,size,kind in [('p100',100,'live'),('p1000',1000,'live'),
                                  ('shuffle',10000,'shuffle'),('solo',10000,'solo')]:
                val = score(seen,records[size]['weights'][kind],kind!='solo')
                trees[key] = select(joint,val)
            trees.update(zero=select(joint,slots*0),random=candidates[0],local=select(local,slots))
        else:
            trees['revision'] = select(joint,slots)
            old = data[:16]*2
            trees['replay_old'] = select(r.posterior(old,True),score(old,w))
        for key,tree in trees.items():
            r.check(list(tree)==row['trees'][key],f'control {key}')
        compare(row,row['caps'][str(n)],dict(trees,cut=first,sham=first,restore=first,witness=spec),seen)
    r.check(set(trees)==set(row['trees']) and set(row['other'])=={'local','blind'},'rivals')
    for policy,v in row['other'].items():
        alt = r.replay(dict(policy=policy,price=v['charge'],rows=v['data'],forecast=v['pre']),spec,flip)
        state = r.posterior(alt[:16],True)
        models = dict(learner=select(state,score(alt[:16],w)),strong=r.stronger(state))
        compare(row,v,models,alt[:16])
    return sizes


def aggregate(rows,sizes):
    out = dict(distinct=sizes)
    for n in ('16','32'):
        scores = [x['caps'][n]['score'] for x in rows]
        out[n] = {k:sum(s[k] for s in scores) for k in scores[0]}
    out['pooled_ties'] = sum(x['trees']['live']==x['trees']['pooled'] for x in rows)
    out['revision_ties'] = sum(x['trees']['revision']==x['trees']['pooled32'] for x in rows)
    for buyer in ('blind','local'):
        out[buyer] = {k:sum(v['other'][buyer]['score'][k] for v in rows) for k in ('learner','strong')}
    return out


def verify():
    practice = read_training()
    for h,p in practice.items():
        training(h,p)
    raw = Path('inventory/rows.jsonl').read_bytes()
    rows = list(map(json.loads,raw.splitlines()))
    r.check([(v['group'],v['kind']) for v in rows]==list(product(GROUPS,r.KINDS)),'membership')
    sizes = [inspect(row,practice[row['group']]) for row in rows]
    paid = sum(p[10000]['price'] for p in practice.values())
    by_kind = {k:aggregate(rows[i::4],sizes[i::4]) for i,k in enumerate(r.KINDS)}
    return dict(practice_sha=sha256(Path('inventory/practice.jsonl').read_bytes()).hexdigest(),
                data_sha=sha256(raw).hexdigest(),practice_units=paid,by_kind=by_kind,
                buyer_units=sum(x['charge'] for x in rows))


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
