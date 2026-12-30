"""Independent post-hoc reconstruction of both 55913f2c development revisions."""
import json
from hashlib import sha256
from pathlib import Path
from random import Random
import numpy as np

if __package__:
    from . import live_check as c
else:
    import live_check as c

r = c.r
DESIGN = np.unpackbits(np.frombuffer(b''.join(r.eval_bits(x,r.design()).to_bytes(16,'little')
            for x in r.LIB),dtype=np.uint8),bitorder='little').reshape(len(r.LIB),128)


def marginals(row):
    g = row['group']
    rng = Random(217002+g)
    support,tested,counts = [],0,np.ones((7,6))
    for j in range(48):
        spec = r.LIB[rng.choice(c.SMALL['practice'][6:])]
        words = [[rng.choice((0,63)) for _ in range(7)]+[63*(i%2)] for i in range(8)]
        menu = r.menu(10000+g,j)
        words += menu[:2*(j%4)]+menu[8:]+r.menu(30510+g,j)
        packed = r.bitmap(words)
        y = r.eval_bits(spec,packed)
        r.check(0<y<2**len(words)-1,'training orientation')
        valid = [s for s,polarity in r.exact(packed,y,len(words)) if s[4]>=0]
        support.append(len(valid))
        tested += 8100*len(words)
        for i,col in enumerate(zip(*valid)):
            counts[i] += np.bincount(col,minlength=6)/len(valid)
    mass = counts/counts.sum(1)[:,None]
    r.check(support==row['support'] and tested==row['tested'],'marginal work')
    r.check(mass.tolist()==row['mass'],'marginal prior')
    return mass


def paid(row):
    seed = row['tape']
    rng = Random(918652+seed)
    words = [[rng.choice((0,63)) for _ in range(7)]+[63*(i%2)] for i in range(8)]
    words += [r.menu(seed,i)[j] for i,j in enumerate(row['choices'])]
    return list(zip(words,row['replies'],strict=True))


def mask(data):
    words,labels = zip(*data)
    return c.response(r.bitmap(words),c.ALL),sum(y<<j for j,y in enumerate(labels))


def order(ids,flips,mass):
    dynamic = ids>=6
    weights = np.ones(len(ids))
    for j in range(7):
        weights[dynamic] *= mass[j,c.SPEC[ids[dynamic],j]]
    weights[~dynamic] = max(1e-12,weights[dynamic].max(initial=0.))
    weights /= weights.sum()
    forecast = DESIGN[ids]^flips[:,None].astype(np.uint8)
    avg = weights@forecast
    loss = np.square(forecast-avg).mean(1)
    # Every compatible raw projection has precedence, in index order.
    chosen = np.argsort(np.where(dynamic,loss,-1),kind='stable')
    return ids[chosen[:8]].tolist(),weights,forecast,avg


def pick(data,mass):
    bits,y = mask(data)
    support = c.ALL[(bits==y)|(bits==(y^((1<<len(data))-1)))]
    bank = order(support,bits[support]!=y,mass)[0]
    return list(r.LIB[bank[0]])


def acquire(row,out,mass,alternative=False):
    data = paid(row)[:8]
    bits,labels = mask(data)
    ids = c.ALL
    steps = DESIGN.size+8*len(ids)
    snaps,history = {},[]
    for n in range(8,33):
        valid = (bits==labels)|(bits==(labels^(2**n-1)))
        bits,ids = bits[valid],ids[valid]
        flips = bits!=labels
        bank,weights,test,prior = order(ids,flips,mass)
        if n in (8,12,16,24,32):
            snaps[n] = [bank[0],len(ids),steps]
        if n==32:
            break
        menu = r.menu(row['tape'],n-8)
        proposals = c.response(r.bitmap(menu),ids)
        votes = ((proposals[:,None]>>np.arange(32,dtype=np.uint64))&1).astype(np.uint8)
        votes ^= flips[:,None].astype(np.uint8)
        steps += votes.size
        r.check(steps<=10_000_000 and DESIGN.size+len(ids)*(n+128+64)<64_000_000,'envelope')
        if alternative:
            p = votes.mean(0)
            value = np.minimum(p,1-p)
        else:
            # Joint probability that a proposal and a reference response are one.
            # Split expected minority mass by both possible replies.
            one = weights@votes
            joint = (votes.T*weights)@test
            part1 = np.minimum(joint,one[:,None]-joint)
            part0 = np.minimum(prior-joint,1-one[:,None]-prior+joint)
            value = np.minimum(prior,1-prior).mean()-(part0+part1).mean(1)
        j = int(value.argmax())
        words,answers = zip(*data)
        event = [j,float(value[j]),float(votes[:,j].mean()),bank[0],bank,
                 c.sha([words,answers,bank,value.tolist()])]
        if not alternative:
            r.check(event==out['pre'][n-8],f'commitment {n}')
        history.append(event)
        x = menu[j]
        y = r.host(r.bind(row['group'],row['side']),row['kind'],x)
        bits |= ((proposals>>j)&1)<<n
        labels |= y<<n
        data.append((x,y))
    if alternative:
        r.check(out['other_choices']==[w for w,y in data[8:]],'information tape')
        trees = {'chosen':list(r.LIB[snaps[16][0]])}
        scores = grade(row,trees,data[:16])['score']
        r.check(out['other']==scores['chosen'],'information grade')
    else:
        r.check(out['labels']==[y for _,y in data] and out['units']==320,'receipts')
        r.check(out['live']==out['identity']==c.sha([data,snaps,history]),'identity')
        r.check(out['snaps']=={str(k):v for k,v in snaps.items()} and len(out['pre'])==24,'prefix')
    return data,steps


def grade(row,trees,data):
    return c.grades(trees,data,r.bind(row['group'],row['side']),row['kind'],row['group'])


def rerank(row,out,mass):
    rows = paid(row)
    altered = dict(learned=mass,uniform=np.ones_like(mass),contact=np.ones_like(mass),
                   shuffle=np.roll(mass,1,axis=1))
    altered['contact'][3,0] = 1e6
    for n in (16,32):
        data = rows[:n]
        current = {key:pick(data,p) for key,p in altered.items()}
        if n==16:
            fixed = current
        fragment = dict(latch=(0,0,0),reset=(1,1,0)).get(row['kind'],(-1,)*3)
        possible = c.ALL[(c.SPEC[:,4:]==fragment).all(1)]
        bits,y = mask(data)
        i = c.fit(bits[possible],y,n)[0].argmin()
        models = dict(fixed,ceiling=list(r.LIB[possible[i]]))
        models.update({'new_'+k:v for k,v in current.items()})
        r.check(out[str(n)]==dict(trees=models,score=grade(row,models,data)['score']),f'rank {n}')


def controls(row,out,data,prior,mass,units):
    live = list(r.LIB[out['snaps']['16'][0]])
    trees = dict(live=live,identity=live,disabled=list(r.LIB[0]))
    work = dict(live=units,identity=units)
    for n in (16,32):
        bits,y = mask(data[:n])
        modes = ('pooled','best','conventional') if n==32 else (
            'start library pooled restart reorder enumerate random conventional practice best'.split())
        for mode in modes:
            key = mode+('32' if n==32 else '')
            trees[key],work[key] = c.fresh(bits,y,n,prior,mode)
        if n==16:
            for name,weight in [('first',prior['rank']),('scrambled',prior['shuffle']),
                                ('untrained',[0]*17)]:
                bank,work[name] = [],8*len(bits)
                for j in range(8,17):
                    x,y0 = bits%(1<<j),y%(1<<j)
                    if bank:
                        work[name] += len(ids)
                    ids = c.ALL[(x==y0)|(x==(y0^(2**j-1)))]
                    values = c.rank(ids,x[ids],y0,j,weight,bank)
                    bank = ids[np.argsort(-values,kind='stable')[:8]].tolist()
                trees[name] = list(r.LIB[bank[0]])
        else:
            trees['revision'] = list(r.LIB[out['snaps']['32'][0]])
        key = 'recomputed'+('32' if n==32 else '')
        trees[key] = pick(data[:n],mass)
        work[key] = len(bits)*(128+n)
        r.check(trees[key]==trees['live' if n==16 else 'revision'],'exact pooling')
        vm = grade(row,dict(trees,cut=live,sham=live,restore=live),data[:n])
        r.check(out['caps'][str(n)]==dict(vm=vm['outputs']['live'],score=vm['score']),f'caps {n}')
    r.check(trees==out['programs'],'controls')
    r.check(work==out['cost'] and max(work.values())<=10_000_000,'work')


def transfer(row,other,follow,label):
    def chosen(z):
        return z['ask']['programs']['live'] if label=='ask' else z['rank']['16']['trees']['learned']
    c.donation(dict(row,trees=dict(live=chosen(follow)),transfer=follow[label]['reuse']),
               dict(trees=dict(live=chosen(other))))


def totals(subset):
    def total(items):
        return {key:sum(v[key] for v in items) for key in items[0]}
    res = dict(other16=sum(v['ask']['other'] for v in subset))
    for n in ('16','32'):
        res['ask'+n] = total([v['ask']['caps'][n]['score'] for v in subset])
        res['rank'+n] = total([v['rank'][n]['score'] for v in subset])
        res['singletons'+n] = sum(v['ask']['snaps'][n][1]==1 for v in subset)
    for name in ('rank','ask'):
        res[name+'_transfer'] = total([v[name]['reuse']['score'] for v in subset])
    return res


def verify():
    files = {k:Path('interlock',k+'.jsonl').read_bytes() for k in ('training','rows','priors','follow')}
    ds = {k:list(map(json.loads,v.splitlines())) for k,v in files.items()}
    signatures = {k:sha256(v).hexdigest() for k,v in files.items()}
    r.check(signatures['rows']=='7ec7efce7d9c5826b49d99c89163fcfb2eda0357ce257ce7270b906b00498b06',
            'unreviewed source')
    practice = {p['history']:p for p in ds['training']}
    c.member(ds['rows'],practice)
    def keys(rows):
        return [(q['group'],q['kind'],q['side']) for q in rows]
    r.check(keys(ds['follow'])==keys(ds['rows']),'membership')
    r.check([v['group'] for v in ds['priors']]==list(c.GROUPS),'prior order')
    priors = {p['group']:marginals(p) for p in ds['priors']}
    bill = dict(practice=sum(v['tested'] for v in ds['priors']),live=0,information=0,
                charge_per_buyer=0,rebind=0)
    for i,(row,follow) in enumerate(zip(ds['rows'],ds['follow'],strict=True)):
        mass = priors[row['group']]
        rerank(row,follow['rank'],mass)
        out = follow['ask']
        data,units = acquire(row,out,mass)
        bill['live'] += units
        bill['charge_per_buyer'] += out['units']
        bill['information'] += acquire(row,out,mass,True)[1]
        controls(row,out,data,practice[row['group']],mass,units)
        other = ds['follow'][i+1 if i%4==0 else i-i%4]
        for key in ('rank','ask'):
            transfer(row,other,follow,key)
            bill['rebind'] += sum(follow[key]['reuse']['work'].values())
    return dict(signature=signatures,bill=bill,groups=len(priors),
                by_kind={k:totals([q for q in ds['follow'] if q['kind']==k]) for k in r.CLASSES})


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
