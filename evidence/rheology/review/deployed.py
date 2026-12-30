"""Independent deployment reconstruction using only the two pilot review modules."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import sys
import numpy as np

if __package__:
    from . import reader as r, physics as f
else:
    import reader as r, physics as f

GROUPS = tuple(range(20,28))
TAPES = dict(zip(GROUPS,Random(2719283).sample(range(100000,200000),8)))
BUYERS = ('live',*r.BUYERS)
MAIN = ('live',*r.ARMS,'integer','zero','hundred','thousand','flat','shuffle',
        'analytic','disabled','reverse_order','pooled','mass')
ALT = ('live','nnls','separate','integer','pooled','analytic')
AUX = ('identity','cut','sham','restore')
LATE = ('replay','neutral','suppress','mutate')
check = f.check


def archive(buyer,local=False):
    if local:
        raw = b''.join(Path(f'rheology/.cache/study-{h}-{k}-{buyer}.json').read_bytes()+b'\n'
                       for h,k in product(GROUPS,r.KINDS))
    else:
        encoded = Path(f'rheology/study-{buyer}.xz.b64').read_bytes().strip()
        raw = lzma.decompress(base64.b64decode(encoded,validate=True))
    rows = list(map(json.loads,raw.splitlines()))
    membership(rows,buyer)
    return rows,sha256(raw).hexdigest()


def membership(rows,buyer):
    check([(v['group'],v['kind'],v['policy']) for v in rows]==list(product(GROUPS,r.KINDS,[buyer])),
          'membership')


def both(words):
    return np.vstack((f.values(words[:64]),f.values(words[64:])))


@lru_cache(None)
def public():
    rng = Random(837293)
    test = [[[rng.randrange(25),rng.randrange(1,4)] for _ in range(n)]
            for n in (10,14) for _ in range(64)]
    return both(test)/f.SCALE,f.design([[w[-1]] for w in test])


def select_register(spec):
    a,b = public()
    weights = r.vector(spec)
    active = np.flatnonzero(weights[:568])
    if not len(active):
        return None
    impact = (np.abs(a-b)*weights).mean(0)
    return int(active[np.argmax(impact[active])])


def purchases(row,law):
    tape,b = row['tape'],row['policy']
    check(tape==TAPES[row['group']],'tape')
    check(len(row['paid'])==32 and len(row['trace'])==30,'receipts')
    words,values = zip(*row['paid'])
    check(words[:2]==(r.ZERO,r.FULL),'anchors')
    check(row['charge']==32*14,'charge')
    live = b=='live'
    count = (2+128*live)*569
    regime = None
    for i,event in enumerate(row['trace']):
        n = i+2
        choice = event['choice']
        options = r.menu(tape)[i]
        count += 48*569
        if b=='special' and i==0:
            options = [r.PROBE]
            count += 569
        check(type(choice) is int and 0<=choice<len(options) and options[choice]==words[n],
              'paid action')
        if live:
            count += 96+48*(n+128)+5*n
            check(set(event)=={'cost','choice','candidate','program','posterior','pred','value'},
                  'neural event')
            check(r.assembly(r.coefficients(event['candidate']))[0]==event['program'],'candidate bytes')
            predicted = f.design([words[n]])[0]@r.vector(event['candidate'])
            check(abs(event['pred'][1]-predicted)<1e-13,'projected prediction')
        check(event['cost']==count,'acquisition bill')
    paid = f.values(words)
    check(tuple(r.readings(law,paid))==values,'readings')
    if live:
        check(row['audit']['hash']==r.sha([row['paid'],row['trace']])
              and row['audit']['words']==count,'replay')
        event = row['trace'][14]
        check(event['candidate']==row['specs']['live'] and
              event['posterior']==row['bill']['live']['posterior'],'checkpoint')
    else:
        check(row['audit'] is None,'alternate audit')
        for i,event in enumerate(row['trace']):
            n = i+2
            options = [r.PROBE] if b=='special' and not i else r.menu(tape)[i]
            x = paid[:n]/f.SCALE
            y = (np.asarray(values[:n])-values[0])/(values[1]-values[0])
            score,votes,proposal = r.select(x,y,f.design(options),regime)
            choice = i%4 if b=='blind' else int(score.argmax())
            check(event['choice']==choice and event['value']==float(score[choice]),'alternate choice')
            check(event['candidate']==proposal and event['pred']==votes[:,choice].tolist(),
                  'alternate forecast')
            if b=='special' and i==0:
                reading = abs(values[2]-values[0])
                regime = 'snap' if reading==0 else 'slide' if reading>=43 else None
    check(row['mode']==regime,'regime')
    return paid,values


def scales(y,a,b):
    # The closest integer to y*d/1000 must map back to y.
    d = np.arange(a,b+1)[:,None]
    return int((np.rint(1000*np.rint(d*y/1000)/d)==y).all(axis=1).sum())


def meter(stat,paid,y):
    n = len(paid)
    if np.array_equal(np.rint(paid[:,-1].astype(float)*1000/24),y):
        check(stat['method']=='static','static decision')
        return n
    branches = stat['branches']
    check(0<=branches<=9000 and 0<=stat['profiles']<=branches,'integer branches')
    check(stat['snap_signatures']==len(np.unique(paid[:,:468].T,axis=0))
          and stat['snap_scales']==scales(y,8,64),'integer screen')
    count = n+(n+192)*568+57*n+branches*n
    if stat['profiles']:
        check(stat['method']=='snap_grouped' and stat['worlds']>=stat['profiles'],'switch method')
        return count+192*(stat['profiles']+936)
    count += 96*n+33*(192+n)
    if stat['snap_scales'] and stat['capped']:
        check(stat['method']=='snap_unresolved','censoring')
        return count
    width = len(np.unique(paid[:,468:568].T,axis=0))
    check(stat['slide_signatures']==width and stat['slide_scales']==scales(y,112,1472),
          'slide screen')
    check(stat['method']==('slide_beam' if stat['slide_hits'] else 'slide_regularized'),
          'slide method')
    check(0<stat['beam']<=8*width*(1+7*24) and stat['beam']%(8*width)==0,'beam bill')
    return count+(1361+stat['beam']+24)*n


def selection_inputs(rows,arm):
    if arm=='replay':
        return rows[:16]+rows[:16]
    if arm=='neutral':
        return rows[:16]+8*rows[:2]
    if arm=='suppress':
        return rows[:24]
    if arm=='mutate':
        return rows[:24]+[[w,1000-v] for w,v in rows[24:]]
    if arm=='reverse_order':
        return rows[:2]+list(reversed(rows[2:]))
    return rows


def control(x,y,arm):
    if arm=='disabled':
        masses = np.r_[np.full(468,.5/468),np.full(100,.5/100),0.]
    else:
        posterior,energy = [],[]
        for z in (x[:,:468],x[:,468:568]):
            prior = z.mean(1)
            covariates = z-prior[:,None]
            kernel = covariates@covariates.T/z.shape[1]+np.eye(len(y))*.001
            delta = y-prior
            solution = np.linalg.solve(kernel,delta)
            energy.append(6.4*(delta@solution)+np.linalg.slogdet(kernel)[1])
            v = (1+covariates.T@solution).clip(min=.0001)
            posterior.append(v/v.sum())
        evidence = np.exp((np.min(energy)-np.asarray(energy))/2)
        a,b = evidence/evidence.sum()
        masses = np.r_[a*posterior[0],b*posterior[1],0.]
    if max(abs(x[:,-1]-y))<=.000501:
        spec = [[568,1.]]
    else:
        reference = public()[0]
        design = np.vstack((x*4,reference))
        target = np.r_[y*4,reference@masses]
        spec = r.solve(design,target,np.arange(568),.00001,True)
    return spec,masses


def verify_fit(row,arm,key,n,paid,labels):
    stat = row['bill'][key]
    prefix = selection_inputs(row['paid'][:n],arm)
    check(stat['input']==r.sha(prefix),'selection input')
    response = np.abs(np.asarray(labels[:n])-labels[0])
    if arm=='integer':
        expected = meter(stat,paid[:n],response)
    else:
        expected = 569*(len(prefix)+256)+312*(len(prefix)+128)
        if arm in r.ARMS:
            proposal = r.fit(paid[:n]/f.SCALE,response/1000,row['mode'],arm)
            check(row['specs'][key]==proposal,'conventional proposal')
        if arm in ('analytic','disabled'):
            proposal,mass = control(paid[:n]/f.SCALE,response/1000,arm)
            check(proposal==row['specs'][key] and sha256(mass.tobytes()).hexdigest()==stat['posterior'],
                  'analytical proposal')
    check(stat['words']==expected,'solver bill')
    return expected


def deployment(spec,op,target,paid,held,reset,labels):
    gains = r.coefficients(spec)
    digest,nodes = r.assembly(gains,op,target)
    # Setting the prior register to zero at every step makes the last
    # command alone determine its terminal value, leaving other cells intact.
    current = np.vstack((paid,held))
    if op=='cut' and target is not None:
        current[:,target] = reset[:,target]
    column = sum(v*current[:,i].astype(np.int64) for i,v in gains).tolist()
    n = len(paid)
    x = column[:n]
    # Centering by sufficient statistics, then one rational rounding.
    sx,sy = sum(x),sum(labels)
    numerator = sum((n*v-sx)*y for v,y in zip(x,labels))
    denom = sum((n*v-sx)*v for v in x)
    slope = numerator/denom if denom else 0.
    intercept = (sy-slope*sx)/n
    def predict(v):
        p = round((sy*denom+numerator*(n*v-sx))/(n*denom)) if denom else round(intercept)
        return max(0,min(p,1000))
    predictions = [predict(v) for v in column[n:]]
    return [digest,intercept,slope,predictions,(n*6+1536)*nodes],column[n:]


def inspect(row):
    h,k,b = [row[s] for s in ('group','kind','policy')]
    main = b=='live'
    law = r.device(h,k)
    paid,labels = purchases(row,law)
    goals = r.goals(h)
    check(len({r.sha(q) for q in goals})==128,'duplicate goals')
    held = both(goals)
    truth = r.readings(law,held).tolist()
    target = select_register(row['specs']['live']) if main else None
    check(target==row['target'],'target')
    expect = ([[i,float(w*f.SCALE[i])] for i,w in law[0]] if k in r.KINDS[:2] else [[568,1.]])
    check(row['specs']['reference']==expect,'reference')
    arms = MAIN if main else ALT
    graphs,bills,dense = {},Counter(),set()
    collisions = 0
    summary = Counter()
    check(set(row['caps'])=={'16','32'},'budgets')
    for n in (16,32):
        req = row['caps'][str(n)]
        check(req['gold']==truth,'truth')
        suffix = '32' if n==32 else ''
        for arm in arms+(LATE if n==32 and main else ()):
            key = arm+suffix
            bills[arm] += verify_fit(row,arm,key,n,paid,labels)
            graphs[key] = (row['specs'][key],'',None)
            if arm not in (*r.ARMS,'integer'):
                dense.add(key)
        if n==16:
            if main:
                for aux in AUX:
                    op = aux if aux in ('cut','sham') else ''
                    graphs[aux] = (row['specs']['live'],op,target if op else None)
            graphs['reference'] = (expect,'',None)
        check(set(req['dense'])==dense,'dense membership')
        for field in ('outputs','score','mae'):
            check(set(req[field])==set(graphs),'arms')
        reset = f.values([[w[-1]] for w in [a[0] for a in row['paid'][:n]]+goals])
        representatives,aliases,states = {},{},{}
        for key,(spec,op,selected) in graphs.items():
            out,z = deployment(spec,op,selected,paid[:n],held,reset,labels[:n])
            digest = out[0]
            if digest in representatives and key not in ('restore','identity'):
                aliases[key] = representatives[digest]
            else:
                representatives.setdefault(digest,key)
            check(out[0]==req['outputs'][key][0],'program')
            check(out[1:3]==req['outputs'][key][1:3],'fresh fit')
            check(out[3]==req['outputs'][key][3],'predictions')
            check(out[4]==req['outputs'][key][4],'VM steps')
            err = abs(np.asarray(out[3])-truth)
            check(int(np.count_nonzero(err<=20))==req['score'][key] and
                  float(err.mean())==req['mae'][key],'endpoint')
            states[key] = z
            summary['deployments'] += 1
            summary['nominal_steps'] += out[4]
            if key not in aliases:
                summary['executed_steps'] += out[4]
        check(aliases==req['aliases'],'aliases')
        check(req['score']['reference']==128,'witness')
        summary['aliases'] += len(aliases)
        if n==16 and main:
            x,z = np.asarray(states['live']),np.asarray(states['cut'])
            t = np.asarray(truth)
            new = (z[:,None]==z)&(x[:,None]!=x)&(abs(t[:,None]-t)>40)
            collisions = int(np.triu(new).sum())
            if target is not None:
                check(req['outputs']['live'][0]!=req['outputs']['cut'][0],'no-op')
            summary['measurable'] = int(np.any(x!=z))
            summary['confusions'] = collisions
            summary['cases_with_confusions'] = int(collisions>0)
    fitted = set(graphs)-set(AUX)-{'reference'}
    check(set(row['specs'])==fitted|{'reference'} and set(row['bill'])==fitted,'spec membership')
    work = max(bills.values())+row['trace'][-1]['cost']
    check(work<=10_000_000,'cumulative cap')
    return summary,work


def verify(local=False):
    summary,hashes,totals,confusions = Counter(),{},{},{}
    max_work = 0
    for buyer in BUYERS:
        rows,hashes[buyer] = archive(buyer,local)
        for row in rows:
            count,work = inspect(row)
            max_work = max(work,max_work)
            k = row['kind']
            if buyer=='live':
                confusions.setdefault(k,[]).append(count['confusions'])
            summary.update(count)
            summary.update(rows=1,decisions=len(row['trace']),charged=row['charge'],
                           acquisition=row['trace'][-1]['cost'],
                           replayed=row['audit']['words'] if row['audit'] else 0)
            for n in ('16','32'):
                totals.setdefault(f'{buyer}_{k}_{n}',Counter()).update(row['caps'][n]['score'])
    return dict(inputs=hashes,counts=summary,max_cumulative=max_work,confusions=confusions,totals=totals)


if __name__=='__main__':
    check(sys.argv[1:] in ([],['--local']),'usage')
    print(json.dumps(verify(bool(sys.argv[1:])),sort_keys=True))
