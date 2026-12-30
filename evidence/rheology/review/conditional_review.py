"""Independent conditional projection reconstruction on the recorded primary tapes."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import base64
import json
import lzma
import numpy as np

if __package__:
    from . import deployed as d, neural_review as n
else:
    import deployed as d, neural_review as n

check = d.check
r = d.r
METHODS = ('conditional','measured','uniform','exchange','reverse_order','analytic','disabled',
           'shuffle','flat','zero','hundred','thousand')


def biased(x,y,ids,p):
    # Positive regression with posterior-biased entry scores. The prior
    # affects entry only, never the least-squares fit on the selected face.
    data = x[:,ids]
    norm = np.linalg.norm(data,axis=0)
    support = []
    coef = np.empty(0)
    for _ in range(48):
        residual = y-data[:,support]@coef if support else y
        scores = (data.T@residual)*(.05+p[ids])/norm
        scores[support] = -np.inf
        j = int(scores.argmax())
        if scores[j]<1e-9 or len(support)==16:
            break
        support.append(j)
        coef = np.append(coef,0.)
        while support:
            a = data[:,support]
            optimum = np.linalg.solve(a.T@a+np.eye(len(support))*.0001,a.T@y)
            remove = optimum<=0
            if not remove.any():
                coef = optimum
                break
            step = min(coef[remove]/(coef[remove]-optimum[remove]).clip(min=1e-16))
            coef += step*(optimum-coef)
            support = [i for v,i in zip(coef,support) if v>1e-10]
            coef = coef[coef>1e-10]
    return [[int(ids[i]),float(v)] for i,v in zip(support,coef) if v>1e-9] or [[568,1.]]


def baseline(x,y,p,method):
    if max(abs(x[:,-1]-y))<=.000501:
        return [[568,1.]]
    if method=='mass':
        return r.solve(x,y,np.argsort(-p,kind='stable')[:16],1e-7,True)
    a = d.public()[0]
    targets = a@p
    fits = [r.solve(np.vstack([w*x,a]),np.r_[w*y,targets],np.arange(568),.00001,True)
            for w in (1.,4.,16.)]
    if method!='pooled':
        return fits[1]
    fits.extend(biased(x,y,ids,p) for ids in (np.arange(468),np.arange(468,568)))
    def loss(z):
        w = r.vector(z)
        return 12*np.mean(np.square(x@w-y))+np.mean(np.square(a@(w-p)))
    return min(fits,key=loss)


def posterior(row,nets,budget,key):
    prefix = d.selection_inputs(row['paid'][:budget],key)
    x,y = n.decode(prefix)
    if key in ('analytic','disabled'):
        proposal,p = d.control(x,y,key)
    else:
        p = n.estimate(nets.get(key,nets['live']),x,y)
        proposal = baseline(x,y,p,key)
    tag = key if budget==16 else key+'32'
    check(sha256(p.tobytes()).hexdigest()==row['bill'][tag]['posterior'],'original neural digest')
    check(proposal==row['specs'][tag],'original proposal')
    caps = row['caps'][str(budget)]
    raw = row['paid']
    dense = n.dense(p,d.both(r.goals(row['group']))/d.f.SCALE,raw[0][1],raw[1][1],caps['gold'])
    check(dense==caps['dense'][tag] and dense==row['caps']['32']['dense'][tag],'original dense')
    return x,y,p,proposal


def project(x,y,p,method):
    if max(abs(x[:,-1]-y))<=.000501:
        return [[568,1.]]
    ids = np.arange(468) if p[:468].sum()>=.5 else np.arange(468,568)
    if method=='measured':
        return r.solve(x,y,ids,.000001,True)
    weight = np.ones(len(ids)) if method=='uniform' else p[ids]
    a = d.public()[0]
    matrix = np.vstack((4*x,a))
    target = np.r_[4*y,a[:,ids]@(weight/weight.sum())]
    result = r.solve(matrix,target,ids,.00001,True)
    if method!='exchange':
        return result
    # Evaluate the whole one-slot substitution loss before refitting.
    bank = matrix[:,ids]
    norm = np.square(bank).sum(0)
    for _ in range(3):
        w = r.vector(result)
        active = [i for i,v in result]
        residual = matrix@w-target
        old = residual@residual
        removed = residual[:,None]-matrix[:,active]*w[active]
        added = 2*(removed.T@bank)*w[active,None]+w[active,None]**2*norm
        scores = np.square(removed).sum(0)[:,None]+added
        scores[:,np.isin(ids,active)] = np.inf
        i,j = divmod(int(scores.argmin()),len(ids))
        if scores[i,j]>=old:
            break
        active[i] = int(ids[j])
        next_fit = r.solve(matrix,target,np.array(active),.00001,True)
        if np.square(matrix@r.vector(next_fit)-target).sum()>=old:
            break
        result = next_fit
    return result


def inspect(row,q,nets):
    h,k = row['group'],row['kind']
    check((h,k,r.sha(row['paid']))==(q['group'],q['kind'],q['paid']),'paired tape')
    words,values = zip(*row['paid'])
    paid = d.f.values(words)
    goals = r.goals(h)
    held = d.both(goals)
    truth = r.readings(r.device(h,k),held)
    graphs,charges,tallies,masses = {},Counter(),Counter(),{}
    target = d.select_register(q['specs']['conditional'])
    check(target==q['target'],'target')
    for budget in (16,32):
        cap = str(budget)
        req = q['caps'][cap]
        check(req['gold']==truth.tolist(),'truth')
        suffix = '' if budget==16 else '32'
        posterior(row,nets,budget,'mass')
        posterior(row,nets,budget,'pooled')
        inputs = {}
        for method in METHODS:
            original = 'live' if method in METHODS[:4] else method
            if original not in inputs:
                inputs[original] = posterior(row,nets,budget,original)
            x,y,p,orig = inputs[original]
            projection = project(x,y,p,method)
            key = method+suffix
            check(projection==q['specs'][key],'filtered proposal')
            masses[key] = [float(p[:468].sum()),float(r.vector(orig)[:468].sum()),
                           float(r.vector(projection)[:468].sum())]
            stats = q['costs'][key]
            check(stats['snap']==masses[key],'mass')
            check(stats['posterior']==sha256(p.tobytes()).hexdigest(),'posterior')
            size = budget+128
            count = (2*budget+384)*569+360*size
            if method=='exchange':
                count += 3*(16*468+48)*size
            check(stats['words']==count,'work')
            charges[method] += count
            graphs[key] = (projection,'',None)
        if budget==16:
            for aux in ('cut','sham','restore'):
                op = aux if aux!='restore' else ''
                graphs[aux] = (graphs['conditional'][0],op,target if op else None)
        for field in ('outputs','score','mae'):
            check(set(req[field])==set(graphs),'arm count')
        reset = d.f.values([[w[-1]] for w in list(words[:budget])+goals])
        aliases,unique = {},{}
        for key,(spec,op,chosen) in graphs.items():
            out,_ = d.deployment(spec,op,chosen,paid[:budget],held,reset,values[:budget])
            err = abs(truth-out[3])
            check(out==req['outputs'][key] and err.mean()==req['mae'][key]
                  and int(np.count_nonzero(err<=20))==req['score'][key],'deployment')
            if out[0] in unique and key!='restore':
                aliases[key] = unique[out[0]]
            else:
                unique.setdefault(out[0],key)
                tallies['executed_steps'] += out[4]
            tallies['nominal_steps'] += out[4]
            tallies['deployments'] += 1
        check(aliases==req['aliases'],'aliases')
        tallies['aliases'] += len(aliases)
    check(set(q['specs'])==set(q['costs'])==set(masses),'methods')
    check(set(q['caps'])=={'16','32'},'caps')
    max_work = max(charges.values())+row['trace'][-1]['cost']
    check(max_work<=10_000_000,'cumulative cap')
    return tallies,max_work,masses


def verify():
    raw = lzma.decompress(base64.b64decode(Path('rheology/compress.xz.b64').read_bytes().strip(),
                                         validate=True))
    rows = d.archive('live')[0]
    records = list(map(json.loads,raw.splitlines()))
    check(len(records)==len(rows),'count')
    prev,highest,counts = None,0,Counter()
    masses,scores = {},{}
    for row,q in zip(rows,records):
        group,kind = row['group'],row['kind']
        if group!=prev:
            nets = n.networks(group)
            prev = group
        tally,max_work,triples = inspect(row,q,nets)
        highest = max(highest,max_work)
        counts.update(tally)
        for key in ('conditional','conditional32'):
            masses.setdefault(kind+'_'+key,[]).append(triples[key])
        for s in ('16','32'):
            scores.setdefault(kind+'_'+s,Counter()).update(q['caps'][s]['score'])
    # Recheck neural and pooled baselines from the other buyers' tapes.
    others = {b:d.archive(b)[0] for b in r.BUYERS}
    for i,row in enumerate(rows):
        if i%4==0:
            nets = n.networks(row['group'])
        for buyer,budget,key in product(r.BUYERS,(16,32),('live','pooled','analytic')):
            posterior(others[buyer][i],nets,budget,key)
            counts['other_fits'] += 1
    return dict(source=sha256(raw).hexdigest(),counts=counts,rows=len(records),masses=masses,
                max_cumulative=highest,totals=scores)


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
