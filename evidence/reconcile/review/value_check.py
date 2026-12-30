"""Independent deployment review of finite-credit exchange matching."""
from collections import Counter,defaultdict
from itertools import product
from math import exp,fsum,log1p
from pathlib import Path
import json
import sys
import numpy as np
from lab.exchange import compile_edit
if __package__:
    from . import coupling_math as m
    from .coupling_deploy import check_mark,direct,execute,KINDS
    from .coupling_training import read,digest,sha,device,draw,pool,signatures
else:
    import coupling_math as m
    from coupling_deploy import check_mark,direct,execute,KINDS
    from coupling_training import read,digest,sha,device,draw,pool,signatures


ARMS = {'zero':0,'after100':100,'after1000':1000,'live':10000,'greedy':10000,
        'single':10000,'shifted':10000}


def histories(folder):
    meta = read(folder/'values/key')
    signatures(meta['source'])
    m.require(meta['base']==digest((folder/'base/active.key').read_bytes()),'source mismatch')
    m.require(len(meta['blocks'])==500,'lesson blocks')
    data = {0:[]}
    prefix = []
    for j,expected in enumerate(meta['blocks']):
        rows = read(folder/f'forced/{j}.json')[0]
        m.require(sha(rows)==expected and [r['i'] for r in rows]==list(range(j*20,j*20+20)),
                  'training commitment')
        for record in rows:
            options = record['selected']
            m.require(len(options)==min(6,record['eligible']),'offer count')
            if not options:
                continue
            raw = [{k:z[k] for k in ('id','odds','conflict','law','flags')} for z in options]
            m.require(sha(raw)==record['before'],'pre-feedback fields')
            for z in options:
                for key in ('net','shifted'):
                    m.require(len(z[key])==33 and z[key][0]==0 and
                              all(abs(d)<=c<=480 and (c+d)%2==0 for d,c in
                                  zip(z[key],z['disagreement'],strict=True)),'label counts')
            prefix.extend(options)
        cutoff = (j+1)*20
        if cutoff in ARMS.values():
            data[cutoff] = list(prefix)
    m.require(meta['counts']=={str(k):len(v) for k,v in data.items()},'experience counts')
    return data


def proposals(spec, reports, paid):
    _,score = m.evidence(spec,reports,paid)
    ids = [i for i in range(len(score)) if score[i]>=-5]
    ranked = sorted(ids,key=lambda i:-score[i])[:6]
    offers = []
    for k in ranked:
        i,j,flags = m.MOVES[k]
        other = [exp(score[h]) for h in range(len(score))
                 if k!=h and {i,j}.intersection(m.MOVES[h][:2])]
        offers.append(dict(id=k,odds=score[k],conflict=log1p(fsum(other)),flags=flags,law=spec[0]))
    return offers,len(ids)


def weight(u,v,single):
    def clip(a):
        return max(-5.,min(float(a),5.))
    r = clip(u['odds'])-clip(v['odds'])
    k = exp(-r*r/2)
    if not single:
        k *= exp(-((u['conflict']-v['conflict'])/1.5)**2/2)
        if u['law'] != v['law']:
            k /= 4
        if u['flags'] != v['flags']:
            k /= 2
    return k


def forecasts(history,offers,arm,reverse=False):
    # Scalar accumulation deliberately avoids the estimator's matrix product.
    examples = history[::-1] if reverse else history
    add = sum if reverse else fsum
    out = []
    for offer in offers:
        w = [weight(offer,v,arm=='single') for v in examples]
        y = 'shifted' if arm=='shifted' else 'net'
        denom = (20+add(w))*480
        out.append([add(k*v[y][t] for k,v in zip(w,examples,strict=True))/denom for t in range(33)])
    return out


def exhaustive(offers,curves,greedy=False):
    candidates = []
    for q,row in zip(offers,curves,strict=True):
        best = row.index(max(row))
        if best:
            candidates.append((row[best],q['id'],best))
    candidates.sort(key=lambda z:-z[0])
    best_total,chosen = 0.,[]
    for include in product((0,1),repeat=len(candidates)):
        used,edits,scores = set(),[],[]
        for take,(v,k,c) in zip(include,candidates,strict=True):
            pair = set(m.MOVES[k][:2])
            if greedy and take != int(pair.isdisjoint(used)):
                break
            if take:
                if not pair.isdisjoint(used):
                    break
                used.update(pair)
                edits.append([k,c])
                scores.append(v)
        else:
            gain = fsum(scores)
            if gain>best_total:
                best_total,chosen = gain,edits
    return chosen,best_total


def decision(spec,edits,rec,query,predictive,labels,flip,cap,cache):
    vm = compile_edit(spec,edits)
    raw = vm.dump()
    code = digest(raw.encode())
    m.require(code==rec['raw'],'program commitment')
    if 'nodes' in rec:
        m.require((rec['nodes'],rec['bytes'])==(len(vm.ops),len(raw.encode())),'bill')
    if code not in cache:
        cache[code] = execute(raw,query)
    guess,_ = direct(spec,edits,query)
    m.require(np.array_equal(guess,cache[code]),'program decisions')
    m.require(set(rec['scores'])==({'16','32'} if cap=='16' else {'32'}),'scores')
    for mark in rec['scores'].values():
        check_mark(mark,guess,flip,labels,predictive)
    return rec['scores'][cap]


def verify(root):
    memory = histories(root)
    count,maximum = Counter(),Counter()
    stats = defaultdict(Counter)
    profiles = []
    for g,kind in product(range(16),KINDS):
        entries = read(root/f'values/{g}-{kind}.json')[0]
        src = read(root/f'base/{g}-{kind}-active.json')[0]
        truth,flip = device(g,kind)
        inputs,source = pool(truth,flip,g)
        m.require(inputs==src['pool'] and all(source[i]==y for i,y in src['paid']),'active reports')
        rows,labels = draw(truth,flip,2806140+g,512)
        query = np.asarray(rows)
        posterior = m.sigmoid(m.columns(truth,query).sum(1)+9*np.log(.4))
        cache = {}
        count['cases'] += 1
        for cap in ('16','32'):
            entry = entries[cap]
            paid = src['paid'][:int(cap)]
            em = src['locks'][cap]['graphs']['em']
            spec = entry['pivot']
            m.require(entry['paid']==sha(paid) and spec==em['spec'] and
                      entry['arms']['zero']['raw']==em['key'],'pivot')
            offers,eligible = proposals(spec,inputs,paid)
            m.require(eligible==entry['eligible'],'screen count')
            for a,b in zip(offers,entry['offers'],strict=True):
                m.require(set(a)==set(b),'descriptor')
                for k in ('law','flags','id'):
                    m.require(a[k]==b[k],'identity')
                for k in ('odds','conflict'):
                    delta = float(abs(a[k]-b[k]))
                    maximum[k] = max(maximum[k],delta)
                    m.require(delta<1e-11,'feature')
            count['offers'] += len(offers)
            count['rejected_by_cap'] += eligible-len(offers)
            count['no_offer'] += int(not offers)
            m.require(set(entry['arms'])==set(ARMS),'all strategies')
            zero = entry['arms']['zero']['scores'][cap]
            for arm,n in ARMS.items():
                record = entry['arms'][arm]
                values = forecasts(memory[n],offers,arm)
                observed = np.asarray(record['values'])
                diff = float(np.max(abs(observed-np.asarray(values)),initial=0))
                maximum['utility'] = max(maximum['utility'],diff)
                m.require(diff<1e-11,'estimated utility')
                choice,gain = exhaustive(offers,values,arm=='greedy')
                m.require(choice==record['choices'] and abs(gain-record['gain'])<1e-11,
                          (g,kind,cap,arm,'matching'))
                count['locked'] += 1
                count['curves'] += len(values)
                count['grades'] += len(record['scores'])
                if arm=='live':
                    reverse = forecasts(memory[n],offers,arm,True)
                    alt,val = exhaustive(offers,reverse)
                    maximum['reverse'] = max(maximum['reverse'],float(abs(val-gain)))
                    m.require(alt==choice and abs(val-gain)<1e-11 and
                              digest(compile_edit(spec,alt).dump().encode())==entry['reversed']==record['raw'],
                              'reverse-order replay')
                    count['reversed'] += 1
                score = decision(spec,choice,record,query,posterior,np.asarray(labels),flip,cap,cache)
                m.require(len(choice)==len(record['cuts']),'omitted cut')
                marginal = []
                for i,cut in enumerate(record['cuts']):
                    left = choice[:i]+choice[i+1:]
                    drop = decision(spec,left,cut,query,posterior,np.asarray(labels),flip,cap,cache)
                    restored = compile_edit(spec,left[:i]+[choice[i]]+left[i:]).dump().encode()
                    m.require(digest(restored)==record['raw'],'restored bytes')
                    marginal.append(score['hits']-drop['hits'])
                    count['cut_restore'] += 1
                    count['cut_grades'] += len(cut['scores'])
                if choice:
                    count['edited'] += 1
                    count['nonadditive'] += int(sum(marginal)!=score['hits']-zero['hits'])
                if arm=='live' and choice:
                    profiles.append([g,kind,cap,choice,round(gain*512,8),score['hits']-zero['hits'],marginal])
                stats[kind,cap,arm].update(dict(hits=score['hits'],regret=score['regret'],moves=len(choice),
                                                 predicted=512*gain,realized=score['hits']-zero['hits']))
            count['search_changed_choice'] += int(entry['arms']['live']['choices']!=
                                                   entry['arms']['greedy']['choices'])
        count['distinct_graphs_within_case'] += len(cache)
    def compact(c):
        return [c['hits'],round(c['regret'],8),c['moves'],round(c['predicted'],8),c['realized']]
    summary = {k:{arm:[compact(stats[k,n,arm]) for n in ('16','32')] for arm in ARMS} for k in KINDS}
    return dict(counts=dict(count), maxima=dict(maximum), live_edits=profiles,
                examples={str(k):len(v) for k,v in memory.items()}, results=summary)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,sort_keys=True))
