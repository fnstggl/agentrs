"""First revision. Conditional replay of committed proposals and selections."""
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from council.smooth import soft
from council.review import pilot_source as s, pilot_orders as o
from council.review import synth_ballots as b, synth_choice as c, council_numpy as neural

check = s.check
BANKS = ('start','exceptions','smooth','live','shuffle','fresh')
TAGS = (*BANKS,'direct','evidence','union','cut','clock','sham','restore','fresh-cold')


def models(root):
    old = b.learned(root)
    table = json.loads(gzip.decompress((root/'smoothed.json.gz').read_bytes()))
    check([v['h'] for v in table]==list(range(8)),'practice coverage')
    result = {}
    for g,row in zip(s.GROUPS,table,strict=True):
        check(row['cross']['old']==old[g]['live'][0],'original weights')
        result[g] = dict(start=old[g]['start'])
        for (tag,version),entry in zip([('exceptions','exceptions'),('smooth','smooth'),
              ('live','both'),('shuffle','scramble')],row['models'],strict=True):
            check(entry['h']==row['h'] and entry['variant']==version and
                  entry['sha']==s.digest(entry['theta']),'model digest')
            check(entry['source']==('practice' if tag=='smooth' else 'exceptions') and
                  entry['feature']==('counts' if tag=='exceptions' else 'soft'),'factor link')
            weights = {k:torch.tensor(v,dtype=torch.float32) for k,v in entry['theta'].items()}
            result[g][tag] = (entry['sha'],entry['theta'],weights)
    return result


def forward(q,weights):
    # Separate single-precision path for exact logit bytes. Soft occupancy
    # comes from the submitted routine. No learner module is instantiated.
    def dense(x,name):
        return torch.nn.functional.linear(x,weights[name+'.weight'],weights[name+'.bias'])
    def out(x,name):
        return dense(torch.tanh(dense(x,name+'.0')),name+'.2')[...,0]
    flags = torch.zeros((1,25,25,2))
    flags[:,0,:,0] = 1
    flags[:,:,0,1] = 1
    used = (q>0).any(-1,keepdim=True)
    m = (used|used.swapaxes(1,2)).float()
    z = torch.log1p(q)
    edge = torch.tanh(dense(torch.cat((z,z.swapaxes(1,2),flags),dim=-1),'embed'))
    value = (edge*m).sum(2)/(m.sum(2)+1).sqrt()
    channel = (dense(edge,'address')-5*(1-m)).softmax(2)
    h = torch.zeros_like(value)
    params = [weights['cell.'+k] for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(3):
        a = torch.cat([value]+[torch.bmm(channel[...,j],h) for j in range(2)],dim=-1)
        h = torch.ops.aten.gru_cell(a[0],h[0],*params)[None]
    context = torch.cat((h[:,0],h[:,1:].mean(1),h[:,1:].amax(1)),-1)
    broadcast = h.unsqueeze(2).repeat(1,1,25,1)
    pair = out(torch.cat((broadcast,broadcast.swapaxes(1,2),edge),-1),'duel')[0]
    return (pair-pair.T).numpy(),float(out(context,'route')[0])


def infer(name,bundle,x,y,counts,errors):
    if name=='exceptions':
        return b.predict(bundle,x,y,counts,errors)
    _,theta,weights = bundle
    q = soft([x],[y])
    check(torch.isfinite(q).all() and q.min()>=0 and abs(float(q[...,:4].sum())-8*len(x))<1e-3,
          'occupancy normalization')
    raw,route = forward(q,weights)
    reference = neural.evaluate(theta,q.numpy(),np.zeros((1,1,2),int),np.zeros((1,1)),np.zeros(1))
    alt = reference['logits'][0]
    discrepancy = float(np.max(np.abs(raw-alt)))
    route_error = abs(route-reference['route'][0])
    check(max(discrepancy,route_error)<2e-5,'forward agreement')
    errors['logits'] = max(errors['logits'],discrepancy)
    errors['policy'] = max(errors['policy'],float(route_error))
    m = b.quantize(raw)
    counts['distinct_precision_entries'] += int(np.sum(m!=b.quantize(alt)))
    counts['route_disagreements'] += int((route>0)!=(reference['route'][0]>0))
    counts['neural_calls'] += 1
    return m,route,s.digest(raw.tobytes())


def generation(name,bank,table,x,y,counts,errors):
    key = 'live' if name=='fresh' else name
    bundle = table[key]
    check(bank['theta']==bundle[0],'weight assignment')
    caps = [len(x)] if name=='fresh' else [4,8,12,16]
    previous = []
    for n,observed in zip(caps,bank['trace'],strict=True):
        m,r,sig = infer(name,bundle,x[:n],y[:n],counts,errors)
        rebuilt,previous,out = b.turn(name,n,m,r,sig,previous,n==len(x))
        s.same(observed,rebuilt,name+': ballot reconstruction')
        counts.update(rounds=1,slots=13,duplicates=rebuilt['duplicates'])
        for label,count in zip(('sweeps','tests','sensitive','moves'),rebuilt['charges']):
            counts[label] += count
    s.same(out,[bank['proposals'],bank['utility']],'final ballot list')
    counts.update(retained=len(out[0]),collapsed=rebuilt['collapsed'])


def choose(name,section,scores,counts):
    if name=='direct':
        pool = section['banks']['live']
        peak = max(pool['utility'])
        tied = [key for key,v in zip(pool['proposals'],pool['utility'],strict=True) if v==peak]
        counts['direct_ties'] += int(len(tied)>1)
        flag,ranks = b.graph(tied[0])
        desired = pool['trace'][-1]['route']>0
        if flag!=desired:
            for key in tied[1:]:
                other,alt = b.graph(key)
                if other==desired:
                    check(alt!=ranks,'identical ballots must prefer forecast route')
                    if s.tournament(alt)==s.tournament(ranks):
                        counts['preference_conflict_same_duels'] += 1
                        break
        return 'live',tied[0]
    if name in ('exceptions','smooth'):
        values = section['objective']['values']
        return name,min(section['banks'][name]['proposals'],key=lambda t:values[t][0])
    return c.choice(name,section,scores,counts)


def unit(tape,fit,control,identity,table,times,counts,errors):
    o.verify(tape)
    check(tape['sha']==fit['sha']==control['sha']==identity['sha'],'tape lock')
    arms = fit['arms']
    check(set(arms)==set(TAGS) and set(fit['blocks'])=={'16','32'},'all labels')
    for n in (16,32):
        block = fit['blocks'][str(n)]
        names = BANKS if n==16 else ('fresh',)
        check(set(block['banks'])==set(names),'generators')
        x,y = tape['x'][:n],tape['y'][:n]
        check(s.digest([x,y])==block['prefix'],'ordered evidence')
        for name in names:
            bank = block['banks'][name]
            generation(name,bank,table,x,y,counts,errors)
            times['generation'].append(bank['cost'])
        ref = control['arms']['projected' if n==16 else 'projected-cold']
        ll = c.objective(block,ref,x,y,counts,errors)
        times['projection'].append(block['charge'])
        for label in TAGS[:-1] if n==16 else ('fresh',):
            tag = label if n==16 else 'fresh-cold'
            current = arms[tag]
            source,choice = choose(label,block,ll,counts)
            s.same([current['appeal'],current['ranks']],b.graph(choice),'program')
            s.same(current['work'],dict(bank=source,key=choice),'ballot lineage')
            terms = [block['banks'][source]['cost'],block['charge'],current['emission']]
            if label=='union':
                terms.append(ref['cost'])
            c.accounting(current['cost'],terms)
            times['emission'].append(current['emission'])
            times[tag].append(current['cost'])
        if n==16:
            c.reset(identity['replay'],block,ref,arms)
            times['repeat'].append(identity['cost'])
    check(arms['live']['raw']==arms['restore']['raw'],'restore')


def run(root,names):
    torch.set_num_threads(1)
    table = models(root)
    receipt = {}
    for name in names:
        times = defaultdict(list)
        counts,errors = Counter(),Counter()
        rows = [s.read(root,t+'-'+name) for t in ('tapes','smoothfit','fit','smoothrepeat')]
        for key in s.KEYS:
            unit(*(r[key] for r in rows),table[key[0]],times,counts,errors)
        for stem in ('smoothfit','smoothrepeat'):
            times[stem+'_setup'] = json.loads((root/(stem+'-'+name+'-setup.json')).read_bytes())
        receipt[name] = dict(counts=counts,errors=errors,costs={k:o.timing(v) for k,v in times.items()},
                        archives=[s.digest(list(t.values())) for t in rows])
    return receipt


if __name__=='__main__':
    print(s.canonical(run(Path('council'),sys.argv[1:] or o.BUYERS)).decode())
