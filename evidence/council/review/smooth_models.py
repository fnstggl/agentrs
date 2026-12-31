"""Verify both held validation columns, weights, schedules and input bindings."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from council import network,smooth
from council.review import council_numpy as independent,council_model_check as first,practice_read as p
if __package__:
    from . import exception_read as paired,smoothing_paths as paths
else:
    import exception_read as paired,smoothing_paths as paths

LAW=('practice','exceptions')
# variant -> (training column, evidence type, assignment schedule)
PLAN={'exceptions':(1,'counts','trained'),'smooth':(0,'soft','trained'),
      'both':(1,'soft','trained'),'scramble':(1,'soft','shuffle')}


def tables(batch):
    x,y=zip(*batch)
    x=np.asarray(x,dtype=np.int32)[:,:16]
    y=np.asarray(y,dtype=np.int32)[:,:16]
    m=independent.features(batch)[-1]
    q=paths.chunks(x,y,13,(16,))[0][0]
    observed=independent.targets(batch)
    native=dict(soft=smooth.soft(x,y,13),counts=network.counts(x,y,13))
    p.check(np.array_equal(native['counts'].numpy(),m),'hard features')
    p.check(np.max(abs(native['soft'].numpy()-q))<1.e-5,'soft features')
    return {'soft':(q,*observed),'counts':(m,*observed)},native


def readout(theta,view,evidence,stored,worst):
    values=independent.evaluate(theta,*view)
    actual=values['scores']
    if stored is not None:
        with torch.no_grad():
            logits,route=network.load(theta)(evidence)
        check=p.digest(logits.numpy().tobytes()+route.numpy().tobytes())
        p.check(check==stored['raw'],'float32 binding')
        pair=view[1]
        probe=logits.numpy()[np.arange(len(pair))[:,None],pair[:,:,0],pair[:,:,1]]
        p.check(probe.tolist()==stored['tested'] and route.tolist()==stored['route'],'reported logits')
        for k,t in [('route',stored['route']),('tested',stored['tested']),('logits',logits.numpy())]:
            d=first.deviation(values[k],t)
            p.check(d<2.e-5,'double readback')
            worst[k]=max(worst[k],d)
        loss=max(abs(actual[q]-stored[q]) for q in actual)
        p.check(loss<2.e-6,'loss')
        worst['loss']=max(worst['loss'],loss)
    return actual


def local(folder,h,group):
    d=folder/'smoothed'/str(h)
    p.check(group['prep']==[json.loads(file.read_bytes()) for file in sorted(d.glob('prep-*'))],
            'preparation')
    p.check((d/'cross.json').read_bytes()==p.canonical(group['cross']),'original live')
    for record in group['models']:
        p.check((d/(record['variant']+'.json')).read_bytes()==p.canonical(record),'saved state')


def run(folder,cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=p.archive(folder/'smoothed.json.gz')
    initial=p.archive(folder/'theta.json.gz')
    ledgers=paired.ledgers(folder)
    p.check(len(rows)==len(initial)==8,'panel')
    errors=Counter()
    costs=[]
    clocks={v:Counter() for v in PLAN}
    aligned=[]
    ledger={}
    for h,(group,old) in enumerate(zip(rows,initial)):
        p.check(group['h']==old['h']==h and len(group['prep'])>=1,'group')
        if cache is not None:
            local(cache,h,group)
        costs.extend(group['prep'])
        batches,_=paired.section(h,1,ledgers)
        prepared=[tables(batch) for batch in batches]
        def report(label,item,kernel,scores):
            p.check(p.digest(item['theta'])==item['sha'] and
                    len(p.canonical(item['theta']))==item['bytes'],'snapshot')
            p.check(sum(np.size(q) for q in item['theta'].values())==5044,'width')
            for j,law in enumerate(LAW):
                own,ref=prepared[j]
                vals=readout(item['theta'],own[kernel],ref[kernel],scores[j],errors)
                ledger.setdefault(label,{}).setdefault(law,[]).append(vals)
        start,_,oldlive,_=old['models']
        p.check(start['theta']==first.initial(h) and oldlive['variant']=='trained','old controls')
        cross=group['cross']
        p.check(cross['old']==oldlive['sha'],'original weight binding')
        costs.append(cross['cost'])
        report('original',oldlive,'counts',[oldlive['score'],cross['other']])
        # The old hard initialization is the only logged start-validation
        # score. The other three untrained scores are readback diagnostics.
        report('start_hard',start,'counts',[start['score'],None])
        report('start_soft',start,'soft',[None,None])
        p.check([v['variant'] for v in group['models']]==list(PLAN),'factorial order')
        for item in group['models']:
            mode=item['variant']
            law,kernel,variant=PLAN[mode]
            p.check(item['h']==h and item['n']==1000 and item['source']==LAW[law] and
                    item['feature']==kernel,'intervention factors')
            fixed=first.verify_clock(h,variant,item['work'],clocks[mode])
            if mode=='scramble':
                aligned.append(fixed)
            scores=[item['score'],item['other']]
            if law:
                scores.reverse()
            report(mode,item,kernel,scores)
            costs.extend(item[v] for v in ('cost','init','judge','othercost'))
    for c in costs:
        p.meter(c)
    means={k:{b:{name:math.fsum(t[name] for t in batch)/8 for name in ('edge','mode','joint')}
              for b,batch in values.items()} for k,values in ledger.items()}
    return dict(sources=[p.digest(v) for v in (initial,rows,*ledgers)],
                clocks=clocks,fixed=aligned,max_error=errors,means=means,
                joint={k:{b:[v['joint'] for v in batch] for b,batch in values.items()}
                           for k,values in ledger.items()},
                meters=dict(cpu=math.fsum(c['cpu'] for c in costs),wall=math.fsum(c['wall'] for c in costs),
                            peak_kib=max(c['kib'] for c in costs)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('council'))
    parser.add_argument('--cache',type=Path)
    args=parser.parse_args()
    print(p.canonical(run(args.source,args.cache)).decode())
