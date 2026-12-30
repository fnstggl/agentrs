"""Grouped pilot summary. Exact endpoint, paired causal opportunity and costs."""
import base64
from collections import Counter
import json
import lzma
from pathlib import Path
import numpy as np
from lab.graph import check
from rheology.report import inference
from .host import KINDS
from .local import BUYERS

ROOT=Path(__file__).parent


def read(h):
    p=ROOT/f'pilot-{h}.xz.b64'
    payload=lzma.decompress(base64.b64decode(p.read_bytes().strip(),validate=True))
    data=list(map(json.loads,payload.splitlines()))
    check([(r['group'],r['noisy'],r['kind']) for r in data]==[
        (h,m,k) for m in (False,True) for k in KINDS])
    return data


def tally(data):
    cost=Counter()
    peak=Counter()
    tables={}
    comparisons={}
    for row in data:
        cost.update(dict(cpu=row['cpu'],wall=row['wall']))
        peak|=Counter({a:row[a] for a in ['peak','child']})
        for stats in row['judge'].values():
            cost.update({f'judge_{k}':v for k,v in stats.items()})
        check(set(row['paths'])==set(BUYERS))
        for d in row['paths'].values():
            n=len(d['paid'])
            check(n==32)
            z=d['session']
            cost.update(dict(tapes=n,commands=n*8,scalar_inputs=n*64,readings=n*9,buy_cpu=z['cpu'],
                        buy_frames=z['frames']+z['cost']['frames'],probe_frames=d['opportunity']['frames'],
                        probe_cpu=d['opportunity']['cpu']))
            for k,m in d['solves'].items():
                cost.update(dict(local_cpu=m['cpu'],audit_frames=m['audit_frames']))
                cost.update({f'local_{i}':v for i,v in m['meter'].items()})
                for tag,fields in [('tempered',['proposals','simulations','frames','cpu','fallback',
                                    'cycles_capped','profile_capped','archive_capped']),
                                    ('join',['left','right','hits','refinements','replay','cpu','old_match'])]:
                    if tag in m:
                        cost.update({tag+'_'+q:m[tag][q] for q in fields})
                if 'join' in m:
                    cost['join_capped']+=int(bool(m['join']['stopped']))
                for z in d['scores'][k].values():
                    peak |= Counter({q:z[q] for q in ['bytes','cells','nodes']})
    for noisy in (False,True):
        for kind in KINDS:
            rows=[r for r in data if r['noisy']==noisy and r['kind']==kind]
            for b in BUYERS:
                name='/'.join(('noisy' if noisy else 'clean',kind,b))
                here=tables[name]={}
                paths=[r['paths'][b] for r in rows]
                check(len(paths)==8)
                metrics={}
                for d in paths:
                    p=d['solves']['16']['pair']
                    t=d['opportunity']
                    metrics.setdefault('pairs',[]).append(p['n'])
                    metrics.setdefault('paid_rescue',[]).append(p['rescue'])
                    metrics.setdefault('paid_better',[]).append(p['improve'])
                    metrics.setdefault('future_rescue',[]).append(t['joint'])
                    metrics.setdefault('selected',[]).append(t['selected'])
                    metrics.setdefault('best',[]).append(max(0,t['best']))
                here['pairs']=metrics
                for k in ('16','32'):
                    out=[d['scores'][k] for d in paths]
                    ref=('tempered' if noisy else 'join')+('32' if k=='32' else '')
                    here[k]={}
                    for method in out[0]:
                        check(all(set(p)==set(out[0]) for p in out))
                        vals=[p[method] for p in out]
                        total={i:sum(v[i] for v in vals) for i in ('exact','perfect','points','absolute')}
                        total['perfect_cases']=sum(v['perfect']==128 for v in vals)
                        copies=[]
                        for d,r in zip(paths,rows):
                            g=r['graph'] if method=='reference' else (
                                d['rebuilt'][method[:-2]] if method.endswith('32') else d['frozen'][method])
                            copies.append(g==r['graph'])
                        total['same_graph']=sum(copies)
                        here[k][method]=total
                        comparisons[name+'/'+k+'/'+method]=[
                               (p[method]['exact']-p[ref]['exact'])/128 for p in out]
                    comparisons[name+'/'+k+'/joint-greedy']=[
                               (p['pair']['exact']-p['greedy']['exact'])/128 for p in out]
    return dict(cost=cost,maximum=peak,tables=tables,paired=inference(comparisons))


if __name__=='__main__':
    print(json.dumps(tally([r for i in range(8) for r in read(i)]),sort_keys=True,separators=(',',':')))
