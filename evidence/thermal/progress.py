"""Descriptive statistics over held groups. Each history stays paired."""
import base64
from collections import Counter
import json
import lzma
from pathlib import Path
import numpy as np
from lab.graph import check
from interlock.gate import interval

ROOT=Path(__file__).parent


def read(h):
    path=ROOT/f'progress-{h}.xz.b64'
    first,*raw=lzma.decompress(base64.b64decode(path.read_bytes().strip(),validate=True)).splitlines()
    models=json.loads(first)
    rows=list(map(json.loads,raw))
    check(models['h']==h and [(x['h'],x['i']) for x in rows]==[(h,i) for i in range(48)])
    return models,rows


def score(r,name,mode):
    index=r['choices'][name][mode]
    g=r['grades'][str(index)]
    return [r['gain'][index] if index>=0 else 0.,g['exact']/32,g['perfect']/32,
            g['absolute']/512,int(index<0)]


def one_group(rows):
    out={}
    check(len(rows)>0)
    for name in rows[0]['choices']:
        arms={}
        for mode in ('first','search'):
            items=np.array([score(r,name,mode) for r in rows])
            m=items.mean(0)
            stats=dict(zip(('gain','terminal','full','mae','stopped'),m.tolist()))
            stats.update(positive=int((items[:,0]>0).sum()),negative=int((items[:,0]<0).sum()))
            arms[mode]=stats
        if name in rows[0]['errors']:
            arms['mse']=float(np.mean([r['errors'][name] for r in rows]))
        out[name]=arms
    for k in ('-1','tempered','join'):
        found=[r['grades'][k] for r in rows if k in r['grades']]
        if found:
            out[k]=dict(n=len(found),terminal=sum(v['exact'] for v in found)/(32*len(found)),
                        full=sum(v['perfect'] for v in found)/(32*len(found)))
    out['upper']=float(np.mean([max(r['gain']) for r in rows]))
    return out


def summary():
    docs=[read(h) for h in range(4)]
    rows=sum([r for d,r in docs],[])
    groups=[one_group(r) for d,r in docs]
    costs=Counter()
    stats=[]
    for h,(doc,history) in enumerate(docs):
        fits=doc['fits']
        check([d['shuffled'] for d in fits]==[False,True]*2)
        check(all(f['initial']==doc['model']['raw'] for f in fits))
        check(all(fits[i]['source']==fits[i+1]['source'] for i in (0,2)))
        check(all([z['order'] for z in fits[i]['epochs']]==[z['order'] for z in fits[i+1]['epochs']]
                  for i in (0,2)))
        cost=fits[-1]['source']
        for k in ('frames','episodes','purchases','cpu','positive','conditional'):
            costs['practice_'+k]+=cost[k]
        for z in fits:
            costs['train_cpu']+=z['cpu']
            costs['steps']+=z['steps']
        stats.append([dict(n=f['n'],rotated=f['shuffled'],start=f['epochs'][0]['loss'],
                     final=f['epochs'][-1]['loss'],parameters=f['parameters']) for f in fits])
    for r in rows:
        costs.update(dict(held_cpu=r['cpu'],elapsed=r['elapsed'],inference_cpu=r['inference_cpu'],
            proposals=r['proposal']['proposals'],selection_frames=r['work']['frames'],
            score_steps=r['audit']['steps'],programs=r['audit']['programs'],
            utility_frames=r['branches']['frames'],tapes=len(r['paid'])+len(r['more']),
            init_frames=r['first']['meter']['frames'],proposal_frames=r['proposal']['frames']))
        for name,bill in r['competitors'].items():
            costs[name+'_cpu']+=bill['cpu']
        a=r['competitors']
        costs['tempered_fallback']+=a['tempered']['fallback']
        costs['tempered_frames']+=a['tempered']['frames']
        costs['join_stopped']+=int(bool(a.get('join',{}).get('stopped')))
    masks={'all':rows,'mix':[r for r in rows if not any(c[2] for c in r['z'])],
           'lag':[r for r in rows if any(c[2] for c in r['z'])]}
    for flag in (False,True):
        masks['noisy' if flag else 'clean']=[r for r in rows if r['noisy']==flag]
    panels={k:dict(n=len(v),out=one_group(v)) for k,v in masks.items()}
    deltas={}
    for mode in ('first','search'):
        for name in rows[0]['choices']:
            if name=='live1000':
                continue
            for measure in ('gain','terminal'):
                values=[g['live1000'][mode][measure]-g[name][mode][measure] for g in groups]
                deltas['/'.join([mode,name,measure])]=dict(paired=values,mean=sum(values)/4)
    for name,detail in deltas.items():
        if name.endswith('/terminal'):
            detail['simultaneous95']=list(interval(detail['paired'],len(deltas)//2))
    return dict(panel=panels,by_history=groups,contrasts=deltas,fit=stats,cost=costs)


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True,separators=(',',':')))
