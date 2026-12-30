"""Unsigned-support portability under known bindings."""
from collections import Counter
from itertools import product
import json
import numpy as np
from lab.graph import check
from rheology.report import inference
from work.route import canonical,digest
from .archive import HISTORIES,read

TYPES=('same','handoff')
SIDES=('aligned','misleading')


def summary():
    peak=Counter()
    totals=Counter()
    table={}
    pairs={}
    cases=[]
    for j in HISTORIES:
        rows=read('transfer',j)
        cases.extend(rows)
        check([(r['group'],r['kind'],r['condition']) for r in rows]==
              list(product(range(100+4*j,104+4*j),TYPES,SIDES)))
        for r in rows:
            check(r['seal']==digest(canonical(r['wire'])))
            check(r['score']['restore']==r['score']['transfer'])
            check(r['score']['delete']==r['score']['cold'])
            check(r['score']['reference']['iid']==512)
            peak|=Counter(peak=r['peak'])
            totals.update(cpu=r['cpu'],wall=r['wall'],comparisons=len(r['input']),
                         grade_cpu=r['judge']['all_cpu'],frames=r['judge']['frames'],
                         transfer_bytes=r['stats']['transfer']['payload_bytes'])
            for tag,v in r['stats'].items():
                totals.update({tag+'_cpu':v['cpu'],tag+'_steps':v['global_steps']+v.get('local_steps',0)})
    for k,side in product(TYPES,SIDES):
        items=[r for r in cases if r['kind']==k and r['condition']==side]
        name=k+'/'+side
        check(len(items)==32)
        results=table[name]=dict(keep=sum(r['stats']['cold']['keep'] for r in items),
                                  arms={},overlap={})
        for tag in items[0]['score']:
            results['arms'][tag]={m:sum(r['score'][tag][m] for r in items) for m in ('iid','equal')}
            if tag not in ('transfer','restore','reference','cold'):
                d=np.array([r['score']['transfer']['iid']-r['score'][tag]['iid'] for r in items])
                pairs[name+'/transfer-'+tag]=d.reshape(8,4).mean(1)/512
        for tag in ('transfer','wrong','cold','posterior'):
            results['overlap'][tag]=[len(set(r['stats'][tag]['used'])&
                                         set(r['stats']['support']['used'])) for r in items]
        if side=='misleading':
            pairs[name+'/harm']=-pairs[name+'/transfer-delete']
    return dict(totals=totals,peak=peak,table=table,paired=inference(pairs))


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True,separators=(',',':')))
