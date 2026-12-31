"""Check the constant-tape width repeat via the original independent arithmetic."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import sys

import numpy as np
from spacing.review import check_paired as paired

if __package__:
    from .check_pilot import read
else:
    from check_pilot import read

w=paired.w
check=w.check


def summarize(by,bills):
    scores={}
    comparisons=0
    for p in paired.POLICIES:
        scores[p]={}
        for k in w.KINDS:
            samples=by[p,k]
            check(len(samples)==8,'coverage')
            out={}
            for label in paired.ARMS:
                out[label]={field:np.add.reduce([d[label][field] for d in samples]).tolist()
                            for field in samples[0][label]}
            for label in paired.ARMS:
                if label!='pooled':
                    out[label]['pooled_difference_pp']=[100*(a[0]-b[0])/1024 for a,b in
                                zip(out['pooled']['q'],out[label]['q'],strict=True)]
                    comparisons+=3
            out['numeric']=[d['numeric'] for d in samples]
            scores[p][k]=out
    common=2*math.log(2*comparisons/.05)
    return dict(bill=dict(bills),scores=scores,contrasts=comparisons,half_pp=100*math.sqrt(common/8),
                planning_at_four_lines=math.ceil(common*32**2))


def run(root):
    tag,records=read(root/'isolated_spacing')
    bills=Counter()
    by=defaultdict(list)
    ties=[]
    diagnostic=Counter()
    keys=[(g,k,p) for g in range(61600,61608) for p in paired.POLICIES for k in w.KINDS]
    for i,(g,k,p) in enumerate(keys):
        pair=[]
        for phase,meter in [('infer','search'),('assess','judge')]:
            rec=records[f'{i:03}.{phase}']
            check(rec['ix']==[g,k,p] and rec['sha']==w.sha(rec['record']),'record provenance')
            check(min(rec['time'])>=0 and rec['peak']>0,'measurements')
            for resource,v in zip(('cpu','wall'),rec['time'],strict=True):
                bills[meter+'_'+resource]+=v
            name=meter+'_maxrss_kib'
            bills[name]=max(bills[name],rec['peak'])
            pair.append(rec['record'])
        row,grades=pair
        check((row['key'],row['kind'],row['policy'])==(g,k,p),'condition')
        spec=w.font(g,k)
        # The existing checker takes the sampling tape from the key field.
        # Supply the isolated tape in the local view passed only to that check.
        temporary=[]
        paired.purchases(dict(row,key=5791),spec,bills,temporary)
        ties.extend([[g,*t[1:]] for t in temporary])
        # Only seed parity fixes the first random law. Both caps are even.
        paired.plans(dict(row,key=990447001),bills)
        by[p,k].append(paired.deployment(row,grades,spec,bills,diagnostic))
    report=summarize(by,bills)
    check(w.canonical(report)+b'\n'==(root/'width_report.json').read_bytes(),'report reproduction')
    return dict(archive=tag,report=w.sha(report),conditions=len(keys),work=dict(bills),details=diagnostic,
                batches=sum(len(v['record']['buy']) for k,v in records.items() if k.endswith('infer')),
                adjusted_tie_order=ties,tie_set_changes=sum(set(i)!=set(j) for _,_,_,i,j in ties),
                pooled={p:{k:[v[0] for v in report['scores'][p][k]['pooled']['q']] for k in w.KINDS}
                        for p in paired.POLICIES})


if __name__=='__main__':
    print(w.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('coating'))).decode())
