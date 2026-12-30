"""Aggregate repeated service separately from structural accuracy."""
import json
import numpy as np
from lab.graph import check
from rheology.report import inference
from .diagnose import read
from .report import KINDS


def examine():
    summary={}
    paired={}
    rows=[r for h in range(8) for r in read('service-'+str(h))]
    check([(r['group'],r['case'],r['kind']) for r in rows]==[
            (h,i,k) for h in range(8) for i in range(16) for k in KINDS])
    for name in ('multi','final'):
        caps=[8,12,16,32] if name=='multi' else [32]
        def outputs(r,mode):
            return r['runs'][name]['result'][mode]['outputs']
        def call(r,mode,j):
            return outputs(r,mode)[j]
        for mode in ('carry','memo','erase','cold','greedy','witness','public'):
            cases=[outputs(r,mode) for r in rows]
            flat=[call for c in cases for call in c]
            for r,c in zip(rows,cases):
                check([q['n'] for q in c]==caps)
                for j,q in enumerate(c):
                    check(q['paid']==call(r,'carry',j)['paid'])
                    check(q['miss']==(q['cpu']>2*10**9 or q['steps']>10**7 or q['stored']>10**6))
            time=sum(c[-1]['cpu'] for c in cases)/1.e9
            wall=sum(c[-1]['wall'] for c in cases)/1.e9
            cost=sum(c[-1]['steps'] for c in cases)
            totals={}
            for k in KINDS:
                subset=[r for r in rows if r['kind']==k]
                counts=[]
                for j,n in enumerate(caps):
                    def scores(m):
                        return np.array([call(r,m,j)['correct'] for r in subset])
                    current=scores(mode)
                    counts.append(int(current.sum()))
                    if mode!='carry':
                        delta=scores('carry')-current
                        paired[f'{name}/{k}/{n}/{mode}']=delta.reshape(8,16).mean(1)/16
                totals[k]=counts
            summary[name+'/'+mode]=dict(cpu=time,wall=wall,steps=cost,counts=totals,
                   missed=sum(x['miss'] for x in flat),peak_steps=max(x['steps'] for x in flat),
                   bytes=sum(x['bytes'] for x in flat),peak_store=max(x['stored'] for x in flat),
                   load=sum(r['runs'][name]['result'][mode]['load'] for r in rows)/1.e9,
                   cpu_by_block=[sum(c[-1]['cpu'] for c in cases[i:i+64])/1.e9
                                 for i in range(0,len(cases),64)])
    return dict(summary=summary,quality=inference(paired),peak=max(r['peak'] for r in rows))


if __name__=='__main__':
    print(json.dumps(examine(),sort_keys=True,separators=(',',':')))
