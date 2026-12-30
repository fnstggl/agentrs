import json,sys
from collections import Counter
from pathlib import Path

def summarize(records):
    assert len(records)==48
    result={}
    for k in ('median','contrast','keep','relabel'):
        subset=[r for r in records if r['kind'].startswith(k)]
        out=result[k]={}
        for n in ('16','32'):
            z=[r['records'][n] for r in subset]
            out[n]=dict(cases=len(z),queries=len(z)*256,
                perfect=sum(v['meta']['error']==0 for v in z),
                perfect_starts=sum(v['meta']['initial_error']==0 for v in z),
                cpu=round(sum(v['meta']['cpu_ns'] for v in z)/1e9,4),
                tested=sum(v['meta']['graphs'] for v in z),
                correct={a:sum(sum(v['correct'][a]) for v in z) for a in z[0]['correct']})
    return result

if __name__=='__main__':
    with open(sys.argv[1]) as f:print(json.dumps(summarize(list(map(json.loads,f))),indent=1))
