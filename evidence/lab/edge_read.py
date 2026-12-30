"""Descriptive statistics across procedurally repeated tasks."""
import json,sys
from pathlib import Path
from statistics import mean
from collections import Counter

def summarize(path):
    rows=list(map(json.loads,Path(path).read_text().splitlines()))
    assert len(rows)==40
    out={}
    for k in dict.fromkeys(r['kind'] for r in rows):
        group=[r['arms'] for r in rows if r['kind']==k]
        assert len(group)==8
        result={}
        for a in ['challenge','matched','cheap']:
            arms=[r[a] for r in group]
            means={name:{n:[mean(s['scores'][name][n][0] for s in arms),
                            sum(s['scores'][name][n][1] for s in arms)]
                         for n in ns} for name,ns in arms[0]['scores'].items()}
            result[a]=dict(quality=means,counts=dict(sum((Counter(s['counts']) for s in arms),Counter())),
                           work=dict(sum((Counter(s['bill']) for s in arms),Counter())))
        def accuracy(a,n):return result[a]['quality']['live'][n][0]
        result['win']=all(accuracy('challenge',n)>max(accuracy('matched',n),accuracy('cheap',n)) for n in ('16','32'))
        out[k]=result
    out['keep_method']=all(out[k]['win'] for k in ['overwrite','insert','erase'])
    return out

if __name__=='__main__':print(json.dumps(summarize(sys.argv[1]),indent=1))
