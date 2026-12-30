"""Summarize the two forks from 16. No selection or fitting."""
import gzip,base64,json
from pathlib import Path

def read(name):
    data=gzip.decompress(base64.b64decode(Path(name+'.gz.b64').read_bytes()))
    return list(map(json.loads,data.splitlines()))

def summary(rows):
    out={}
    for group in ('escape','nest','deep','keep','relabel'):
        sub=[r for r in rows if r['kind']==group or (group=='deep' and r['deep'])]
        def metric(scores):
            return dict(accuracy=sum(v for v,b in scores)/len(sub),exact=sum(b for v,b in scores),
                     acquired=sum(b and not r['live'][1] for (v,b),r in zip(scores,sub)),
                     lost=sum(not b and r['live'][1] for (v,b),r in zip(scores,sub)))
        t=out[group]=dict(n=len(sub),in_pool=sum(r['perfect'] is not None for r in sub),
                          live=metric([r['live'] for r in sub]),first=metric([r['first'] for r in sub]))
        for name in ('active','random'):
            a=[r[name] for r in sub]
            t[name]=dict(refuted=sum(x['refuted'] for x in a),no_fit=sum(x['min_errors']>0 for x in a),
                         rerank=metric([x['rerank'] for x in a]),cold=metric([x['cold'] for x in a]))
    return out

if __name__=='__main__':
    rows,questions=map(read,('stream_answers','stream_questions'))
    assert len(rows)==len(questions)==512
    for r,q in zip(rows,questions):
        assert (r['seed'],r['kind'])==(q['seed'],q['kind'])
        for name in ('active','random'):
            a=r[name]
            errors=[sum(x!=y for x,y in zip(a['reply'],z,strict=True)) for z in q[name][1]]
            assert a['best']==errors.index(min(errors)) and a['min_errors']==min(errors)
    print(json.dumps(dict(groups=summary(rows),cpu_ns=sum(r['cpu_ns'] for r in rows),
              probe_cpu_ns=sum(q['cpu_ns'] for q in questions)),indent=1))
