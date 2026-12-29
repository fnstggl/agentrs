"""Aggregate at the independently trained history level, never by individual row."""
import json, sys
import numpy as np
from summarize import paired


def results(data):
    unique=set()
    for z in data:
        assert z['seed'] not in unique
        unique.add(z['seed'])
        for a in z['logs'].values():
            for trial in a['tasks']:
                assert len(set(trial['ids']))==len(trial['ids'])==8
    if not data:
        raise ValueError('no completed histories')
    out={'cpu':sum(r['cpu'] for r in data),'train':sum(r['training'] for r in data),
         'practice':{a:sum(r['logs'][a]['seconds'] for r in data) for a in data[0]['logs']},
         'n':len(data)}
    for case in ('old','compose','switch'):
        cases=[[r['mse'] for r in d['rows'] if r['case']==case] for d in data]
        table={a:np.array([np.mean([r[a] for r in c],0) for c in cases]) for a in cases[0][0]}
        ref=table['cal_adaptive']
        out[case]=dict(loss={k:v.mean(0).round(6).tolist() for k,v in table.items()},
                       penalties32={k:paired((v-ref)[:,-1]) for k,v in table.items()},
                       wins={k:int(sum(v[:,-1]>ref[:,-1])) for k,v in table.items()},
                       delta={k:paired((v-ref)[:,-1]-(v-ref)[:,0]) for k,v in table.items()},
                       threshold={k:np.sum([np.array(q[k])<=.01 for c in cases for q in c],0).tolist() for k in table})
    return out


if __name__=='__main__':
    blocks=[json.loads(line) for path in sys.argv[1:] for line in open(path)]
    print(json.dumps(results(blocks),indent=2))
