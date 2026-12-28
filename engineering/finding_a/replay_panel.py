"""Pure reader substitutions on the observations that produced Finding A."""
import json
import sys
from pathlib import Path
import numpy as np
from moments import sci, fit, read
from finding_a.alt import stack

def run(panel):
    rows = []
    for seed in panel['seeds']:
        banks = {(b,c):h for b in (False,True)
                 for c,h,_ in fit(seed,panel['counts'][1:],b)}
        for f,family in enumerate(['switch','wave']):
            for r in panel['rows']:
                if r['seed']!=seed:
                    continue
                count = r['n']
                results = []
                for j,selected in enumerate(r[family]['settings']):
                    x,y = sci.world(900000000+10000*f+j,family)
                    ids = list(range(8))+selected
                    errors = []
                    for n in [8,16,32]:
                        z = np.vstack([x[ids[:n]],x[64:]])
                        obs = y[ids[:n]]
                        pred = [stack.predict({},z,np.zeros(len(z)),np.arange(n),obs,"bayes")[-16:]]
                        if count:
                            pred += [read(banks[b,count],z,obs) for b in (False,True)]
                        errors.append(np.mean((np.array(pred)-y[64:])**2,axis=1))
                    results.append(errors)
                row = dict(family=family,seed=seed,n=count,mse=r[family]['mse'],
                           fixed_narrow_broad=np.array(results).tolist())
                rows.append(row)
    return rows

if __name__=='__main__':
    rows = run(json.loads(Path(sys.argv[1]).read_text()))
    with Path(sys.argv[2]).open('x') as out:
        json.dump(rows,out,allow_nan=False)
    for family in ['switch','wave']:
        for n in [0,32,128,512,2048]:
            mr = [r for r in rows if r['n']==n and r['family']==family]
            print(family,n,np.mean([r['mse'] for r in mr],(0,1))[-1],
                  np.mean([r['fixed_narrow_broad'] for r in mr],(0,1))[-1])
