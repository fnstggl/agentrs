"""Store stream-level measurements compactly. No fitting, filtering, or selection."""
from pathlib import Path
import sys
import json
import numpy as np

GROUPS={
    'diagnostics':('forensics/details','forensics/arms','alt/development','panel'),
    'curves':('original','mismatch','span','scrambled'),
    'calibration':('repeat','replay','gate')
}
def rounded(data):
    if isinstance(data,float):
        return round(data,9)
    if isinstance(data,dict):
        return {k:rounded(v) for k,v in data.items()}
    if isinstance(data,list):
        return [rounded(v) for v in data]
    return data

def pack():
    for k,files in GROUPS.items():
        d={}
        for name in files:
            rows=json.loads(Path(name+'.json').read_text())
            if name=='panel':
                rows=[dict(seed=r['seed'],n=r['n'],family=r['family'],
                           old=np.mean(r['mse'],0).tolist(), alternatives=np.mean(r['fixed_narrow_broad'],0).tolist())
                      for r in rows]
            d[name]=rounded(rows)
        with Path(k+'_evidence.json').open('x') as f:
            json.dump(d,f,separators=(',',':'),allow_nan=False)
            f.write('\n')

def unpack(folder):
    for k in GROUPS:
        data=json.loads(Path(k+'_evidence.json').read_text())
        for name in GROUPS[k]:
            # Panel is a summary. Avoid clobbering any per-task source run.
            path=Path(folder)/((name if name!='panel' else 'panel_summary')+'.json')
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('x') as f:
                json.dump(data[name],f,allow_nan=False)

if __name__=='__main__':
    if len(sys.argv)==2:
        unpack(sys.argv[1])
    else:
        pack()
