"""Recalculate the development comparison from the histories."""
import json,sys
from pathlib import Path
import numpy as np
from summarize import paired


def check(data):
    assert [b['i'] for b in data]==list(range(16))
    assert all(len(b['rows'])==4 and b['fits']==80640 for b in data)
    out=dict(cpu=sum(b['cpu'] for b in data))
    for b in data:
        for v in b['rows']:
            assert v['both']['ids']==v['fixed']['ids']
            assert v['none']['loss'][0]==v['fixed']['loss'][0]
            assert all(u['fits']==143200 and len(set(u['ids']))==4 for u in v.values())
    for k in data[0]['rows'][0]:
        a=np.array([[v[k]['loss'] for v in b['rows']] for b in data])
        x=np.array([[v['both']['loss'] for v in b['rows']] for b in data])
        d=(a-x).mean(1)
        out[k]=dict(mse=a.mean((0,1)).tolist(),over_01=(a>.1).sum((0,1)).tolist(),
                    gain_both=[paired(j) for j in d.T],
                    average_gain_both=paired(d.mean(1)),growth=paired(d[:,-1]-d[:,0]))
    return out


if __name__=='__main__':
    D=[json.loads(l) for f in sys.argv[1:] for l in Path(f).read_text().splitlines()]
    print(json.dumps(check(D),indent=1,allow_nan=False))
