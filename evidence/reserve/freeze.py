"""Strip optimizer and all local state from the trained predictor."""
import gzip
from io import BytesIO
import json
import numpy as np
import torch
from .records import require,commit_once,measure,pack,path,CACHE,digest
from .train import fitted,parameters


def freeze(h,m,epoch,meta):
    net = fitted(h,m,epoch)
    require(parameters(net)==meta['runs'][m][epoch]['sha'],'lock')
    arrays = {k:v.numpy() for k,v in net.state_dict().items()}
    f = BytesIO()
    np.savez(f,**arrays)
    target = CACHE/'frozen'/str(h)/f'{m}{epoch}.npz'
    target.parent.mkdir(parents=True,exist_ok=True)
    commit_once(target,f.getvalue())
    return dict(h=h,mode=m,epoch=epoch,sha=parameters(net),file=digest(f.getvalue()),
                size=len(f.getvalue()),parameters=sum(v.size for v in arrays.values()))


def main():
    rows = []
    for h in range(8):
        meta = json.loads(gzip.decompress(path('learn-'+str(h)).read_bytes()))
        for m,n in [('real',0),('real',12),('scrambled',12),('local',12)]:
            rec,fee = measure(freeze,h,m,n,meta)
            rows.append(dict(rec,cost=fee))
    if path('prior').exists():
        original = json.loads(gzip.decompress(path('prior').read_bytes()))
        for a,b in zip(original,rows,strict=True):
            a.pop('cost')
            b.pop('cost')
            require(a==b,'transfer')
    else:
        commit_once(path('prior'),pack(rows))


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
