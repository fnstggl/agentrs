"""An easier posterior problem, measured only after the registered histories exist."""
import ctypes
import os
from itertools import product
import json
import argparse
from pathlib import Path
import numpy as np
if __package__:
    from .read_motion import NAMES,LAWS,archive,require,verify,device,jobs,trajectory
else:
    from read_motion import NAMES,LAWS,archive,require,verify,device,jobs,trajectory

COLUMNS=np.array(list(product((-1,0,1),repeat=6)),dtype='i1')


def outputs(spec,j,x):
    w=np.ascontiguousarray(x,dtype='u1')
    mode,steps=spec
    base=np.ascontiguousarray(steps,dtype='i1')
    require(1<=j<=7 and mode in (0,1,2) and base.shape==(6,7))
    require(w.shape[1] in (6,9,12) and w[:,:-1].max()<8 and w[:,-1].max()<13)
    out=np.empty((729,len(w)),'u1')
    func=ctypes.CDLL(os.environ['CAROUSEL_READ_COLUMN']).columns
    func.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,
                   ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    func.restype=None
    func(mode,j,base.ctypes.data,COLUMNS.ctypes.data,len(w),w.shape[1]-1,w.ctypes.data,out.ctypes.data)
    idx=np.flatnonzero(np.all(COLUMNS==base[:,j-1],axis=1)).item()
    for v in {idx,0,364,728}:
        table=base.copy()
        table[:,j-1]=COLUMNS[v]
        require(np.array_equal(out[v],trajectory([mode,table.tolist()],w)[0][:,-1]),'column simulator')
    return out


def best(eligible,readings):
    require(eligible.any())
    counts=np.array([(readings[eligible]==i).sum(axis=0) for i in range(7)])
    return counts.max(axis=0)


def conceal(x,y,pair=False):
    # Choice of concealed column sees only commands, never readings, sizes or simulator tables.
    k=np.arange(1,8)
    trial=(np.asarray(x)[:,:-1,None]==k).any(axis=1).sum(0)
    targets=np.vstack([(np.asarray(a)[:,:-1,None]==k).sum(1) for a in y])
    if pair:
        targets=targets.reshape(-1,2,7).sum(1)
    return (targets/(1+trial[None])).argmax(1)


def audit(root):
    names=NAMES+('single','rival')
    tapes={k:archive(root,'buy-'+k) for k in names}
    raw={}
    for i,t in enumerate(tapes['plain']):
        if t['k'] not in LAWS[2:]:
            continue
        g=t['g']
        spec,h=device(g,t['k'])
        tests=jobs(g)
        paid=[]
        obs=[]
        for d in names:
            unit=tapes[d][i]
            verify(unit,d)
            paid.extend(unit['x'])
            obs.append((np.asarray(unit['y'])-h)%7)
        readouts=np.zeros((len(names),2,7,256),int)
        support=np.zeros((len(names),2,7),int)
        offsets=np.zeros((len(names),2,7,128),int)
        for j in range(7):
            z=outputs(spec,j+1,paid).reshape(729,len(names),32)
            f=np.hstack([outputs(spec,j+1,v) for v in tests])
            for d in range(len(names)):
                for step,n in enumerate((16,32)):
                    ok=(z[:,d,:n]==obs[d][:n]).all(1)
                    support[d,step,j]=ok.sum()
                    readouts[d,step,j]=best(ok,f)
                    offsets[d,step,j]=best(ok,(f[:,1::2].astype(int)-f[:,::2])%7)
        for d,name in enumerate(names):
            for step,n in enumerate((16,32)):
                selected=conceal(tapes[name][i]['x'][:n],tests)
                pairs=conceal(tapes[name][i]["x"][:n],tests,pair=True)
                votes=readouts[d,step]
                sizes=support[d,step]
                q=votes/sizes[:,None]
                label=f"{name} {t['k']} {n}"
                if label not in raw:
                    raw[label]={'sizes':[],'fixed':[],'directed':[]}
                raw[label]['sizes'].append(sizes.tolist())
                raw[label]['fixed'].append(round(float(q.mean()),10))
                raw[label]['directed'].append(round(float(q[selected,np.arange(256)].mean()),10))
                both=offsets[d,step,pairs,np.arange(128)]
                chosen=sizes[pairs]
                raw[label].setdefault("shared",[]).append(round(float((1+(both/chosen).mean())/2),10))
    return raw


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(parser.parse_args().root),sort_keys=True,separators=(',',':')))
