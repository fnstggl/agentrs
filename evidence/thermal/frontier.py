"""Post-selection diagnosis only. The agent does not see these clean goal errors."""
import json
import numpy as np
from lab.graph import check
from .progress import read
from .host import stream,clean
from .local import pair_paths
from .sim import forecast,FEED,DEST
from .pair import EDGES


def unit(r):
    x=stream(r['key'],'terminal',32,16)
    labels=np.asarray([clean(r['z'],r['w'],t) for t in x])
    tokens=np.array(r['tokens'])
    g=np.array(r['source'])
    slates=pair_paths(g,tokens[EDGES])
    baseline=forecast([g],r['w'],x)[0]
    out=forecast(slates,r['w'],x)
    diff=abs(out-labels)
    hits=(diff[:,:,-1]==0).sum(1)
    full=(diff.max(2)==0).sum(1)
    abs_error=diff.sum((1,2))
    truth=(slates==r['z']).all((1,2))
    difference=(g!=np.asarray(r['z'])).any(1)
    steps=int(difference.sum())
    check(not truth.any() or steps<=2)
    # Even granting every possible combination of locations and edge
    # settings cannot replace more than two rows of the starting graph.
    check(int((baseline[:,-1]==labels[:,-1]).sum())==r['grades']['-1']['exact'])
    for key,grade in r['grades'].items():
        if key in ('join','tempered','-1'):
            continue
        i=int(key)
        check([int(hits[i]),int(full[i]),int(abs_error[i])]==
              [grade['exact'],grade['perfect'],grade['absolute']])
    gain=np.asarray(r['gain'])
    idx=r['choices']['live1000']['first']
    check(np.array_equal(slates[idx],r['graphs'][str(idx)]))
    shortlist=r['choices']['live1000']['rank']['indices']
    return dict(h=r['h'],i=r['i'],k=steps,target=int(truth.sum()),
          chosen=int(hits[idx]),top8=int(hits[shortlist].max()),best=int(hits.max()),
          stop=int(r['grades']['-1']['exact']),perfect=int(full.max()),
          cleanMAE=int(abs_error.min()),futureBest=int(hits[gain.argmax()]),
          gainBest=float(gain.max()),gainAtBest=float(gain[hits.argmax()]),
          scoreVsMAE=int(hits[abs_error.argmin()]),frames=int(out.size+baseline.size))


def check_all():
    rows=[unit(r) for h in range(4) for r in read(h)[1]]
    return dict(raw=rows,totals={k:sum(r[k] for r in rows)
         for k in rows[0] if k not in ('i','h')},hist=[sum(x['k']==j for x in rows) for j in range(9)])


if __name__=='__main__':
    print(json.dumps(check_all(),sort_keys=True,separators=(',',':')))
