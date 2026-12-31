"""Judge-only structural search envelope after fitting ordinary heads."""
import sys
import numpy as np
from . import host,editor,search,credit as c
from .records import measure,require,digest,read,archive


def ceiling(anchor,x,y,goals,truth):
    a=editor.candidates(anchor)
    bank=(c.compose(search.pack(anchor)[None],a[None])[0] if len(a)
          else search.pack(anchor)[None])
    g,b,loss=search.calibrate(bank,x,y)
    scores=np.zeros(len(bank))
    hit=np.zeros(len(bank),int)
    for w,target in goals:
        ref=search.simulate(search.pack(truth)[None],w)[0]
        for i in range(0,len(bank),128):
            ix=slice(i,i+128)
            z=search.simulate(bank[ix],w)
            hit[ix]+=np.sum(z==ref,axis=(1,2))
            scores[ix]+=c.errors(z*g[ix,None,None]+b[ix,None,None]-target).sum((1,2))
    scores/=1792
    n=len(a)
    parts={}
    for name,start,end in [('anchor',0,1),('wire',1,1+n),('temporal',1+n,1+2*n),
                           ('coupled',1+2*n,len(bank))]:
        ids=[0]+list(range(start,end))
        j=ids[int(np.argmax(scores[ids]))]
        parts[name]=dict(index=j,q=float(scores[j]),loss=float(loss[j]),hits=int(hit[j]),
                         exact=int(hit[ids].max()),better=int((scores[ids]>scores[0]+1e-12).sum()))
    return dict(blocks=parts,distinct=len(np.unique(bank,axis=0)),count=len(bank),
                scores=digest(scores.tobytes()),values=scores.astype('<f8').tobytes().hex())


def unit(t,z,u):
    g,k=t['g'],t['k']
    require(t['sha']==z['sha']==u['sha'],'tape')
    goals=host.goals(g,k)
    truth=host.device(g,k)[0]
    out={}
    for n,suffix in ((16,''),(32,'-cold')):
        v=z['arms']['reheat-minimum'+suffix]
        row,cost=measure(ceiling,v['s'],t['x'][:n],t['y'][:n],goals,truth)
        r=u['arms']['reheat-minimum'+suffix][str(n)]
        require(abs(r['q']-row['blocks']['anchor']['q'])<1e-11 and v['sha']==r['artifact'],'basis')
        out[n]=dict(row,cost=cost,anchor=v['sha'])
    return dict(g=g,k=k,sha=t['sha'],trials=out)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z,u=[read(m+'-'+b) for m in ('buy','base','grade-base')]
        archive('reach-'+b,lambda g,k:unit(t[g,k],z[g,k],u[g,k]))
