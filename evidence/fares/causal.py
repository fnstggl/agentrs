"""Targeted and matched legal substitutions on the real selected grouping."""
import sys
import numpy as np
from . import port,fit,grade,search,host
from .records import archive,read,measure,total,require,digest,canonical


def swap(s,i,j):
    m,b,g=s
    if m<2:
        require(i==j==-1,'simple')
        return s
    z=search.pack(s)
    require(0<=i<j<24 and z[i+2]!=z[j+2],'distinct')
    z[i+2],z[j+2]=z[j+2],z[i+2]
    return search.unpack(z)


def pick(s,work):
    if s[0]<2:
        return {'cut':[-1,-1,0],'sham':[-1,-1,0]}
    e=np.frombuffer(bytes.fromhex(work['value']),'<i2').astype(int).reshape(24,24)
    q=np.array(port.assignment(s[2]))
    a,b=np.where(np.triu(q[:,None]!=q[None,:]))
    gain=(q[:,None]==q[None,:])@e
    drop=gain[a,a]+gain[b,b]-gain[a,b]-gain[b,a]+2*e[a,b]
    require(len(a)==216,'neighborhood')
    i=int(drop.argmax())
    d=abs(drop)
    d[i]=d.max()+1
    j=int(d.argmin())
    return {k:[int(a[h]),int(b[h]),int(drop[h])]for k,h in [('cut',i),('sham',j)]}


def trial(t,z):
    v=z['arms']['guide']
    choices,fee=measure(pick,v['s'],v['work'])
    x,y=t['x'][:16],t['y'][:16]
    require(v['prefix']==digest(canonical([x,y])),'origin')
    out={}
    for name,(i,j,change)in choices.items():
        s,c=measure(swap,v['s'],i,j)
        w=dict(i=i,j=j,predicted=change,source=v['sha'])
        code=fit.package(s,w,total(v['cost'],fee,c),v['prefix'])
        require((code['raw']==v['raw'])==(i<0),'structural change')
        out[name]=code
        if name=='cut':
            restored,r=measure(swap,s,i,j)
            back=fit.package(restored,w,total(v['cost'],fee,c,r),v['prefix'])
            require(back['raw']==v['raw'],'restoration')
            out['restored']=back
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=out,audit=None)


def assess(t,z):
    item=trial(t,z)
    marks=grade.unit(t,item,False)
    return dict(item,marks=marks)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        z=read('guided-'+b)
        archive('cuts-'+b,lambda g,k:assess(t[g,k],z[g,k]))
