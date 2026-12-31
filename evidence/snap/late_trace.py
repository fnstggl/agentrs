"""Restore the proposal losses obscured by endpoint losses in late.warm."""
from . import diagnose as d
from .records import FIRST,archive,read,measure,require


def reconstruct(r):
    old=r['arms']['start']['body']
    out={}
    for m in ('reopen','repeat','truncate','neutral'):
        v=r['arms'][m]
        tape=r['tapes'][v['source']]
        x,y=tape['x'],tape['y']
        (body,w,_),c=measure(d.issue,r['g']-FIRST,x,y)
        u=v['work']
        require(all(u[field]==w[field]for field in w if field!='errors'),'exact reconstruction')
        err=[d.loss(s['s'],x,y)for s in (old,body)]
        require(body['s']==u['candidate'] and err==u['errors'] and u['kept']==(err[0]<=err[1]),
                'endpoint')
        require((old if u['kept']else body)==v['body'],'choice')
        out[m]=dict(proposals=w['proposals'],errors=w['errors'],endpoints=err,verification=c)
    return dict(g=r['g'],k=r['k'],arms=out)


if __name__=='__main__':
    data=read('late')
    archive('late_trace',lambda g,k:reconstruct(data[g,k]))
