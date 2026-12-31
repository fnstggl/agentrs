"""Which paid order first disproves a compatible route? No choice uses fresh answers."""
from itinerary import port
from .records import read,RULES,require,canonical
from .compile import emit
from .grade import endpoints,refit
from . import host


def check(i,tape,spec):
    x,y=tape['x'],tape['y']
    v=emit(spec)
    c,counts=refit(v['raw'],x[:16],y[:16])
    require(counts[c]==32,'initial compatibility')
    a=((endpoints(v['raw'],port.paid(x)).reshape(32,2)+c)%4).tolist()
    first=next((j for j in range(16,32) if a[j]!=y[j]),None)
    pages,truth=host.goals(*i)
    g=(endpoints(v['raw'],port.stream(pages))+c)%4
    bad=(g!=truth).nonzero()[0]
    example=None
    if len(bad):
        h=int(bad[0])
        example=dict(index=h,pages=pages[h].tolist(),forecast=int(g[h]),truth=int(truth[h]))
    return dict(g=i[0],k=i[1],sha=v['sha'],spec=spec,head=c,errors=len(bad),fresh=example,
                first=None if first is None else dict(order=first+1,query=x[first],
                                                       forecast=a[first],actual=y[first]))


def cases():
    rows=[]
    for b,stage,m in [('rival','challenge','rival'),('isolate','conditional','specialist')]:
        tapes=read('buy-'+b)
        for i,r in read(stage+'-'+b).items():
            v=r['arms'][m]
            w=v['work']
            if w.get('count',0)<=1:
                continue
            require(i[1] in RULES[3:],'dynamic')
            for spec in (w['offered'] if b=='rival' else [v['spec']]):
                rows.append(dict(check(i,tapes[i],spec),buyer=b,selected=spec==v['spec'],
                                 size=w['count'],cold=r['arms'][m+'-cold']['spec']))
    return rows


if __name__=='__main__':
    print(canonical(cases()).decode())
