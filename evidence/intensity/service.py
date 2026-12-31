"""Independent clients. One state per method. Final workloads start empty."""
import sys,json
import numpy as np
from .records import FIRST,read,archive,measure,eligible,total,digest,canonical,require
from . import editor,port,inverse,refine
from .train import frozen,signature
from .compile import emit
from .grade import calibrate
from .moments import Running

METHODS=['retain','erase','single','cold','cache','incremental']
ORDERS=(4,8,16,32)


def open_client(g,m):
    prior=None if m in ('refined','incremental') else frozen(g,1000)['true']
    return dict(m=m,prior=prior,n=0,packet=None,stats=Running() if m=='incremental' else None)


def serve(client,x,y):
    n=len(x)
    m=client['m']
    i=client['n']
    packet=client['packet']
    stats=client['stats']
    require(i<n and len(y)==n,'prefix availability')
    client['n']=n
    old=json.loads(packet) if packet else None
    log={}
    size=0
    if m=='incremental':
        stats.update(x[i:],y[i:])
        sp=stats.pick(x,y)
        size=stats.size()
        log['trials']=len(stats.m)**2
    elif m=='refined':
        z=refine.solve_both(x,y)
        sp=z['distilled']
        log['trials']=z['work']['proposals']
    else:
        reuse=False
        if old is not None and m=='cache':
            s=inverse.score(x,y,old)
            reuse=s<=2*160**2*np.size(y)
        if reuse:
            sp=old
            log=dict(reuse=True,trials=0)
        else:
            short=(m in ('retain','erase') and i>0) or m=='single'
            start=old if m=='retain' else None
            sp,l=editor.solve(x,y,client['prior'],start=start,order=(0,1)*(1 if short else 3))
            log=dict(reuse=start is not None,trials=sum(v['raw'] for v in l['path']),
                     trajectory=digest(canonical(l)),rounds=len(l['path'])//2)
        if m in ('retain','cache'):
            client['packet']=canonical(sp)
            size=len(client['packet'])
    graph=emit(sp)
    head=calibrate(graph['raw'],x,y)
    return dict(n=n,read=digest(canonical([x,y])),kept=size,graph=graph,head=head,log=log)


def schedule(t,m,orders):
    client,cost=measure(open_client,t['g'],m)
    rows=[]
    bill=cost
    valid=True
    for n in orders:
        result,c=measure(serve,client,t['x'][:n],t['y'][:n])
        bill=total(bill,c)
        valid=valid and eligible(bill) and result['kept']<=8*1024**2
        rows.append(dict(result,cost=c,cumulative=bill,ok=valid))
    return dict(setup=cost,rows=rows)


def unit(t):
    g,k=t['g'],t['k']
    z={}
    for tag,orders in (('multi',ORDERS),('final',(32,))):
        a=METHODS+(['refined'] if tag=='final' else [])
        j=g%len(a)
        z[tag]={m:schedule(t,m,orders) for m in a[j:]+a[:j]}
    return dict(g=g,k=k,sha=t['sha'],**z)


def verify(t,z,primary):
    from .host import goals,response,device
    from .grade import predict
    g,k=t['g'],t['k']
    goal=goals(g)
    truth=response(*device(g,k),goal)
    result={}
    for tag in ('multi','final'):
        result[tag]={}
        for m,stream in z[tag].items():
            vals=[]
            bill=stream['setup']
            for record in stream['rows']:
                n=record['n']
                x,y=t['x'][:n],t['y'][:n]
                raw=record['graph']['raw']
                require(digest(raw.encode())==record['graph']['sha'],'hash')
                require(record['read']==digest(canonical([x,y])),'evidence')
                h=calibrate(raw,x,y)
                require(h==record['head'],'calibration')
                if m=='cold' and n in (16,32):
                    pub=primary['arms']['live'+('-cold' if n==32 else '')]
                    require(raw==pub['raw'],'original cold')
                bill=total(bill,record['cost'])
                require(bill==record['cumulative'],'billing')
                f=predict(raw,goal)
                b,*w=h['h']
                error=abs((b+f@w)-truth)
                vals.append(dict(n=n,sha=record['graph']['sha'],hits=int((error<=160).sum()),
                                 q=float((error<=160).mean()) if record['ok'] else 0.,
                                 mask=np.packbits(error<=160).tobytes().hex()))
            result[tag][m]=vals
    return dict(g=g,k=k,sha=t['sha'],**result)


def run(b,grade):
    t=read('buy-'+b)
    if not grade:
        return archive('work-'+b,lambda g,k:unit(t[g,k]))
    out=read('work-'+b)
    p=read('learn-'+b)
    def check(g,k):
        z,c=measure(verify,t[g,k],out[g,k],p[g,k])
        return dict(z,cost=c)
    archive('grade-work-'+b,check)


if __name__=='__main__':
    for b in sys.argv[2:]:
        run(b,sys.argv[1]=='grade')
