"""Matched incremental service. Only internally generated marshalled data crosses requests."""
import marshal,sys
import numpy as np
from .records import FIRST,archive,read,measure,require,eligible,digest,canonical,total
from .increment import incremental,pad,update
from .search import prepare,nominate,model
from .bind import materialize,best
from .logic import restore
from .edits import signals

METHODS=('cold','sums','retained','erased','memo','whole')
DEADLINES={'many':(8,12,16,32),'single':(32,)}


def losses(data,ids,st,m,n):
    v,y,flag,rows,err,feat,terms=data
    if not len(ids):
        return [],[],[]
    keep=m in ('retained','memo','erased')
    cache=st.get('losses',{})
    next_cache=cache if m=='memo' else {}
    packed=pad(terms)
    target=pad(y)
    active=np.stack(signals(v,rows[ids//3]),axis=1)
    offers=[]
    reused=[]
    seals=[]
    for r,site in enumerate(ids):
        row,j=divmod(int(site),3)
        col,index=map(int,rows[row])
        key=(col,index,j)
        old=cache.get(key,(0,b''))
        values=update(n,old,j,pad(active[r]),packed,target)
        if keep and n<32:
            next_cache[key]=(0,b'') if m=='erased' else (n,values.astype(np.uint8).tobytes())
        k=int(values.argmin())
        loss=int(values[k])
        if err[row]<=loss:
            k=-1
            loss=int(err[row])
        offers.append(dict(loss=loss,code=[col,index,j,k]))
        reused.append(old[0])
        seals.append(digest(values.tobytes()))
    if keep:
        st['losses']=next_cache
    return offers,reused,seals


def serve(x,y,m,net,blob):
    # Only data returned by the preceding request of this in-process stream.
    st=marshal.loads(blob) if blob else {}
    key=canonical([x,y])
    if m=='whole' and key in st:
        return st[key],blob
    data=prepare(x,y) if m in ('cold','whole') else incremental(x,y,st)
    ids,stats=nominate(data,'live',net)
    offers,hits,seals=losses(data,ids,st,m,len(x))
    code,loss=best(*data[:5],offers)
    q=materialize(code,x,y)
    buf=canonical([restore(q).dump(),q['head']['flip']])
    r=dict(prefix=digest(key),code=code,loss=loss,program=q,delivery=digest(buf),
           wire=len(buf),cache=hits,offers=offers,seals=seals,rank=stats)
    if m=='whole':
        st[key]=r
    return r,marshal.dumps(st) if st and len(x)<32 else b''


def stream(t,m,ns):
    net,load=measure(model,t['g']-FIRST,'live',1000)
    bill=load
    ok=eligible(bill) and eligible(t['cost'],10)
    blob=b''
    decisions={}
    for n in ns:
        (r,blob),fee=measure(serve,t['x'][:n],t['y'][:n],m,net,blob)
        bill=total(bill,fee)
        ok=ok and eligible(bill) and len(blob)<=2**20
        decisions[str(n)]=dict(r,request=fee,bill=bill,stored=len(blob),ok=ok)
    return dict(rows=decisions,load=load,prior=net[1])


def unit(t):
    runs={}
    for name,ns in DEADLINES.items():
        j=(t['g']-FIRST+3*(name=='single'))%len(METHODS)
        order=METHODS[j:]+METHODS[:j]
        runs[name]=dict(order=order,streams={m:stream(t,m,ns) for m in order})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],runs=runs)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('tapes-'+b)
        archive('service-'+b,lambda g,k:unit(t[g,k]))
