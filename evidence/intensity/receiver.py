"""Exactly two open operator slots. No previous sensor, reading or direction."""
import ctypes
import numpy as np
from .secondary import RECEIVER
from .records import FIRST,CACHE,read,archive,measure,total,require,canonical,digest
from .solve import release
from .editor import solve
from .train import frozen
from .inverse import ATOM


def native(x,y):
    f=ctypes.CDLL(str(CACHE/'short.so')).short_fit
    f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3
    f.restype=ctypes.c_int
    a,b=np.ascontiguousarray(x,dtype='i4'),np.ascontiguousarray(y,dtype='f8')
    require(a.shape==b.shape==(12,8),'price')
    result=np.empty((2,2,14),'i4')
    require(not f(96,a.ctypes.data,b.ctypes.data,result.ctypes.data),'short solve')
    return [[[m,d,w] for m,d,*w in sp] for sp in result.tolist()]


def transmit(sp):
    if not any(m for m,_,_ in sp):
        return b''
    return bytes(ATOM.index((m,d)) for m,d,w in sp)


def decode(message):
    if not message:
        return None
    require(type(message) is bytes and len(message)==2 and max(message)<13,'operator codes')
    return [ATOM[i] for i in message]


def wrong(message):
    s=decode(message)
    if not s:
        return b''
    return bytes(ATOM.index(({0:0,1:2,2:3,3:2}[m],1+d%4 if d else 0)) for m,d in s)


def receive(x,y,param,message):
    return solve(x,y,param,layout=decode(message))


def unit(t,donor,opposite,oracle):
    g,k=t['g'],t['k']
    h,load=measure(frozen,FIRST+g-RECEIVER,1000)
    x,y=t['x'],t['y']
    msg,encoding=measure(transmit,donor['sp'])
    channels={'transfer':msg,'delete':b'','wrong':wrong(msg),'restore':msg,
              'mislead':transmit(opposite['sp']),'oracle':oracle}
    arms,logs={},{}
    for label,payload in channels.items():
        (sp,detail),bill=measure(receive,x,y,h['true'],payload)
        arms[label]=release(sp,total(bill,load,encoding))
        logs[label]=dict(message=list(payload),trace=detail,fit=bill)
    (peak,second),cost=measure(native,x,y)
    arms['refined']=release(peak,cost)
    arms['consensus']=release(second,cost)
    require(arms['transfer']['raw']==arms['restore']['raw'] and
            logs['transfer']['trace']==logs['restore']['trace'],'restoration')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,logs=logs,load=load,encoding=encoding,
                discovery=donor['cost'],donor=donor['sha'],opposite=opposite['sha'])


def run():
    from .secondary import target
    t=read('buy-recipient',RECEIVER)
    origin=read('learn-design')
    def single(g,k):
        d=FIRST+g-RECEIVER
        source=origin[d,k]['arms']['live']
        other=origin[d,'Window' if k=='Motion' else 'Motion']['arms']['live']
        truth,_=target(g,k)
        z,c=measure(unit,t[g,k],source,other,transmit(truth))
        return dict(z,cost=c)
    archive('recipient',single,start=RECEIVER)


if __name__=='__main__':
    run()
