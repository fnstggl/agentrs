"""Hold parents and contractions fixed while changing which coupled edits are sampled."""
import ctypes as ct
from collections import Counter
from functools import lru_cache
import json
import sys
import numpy as np
from .propose import forecast,lower
from .records import HERE,FIRST,read,archive,measure,require,digest,canonical

SOURCE = {'joint':'real','neutral':'real','ordinary':'flat','scramble':'scrambled'}
ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs'


@lru_cache(1)
def native():
    fn = ct.CDLL(str(HERE/'.cache'/'reserve_exchange.so')).exchange_bank
    fn.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,
                   ct.c_double,ct.c_void_p,ct.c_int]
    fn.restype = ct.c_int
    return fn


def exchange(x,y,bank,guide,weight):
    code = np.array([[m,e,*map(ALPHABET.index,word)] for m,e,_,word in bank],np.int32)
    x,y = (np.ascontiguousarray(v,np.int32) for v in (x,y))
    prior = np.ascontiguousarray(guide,np.float64)
    require(x.shape==y.shape==(len(x),14) and code.shape==(len(bank),26)
            and prior.shape==(24,24),'extent')
    out = ct.create_string_buffer(65536)
    err = native()(len(x),x.ctypes.data,y.ctypes.data,len(bank),code.ctypes.data,
                   prior.ctypes.data,weight,out,len(out))
    require(err==0,'exchange '+str(err)+' '+out.value.decode()[:96])
    return json.loads(out.value)


def rank_terms(x,y,cap):
    terms = Counter()
    for word,row in zip(x,y):
        accepted = []
        for role,reply in zip(word,row):
            if not role:
                continue
            if reply!=y[0][0]:
                accepted.append(role)
            elif len(accepted)<cap:
                terms[tuple(sorted(accepted))] -= 1
                terms[tuple(sorted(accepted+[role]))] += 1
        terms[tuple(sorted(accepted))] -= 2
    return sum(bool(k) and v!=0 for k,v in terms.items())


def billed(x,y,parent,w):
    active = [v[0] for v in parent[:6]]
    sizes = {m:rank_terms(x,y,m+8) for m in (1,2)}
    require(w['search']['problems']==sum(sizes.values()),'objectives')
    require(w['blocks']==135*len(active),'block count')
    excess = w['search']['scored_ranks']-sum(sizes[m] for m in active)
    rates = {sizes[m] for m in active}
    lo,hi = min(rates),max(rates)
    require(lo*w['offers']<=excess<=hi*w['offers'] and
            (hi==lo or (excess-lo*w['offers'])%(hi-lo)==0),'rank terms')


def expand(x,y,h,previous,seed,m):
    require(previous['prefix']==digest(canonical([x,y])),'prefix')
    parent = previous['bank']
    weight = .45 if m in ('joint','scramble') else 0.
    source = digest(canonical(previous))
    if seed['kind']=='single':
        return dict(kind='single',jobs=seed['jobs']),dict(parent=source,identity=True,
            prefix=previous['prefix'],main=previous['main'],bank=parent,best=previous['best'])
    prior,meta = forecast(h,SOURCE[m],x,y)
    require(all(previous[k]==v for k,v in meta.items()),'same evidence')
    out = exchange(x,y,parent,prior,weight)
    w = out['work']
    require(w['best']<=previous['best'],'dropped minimum')
    require(0<=w['triple']<=w['multi']<=w['offers'] and (weight or not w['changed']),'offer counts')
    billed(x,y,parent,w)
    w.update(meta,parent=source,identity=False,prefix=previous['prefix'],weight=weight)
    return out['chosen'],w


def plus(a,b):
    return dict(cpu=a['cpu']+b['cpu'],wall=a['wall']+b['wall'],kib=max(a['kib'],b['kib']))


def unit(t,f,m):
    require(f['sha']==t['sha']==digest(canonical([t['x'],t['y']])),'evidence')
    arms,log = {},{}
    for n,tag in ((16,''),(32,'-cold')):
        record = f['log'][str(n)]
        start = f['arms'][SOURCE[m]+tag]
        (chosen,work),cost = measure(expand,t['x'][:n],t['y'][:n],t['g']-FIRST,record,start,m)
        release = lower(chosen,plus(start['cost'],cost))
        arms[m+tag] = dict(release,parent_cost=start['cost'],repair=cost)
        log[n] = work
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


if __name__=='__main__':
    b = sys.argv[1]
    data = read('tapes-'+b)
    for m in sys.argv[2:] or SOURCE:
        parent = read(SOURCE[m]+'-'+b)
        archive(m+'-'+b,lambda g,k:unit(data[g,k],parent[g,k],m))
