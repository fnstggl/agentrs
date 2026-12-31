"""Reconstruct proposals independently from paid traces and committed weights."""
from collections import Counter
from functools import lru_cache
import ctypes as ct
import gzip
import json
import os
from pathlib import Path
from random import Random

import numpy as np
import torch
from council.review import pilot_source as s
if __package__:
    from . import council_numpy as neural
else:
    import council_numpy as neural

check = s.check
NAMES = ('start','short','live','shuffle','flat','fresh')


@lru_cache(None)
def native():
    path = Path('work/.cache/council_insert_check.so')
    api = ct.CDLL(os.environ.get('COUNCIL_INSERT_CHECK_LIB',str(path))).reference_ballots
    api.argtypes = [ct.c_void_p]*3
    api.restype = ct.c_int
    return api


def improve(x,m,op=None):
    orders = np.array(x,dtype=np.int32,order='C',copy=True)
    margins = np.ascontiguousarray(m,dtype=np.int32)
    check(orders.shape==(13,3,25) and margins.shape==(25,25),'dimensions')
    check(np.max(np.abs(margins.astype(np.int64)))<=1000 and
          np.array_equal(margins,-margins.T),'margin domain')
    bills = np.zeros((13,4),dtype=np.int32)
    status = (native() if op is None else op)(orders.ctypes.data,margins.ctypes.data,bills.ctypes.data)
    check(status==0,'insertion check')
    return orders,bills


def learned(root):
    agents = json.loads(gzip.decompress((Path(root)/'theta.json.gz').read_bytes()))
    check([r['h'] for r in agents]==list(range(8)),'history weights')
    out = {}
    for h,t in enumerate(agents):
        key = s.GROUPS[h]
        out[key] = {}
        for tag,row in zip(NAMES[:4],t['models'],strict=True):
            check(row['variant']==('trained' if tag=='live' else tag) and row['h']==h
                  and row['sha']==s.digest(row['theta']),'frozen weights')
            out[key][tag] = row['sha'],row['theta'],{
                k:torch.tensor(v,dtype=torch.float32) for k,v in row['theta'].items()}
    return out


def forward(weight,x,y):
    # Match the single-precision operation order so raw byte digests are testable.
    q = neural.features([(x,y)],25,caps=(len(x),))[0]
    used = (q>0).any(-1)
    seen = torch.tensor(used|used.swapaxes(1,2),dtype=torch.float32)[...,None]
    flags = torch.zeros((1,25,25,2))
    flags[:,0,:,0] = 1
    flags[:,:,0,1] = 1
    z = torch.log1p(torch.tensor(q,dtype=torch.float32))
    def layer(tag,t):
        return torch.nn.functional.linear(t,weight[tag+'.weight'],weight[tag+'.bias'])
    def read(tag,t):
        return layer(tag+'.2',torch.tanh(layer(tag+'.0',t)))[...,0]
    pair = torch.cat((z,z.swapaxes(1,2),flags),dim=3)
    enc = torch.tanh(layer('embed',pair))
    basis = (enc*seen).sum(2)/(1+seen.sum(2)).sqrt()
    addr = torch.softmax(layer('address',enc)-5*(1-seen),dim=2)
    hidden = torch.zeros_like(basis)
    params = [weight['cell.'+name] for name in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(3):
        msg = torch.cat((basis,torch.bmm(addr[...,0],hidden),torch.bmm(addr[...,1],hidden)),dim=2)
        hidden = torch.ops.aten.gru_cell(msg[0],hidden[0],*params)[None]
    pooled = torch.cat((hidden[:,0],hidden[:,1:].mean(1),hidden[:,1:].amax(1)),dim=-1)
    f = hidden.unsqueeze(2).repeat(1,1,25,1)
    a = read('duel',torch.cat((f,f.swapaxes(1,2),enc),dim=3))[0]
    return (a-a.T).numpy(),float(read('route',pooled)[0])


def quantize(logits):
    return np.rint(np.tanh(logits.astype(np.float64)*.5)*1000).astype(np.int32)


def predict(bundle,x,y,counts,errors):
    if bundle is None:
        return np.zeros((25,25),np.int32),0.,None
    _,theta,weights = bundle
    raw,route = forward(weights,x,y)
    high,reference = neural.infer(theta,x,y)
    difference = float(np.max(np.abs(raw-high)))
    gap = abs(reference-route)
    errors['logits'] = max(errors['logits'],difference)
    errors['policy'] = max(errors['policy'],gap)
    check(max(difference,gap)<2e-5,'independent numeric forecast')
    m = quantize(raw)
    counts['distinct_precision_entries'] += int(np.sum(m!=quantize(high)))
    counts['route_disagreements'] += int((route>0)!=(reference>0))
    counts['neural_calls'] += 1
    return m,route,s.digest(raw.tobytes())


def initial(m,flat,n,carry):
    r = Random(862000+n)
    def any_order():
        return [0]+s.sample(r,24)
    out = [[list(s.ROLES) for _ in range(3)] for _ in range(13)]
    first = any_order() if flat else [0]+sorted(s.ROLES[1:],key=lambda i:sum(map(int,m[i,1:])))
    out[0][0] = first
    for index in range(1,13):
        alt = any_order()
        if index<=len(carry):
            out[index] = carry[index-1]
        elif index<=8 and not flat:
            out[index] = [first,alt,[0]+alt[:0:-1]]
        else:
            out[index] = [any_order(),alt,any_order()]
    return np.asarray(out,dtype=np.int32)


def code(graph):
    appeal,v = graph
    return ('+' if appeal else '-')+''.join(chr(q+97) for row in v for q in row[1:])


def graph(key):
    check(key[0] in '+-' and len(key) in (25,73),'ballot encoding')
    check(key[0]=='-' or len(key)==73,'mode encoding')
    v = [(0,*(ord(letter)-97 for letter in key[j:j+24])) for j in range(1,len(key),24)]
    result = (key[0]=='+',s.ranks(v))
    check(code(result)==key,'round trip')
    return result


def worth(v,m):
    signature = s.tournament(v)
    gain = sum(int(m[i,j] if signature[i]&(1<<j) else m[j,i]) for i,j in s.PAIRS)
    return signature,gain


def turn(name,n,m,route,digest,carry,final):
    start = initial(m,name=='flat',n,carry)
    output,bills = improve(start,m)
    ballots = []
    utility = []
    outcomes = []
    stored = output.tolist()
    for i,orders in enumerate(stored):
        votes = orders if i else orders[:1]
        v = tuple(tuple(order.index(j) for j in s.ROLES) for order in votes)
        sig,val = worth(v,m)
        ballots.append(v)
        utility.append(val)
        outcomes.append(sig)
    ranked = sorted(range(1,13),key=lambda j:-utility[j])
    leaders = {}
    for i in ranked:
        leaders.setdefault(outcomes[i],i)
    best = list(leaders.values())[:4]
    record = dict(n=n,charges=bills.sum(0).tolist(),values=utility[1:],survival=best,
                  duplicates=12-len(leaders),forecast=digest,route=route,
                  initial=s.digest(start.tobytes()),after=s.digest(output.tobytes()),
                  margin=s.digest(m.tobytes()))
    survivors = [stored[j] for j in best]
    if not final:
        return record,survivors,None
    pool = [(False,(s.ROLES,)),(False,ballots[0])]
    pool.extend((route>0,v) for v in ballots[1:])
    pool.extend((route<=0,ballots[j]) for j in best[:2])
    unique = {}
    for proposal in pool:
        sig,val = worth(proposal[1],m)
        unique.setdefault((proposal[0],sig),(code(proposal),val))
    record['collapsed'] = len(pool)-len(unique)
    return record,survivors,tuple(list(z) for z in zip(*unique.values()))


def verify(name,model,bank,x,y,counts,errors):
    source = 'live' if name=='fresh' else name
    bundle = model.get(source)
    check(bank['theta']==(bundle[0] if bundle else None),'assigned weights')
    prior = []
    stages = [len(x)] if name=='fresh' else range(4,len(x)+1,4)
    for n,saved in zip(stages,bank['trace'],strict=True):
        m,route,sha = predict(bundle,x[:n],y[:n],counts,errors)
        record,prior,last = turn(name,n,m,route,sha,prior,n==len(x))
        for key in record:
            s.same(record[key],saved[key],f'{name} at {n} {key}')
        counts['rounds'] += 1
        counts['slots'] += 13
        counts['duplicate_relations'] += record['duplicates']
        for k,v in zip(('sweeps','tests','sensitive','moves'),record['charges']):
            counts[k] += v
    s.same(last,[bank['proposals'],bank['utility']],'ordered candidate set')
    counts['collapsed'] += record['collapsed']
    counts['candidates'] += len(bank['proposals'])
