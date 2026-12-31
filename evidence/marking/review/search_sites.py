"""Independent parent enumeration and ordered offer recovery from paid prefixes."""
from functools import lru_cache
import gzip
from itertools import permutations
import json
from pathlib import Path
import numpy as np
import torch
from marking.review import mark_math as a,learn_read
from marking.review.purchase_check import PRIOR

check = a.check
ROOT = Path('marking')
STORE = Path('work/.cache/marking/learn')
MODELS = dict(init=('live',0),hundred=('live',100),live=('live',1000),shift=('shift',1000),
    repeat=('repeat',1000),extended=('live',10000),rotated=('shift',10000),rehearse=('repeat',10000))
NETWORKS = (*MODELS,'diverse')
FIXED = ('residual','balanced','random','ungrown')
NAMES = NETWORKS+FIXED
CUTS = ('cut','sham','restore')
ARGS = np.array(list(permutations(range(12),4)))
PAIR = np.array(list(permutations(range(12),2)))
MASKS = (1<<np.arange(8))
SUM = np.array([int(i).bit_count() for i in range(256)],np.int32)
LITERAL = 288


@lru_cache(None)
def ledger(big):
    path = ROOT/(('extension' if big else 'learn')+'.json.gz')
    data = json.loads(gzip.decompress(path.read_bytes()))
    return data['training'] if big else data


def weights(group,archive):
    tables = {}
    for name,(label,size) in MODELS.items():
        record = ledger(size>1000)[group][label]
        check((record['h'],record['arm'])==(group,label),'learner group')
        digest = record['ratings'][str(size)]['sha']
        if archive:
            pars = None
        else:
            with np.load(STORE/f'{group}-{label}-{size}.npz',allow_pickle=False) as w:
                pars = [torch.from_numpy(w[f'{i}.{key}']) for i in (0,2,4) for key in ('weight','bias')]
            check(learn_read.checkpoint(pars)==digest,'snapshot')
        tables[name] = pars,digest
    tables['diverse'] = tables['live']
    return tables


def bits(x):
    z = np.asarray(x)
    return (((z[:,:,None]>>np.arange(12))&1).transpose(2,0,1)@MASKS).astype('u1')


def labels(y,flip):
    return ((np.asarray(y)^flip)@MASKS).astype('u1')


def count(words):
    return SUM[words].sum(-1,dtype=np.int32)


def pieces(flags):
    i,j,k,l = ARGS.T
    start = flags[i]&~flags[j]
    end = flags[k]&~flags[l]
    u,v = PAIR.T
    tests = flags[u]&~flags[v]
    old = PRIOR[start,end]
    return start,end,old,np.vstack((flags,~flags,tests,~tests,old))


def columns(g,u,v,z,y):
    err = (g&z)^y
    check(not np.any(err&y),'positive coverage')
    silent = z&~g
    open_ = u&~z
    closed = z&v&~u
    top = [g,u,v,z,g&z,err,silent,open_,closed,u&z,~v&z,u&v]
    masks = [y,err,y>>1,err>>1,y<<1,err<<1,y>>2,err>>2,silent<<1]
    cov = [w&m for w in (u,v,z,g,open_,closed) for m in masks]
    checks = [PRIOR[u|v,g],PRIOR[z,u|v],PRIOR[u,g|v],PRIOR[u&g,v],closed<<1,g<<1,(u&~g)<<1]
    cols = top+cov+[t&m for t in (y,err) for m in checks]
    return np.column_stack([count(m) for m in cols]).astype(np.float32)/(8*y.size)


class Prefix:
    def __init__(self,x,y):
        self.v = bits(x)
        self.y = labels(y,y[0][0])
        scores = count(self.v^self.y)
        self.flag = int(scores.argmin())
        self.floor = int(scores.min())
        self.cache = {}
        if not self.floor:
            self.rows = np.empty((0,2),np.int64)
            self.feat,self.cost,self.bank = None,[],[]
            return
        self.u,self.b,self.z,self.bank = pieces(self.v)
        def covers(M):
            return np.where(~np.any(self.y&~M,axis=1))[0]
        col,idx = np.meshgrid(covers(self.v),covers(self.z),indexing='ij')
        self.rows = np.column_stack((col.ravel(),idx.ravel()))
        f,j = self.rows.T
        self.cost = count((self.v[f]&self.z[j])^self.y)
        self.feat = columns(self.v[f],self.u[j],self.b[j],self.z[j],self.y)

    def note(self,x,y):
        return dict(prefix=a.sha([x,y]),rows=len(self.rows),parents=a.sha(self.rows.tobytes()),
                    features=a.sha(self.feat.tobytes()) if len(self.rows) else '',bank=len(self.bank))

    def rank(self,m,params,record):
        n = len(self.rows)
        size = min(24,3*n)
        if not n or m=='ungrown':
            return [],None
        if m=='random':
            rng = np.random.Generator(np.random.PCG64(8970+len(self.y)))
            return rng.choice(3*n,size,replace=False).tolist(),None
        if m in ('residual','balanced'):
            def key(s):
                i,t = divmod(s,3)
                return (int(self.cost[i]),t,i) if m=='residual' else (int(self.cost[i]),i,t)
            return sorted(range(3*n),key=key)[:size],None
        model,seal = params[m]
        if model is None:
            sites = [v['site'] for v in record['offers']]
            r = record['forecast']
            check(r['model']==seal and len(sites)==len(r['estimated'])==
                  (min(n,size) if m=='diverse' else size) and
                  all(0<=s<3*n for s in sites) and len(set(sites))==len(sites) and
                  np.isfinite(r['estimated']).all() and r['estimated']==sorted(r['estimated']),'archived choices')
            return sites,r
        tensors = torch.tensor(self.feat*8)
        pred = (learn_read.forward(model,tensors)[0][-1]*16).numpy()
        if m=='diverse':
            # Lowest per parent, stable order within a tied minimum.
            choices = (3*np.arange(n)+pred.argmin(1)).tolist()
        else:
            choices = list(range(n*3))
        values = pred.ravel()
        sites = sorted(choices,key=values.__getitem__)[:size]
        return sites,dict(model=seal,scores=a.sha(pred.tobytes()),estimated=values[sites].tolist())

    def offer(self,site):
        if site in self.cache:
            return self.cache[site]
        parent,pos = divmod(site,3)
        col,j = self.rows[parent].tolist()
        base = int(self.cost[parent])
        if pos==0:
            raw = self.z[j]&self.bank
        elif pos==1:
            raw = PRIOR[self.u[j]&self.bank,self.b[j]]
        else:
            raw = PRIOR[self.u[j],self.b[j]|self.bank]
        predictions = self.v[col]&raw
        check(not np.any(predictions&~(self.v[col]&self.z[j])),'non-monotone edit')
        values = count(predictions^self.y)
        def first(v):
            best = int(v.argmin())
            return [col,j,pos,best if v[best]<base else -1]
        code = first(values)
        score = int(values[code[-1]]) if code[-1]>=0 else base
        data = dict(site=site,code=code,loss=score,before=base,
                    ties=int(np.count_nonzero(values==score))+int(score==base),
                    exact=int(np.count_nonzero(values==0)),future=a.sha(values.tobytes()))
        self.cache[site] = data,first(values[:LITERAL])
        return self.cache[site]

    def decide(self,name,params,record):
        sites,forecast = self.rank(name,params,record)
        check(len(set(sites))==len(sites)<=24,'site budget')
        if name=='diverse':
            check(len(set(s//3 for s in sites))==len(sites),'one per parent')
        offers,small = [],[]
        for rank,site in enumerate(sites):
            z,stateless = self.offer(site)
            offers.append(dict(z,rank=rank))
            small.append(stateless)
        menu = [(self.floor,[self.flag,-1,-1,-1])]
        if len(self.rows):
            i = int(self.cost.argmin())
            menu.append((int(self.cost[i].item()),self.rows[i].tolist()+[-1,-1]))
        menu.extend((v['loss'],v['code']) for v in offers)
        loss,code = min(menu,key=lambda v:v[0])
        check(a.raw(record)==a.raw(dict(loss=loss,forecast=forecast,offers=offers)),('nomination',name))
        return code,small


def marks(v,factors,code):
    col,r,pos,idx = code
    if r<0:
        return v[col]
    u,b,z,bank = factors
    if idx<0:
        return v[col]&z[r]
    q = bank[idx]
    if pos==0:
        return v[col]&z[r]&q
    if pos==1:
        return v[col]&PRIOR[u[r]&q,b[r]]
    return v[col]&PRIOR[u[r],b[r]|q]
