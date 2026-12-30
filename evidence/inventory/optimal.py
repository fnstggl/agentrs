"""Exact terminal risk by latent multiplicity. No hidden-law inputs to synthesis."""
from math import prod
from time import process_time
import resource
import numpy as np

from lab.bench import MASK, MEMBER, OK, condition, evaluate
from lab.utility import compatible
from lab.graph import Program, check
from .rivals import competitor
from .practice import ROOT,TMP
from .study import deploy, code
from .host import goals,world
from work.route import canonical,commit_once
import json


def posterior(data):
    support=compatible(data,MASK,0)
    weight=np.zeros((5,len(MASK)),np.int64)
    for columns in MEMBER:
        allowed=support&columns
        counts=allowed.sum(1).tolist()
        n=prod(counts)
        if n:
            for i,m in enumerate(counts):
                weight[i]+=allowed[i]*(n//m)
    total=int(weight[0].sum())
    check(np.all(weight.sum(1)==total))
    success=weight@OK.astype(np.int64)
    return total,success


def compile_rules(majority):
    nodes=[]
    cache={}
    def n(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=n('input')
    no=n('constant',0)
    yes=n('constant',1)
    bit=[]
    for j in range(8):
        z=n('read',j)
        b=n('compare',z,yes)
        bit.append(b)
        values=[((a if a<256 else max(0,a-261))>>j)&1 for a in range(517)]
        updated=n('select',b,yes,n('gather',x,values))
        n('write',j,updated)
    def branch(j,values):
        if values.all():
            return yes
        if not values.any():
            return no
        low=branch(j+1,values[::2])
        high=branch(j+1,values[1::2])
        if low==high:
            return low
        key=j,low,high
        if key not in cache:
            cache[key]=n('select',bit[j],high,low)
        return cache[key]
    out=no
    for i,row in enumerate(majority):
        out=n('select',n('compare',x,n('constant',256+i)),branch(0,row),out)
    vm=Program(dict(initial=[0]*8,nodes=nodes,out=out))
    check(len(vm.ops)<=180)
    return vm.dump()


def synthesize(data):
    total,success=posterior(data)
    if not total:
        return code(competitor(condition(data))),0,None
    truth=2*success>total
    raw=compile_rules(truth)
    vm=Program.load(raw)
    check(all(vm.run([m,256+i])[-1]==truth[i,m] for i in range(5) for m in range(256)))
    flip=data[0][1][0]
    for (i,m,f),y in data:
        check([int(truth[i,m])^flip,int(truth[i,255 if f else m])^flip]==y)
    return raw,total,success/total


def expected(probability,trees):
    q=1-.28*.65**2
    density=np.array([q**j.bit_count()*(1-q)**(8-j.bit_count()) for j in range(256)])/5
    def quality(guess):
        return float(np.where(guess,probability,1-probability).sum(0)@density)
    best=quality(probability>.5)
    values={'optimal':best}
    for name,spec in trees.items():
        # All return candidates considered here are nondepleting.
        if spec[5]:
            continue
        bits=np.array([(np.arange(256)&m)==m for m in spec[:5]])
        values[name]=quality(bits)
        check(values[name]<=best+1.e-10)
    return values


def unit(r,extended):
    h,k=r['group'],r['kind']
    scores={}
    for policy in ('shared','local','blind'):
        data=r['rows'] if policy=='shared' else r['other'][policy]['data']
        raw={}
        stages={}
        for n in (16,32):
            selection,total,prob=synthesize(data[:n])
            raw[str(n)]=selection
            out=deploy(raw,data[:n],goals(h),world(h,k))
            check(all(len(Program.load(v).ops)<=180 for v in raw.values()))
            if n==32:
                check(out['outputs']['16'][0]==stages[16]['outputs']['16'][0])
            if policy=='shared' and k=='return':
                trees={key:r['trees'][key] for key in ('live','pooled','strong','medoid','solo')}
                trees['edited']=extended['trees']['expanded']
                if n==32:
                    trees.update({key:r['trees'][key] for key in ('revision','strong32','medoid32')})
                out['expected']=expected(prob,trees)
            stages[n]=dict(latent=total,nodes=len(Program.load(selection).ops),**out)
        scores[policy]=stages
    return dict(group=h,kind=k,arms=scores)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    def read(f):
        return map(json.loads,(ROOT/f).read_text().splitlines())
    for r,e in zip(read('rows.jsonl'),read('extended.jsonl'),strict=True):
        p=TMP/'optimal-{}-{}.json'.format(r['group'],r['kind'])
        if not p.exists():
            t,c=process_time(),resource.getrusage(-1).ru_utime
            result=unit(r,e)
            result.update(cpu=process_time()-t,child=resource.getrusage(-1).ru_utime-c)
            commit_once(p,canonical(result))
        print(p.read_text(),flush=True)
