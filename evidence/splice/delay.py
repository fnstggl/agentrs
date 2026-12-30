"""Audit-only upper bounds. Never used by deployment."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
from time import process_time
from lab.graph import check,Program
from work.route import canonical,commit_once
from .obscured import A,artifact,draw,refit,step,majority,floor

ROOT=Path(__file__).parent
KEYS=('early','late','joint','preserve','free')


@lru_cache(1)
def native():
    f=ct.CDLL(os.environ['SPLICE_DELAY_LIB']).delay_limit
    f.argtypes=[ct.c_int]+[ct.POINTER(ct.c_int)]*3
    f.restype=ct.c_int
    return f


def call(table,rows):
    check(0<len(table)<=12 and len(table)%A==0 and len(rows)==96)
    s=len(table)//A
    check(all(type(z) is int and 0<=z<s for z in table))
    inputs=[]
    for w,b in rows:
        check(1<=len(w)<=16 and type(b) is int and 0<=b<2 and all(type(x) is int and 0<=x<A for x in w))
        inputs.extend([b,len(w),*w,*([0]*(16-len(w)))])
    def buf(data):
        return (ct.c_int*len(data))(*data)
    out=buf([0]*10)
    count=native()(s,buf(table),buf(inputs),out)
    check(count==4**len(table))
    return [out[i:i+2] for i in range(0,10,2)]


def expanded(t,code):
    check(0<=code<4**len(t))
    return [2*t[k]+((code>>(2*k+b))&1) for i in range(len(t)//A)
            for b in range(2) for k in range(i*A,i*A+A)]


def rates(table,code,rows):
    t=expanded(table,code)
    def read(z,n):
        return majority(len(z)//A,[step(z,w) for w,y in rows[:n]],[y for w,y in rows[:n]])
    base=read(table,16)
    a=read(t,16)
    b=read(t,32)
    reached=[0]
    same=True
    for i in reached:
        for x in range(A):
            k=t[i*A+x]
            check(k//2==table[(i//2)*A+x])
            same &= a[k]==base[k//2]
            if k not in reached:
                reached.append(k)
    output=[step(t,w) for w,y in rows[32:]]
    y=[v for w,v in rows[32:]]
    def hits(h):
        return sum(h[z]==v for z,v in zip(output,y,strict=True))
    early,late=hits(a),hits(b)
    return [early,late,early+late,late if same else -1,64-floor(output,y)]


def verify(table,rows,result):
    for j,(score,code) in enumerate(result):
        true=rates(table,code,rows)
        check(true[j]==score and score>=0)
        t=expanded(table,code)
        raw=artifact(t)
        vm=Program.load(raw)
        for word,label in rows:
            check(vm.run(word)[-1]==step(t,word))
        goals=[w for w,y in rows[32:]]
        for d,n in enumerate((16,32)):
            pred=refit(raw,rows[:n],goals)
            check(true[d]==sum(x==y for x,(w,y) in zip(pred,rows[32:],strict=True)))


def solve(c,local):
    h,rows,q=draw('test-pair',c['law'],c['index'])
    rows.extend([[w,h.ask(w)] for w in q])
    t=[int(k,16) for k in c['results'][0]['picks']['prior-project'][0]]
    start=process_time()
    result=call(t,rows)
    cpu=process_time()-start
    verify(t,rows,result)
    a,b,ab,p,free=[x[0] for x in result]
    check(a>=local['early'][0] and b>=local['late'][1] and ab>=sum(local['joint'])
          and p>=local['preserve'][1] and free>=local['ceiling'])
    check(rates(t,0,rows)[:2]==local['base'])
    return dict(law=c['law'],index=c['index'],count=4**len(t),cpu=cpu,
                score=dict(zip(KEYS,result,strict=True)))


if __name__=='__main__':
    native()
    p=ROOT/'.cache'/'delay'
    p.mkdir(parents=True,exist_ok=True)
    out=[]
    for case,local in zip(json.loads((ROOT/'projected.json').read_bytes()),
                          json.loads((ROOT/'split.json').read_bytes()),strict=True):
        check((local['law'],local['index'])==(case['law'],case['index']))
        path=p/f"{case['law']}-{case['index']}.json"
        if not path.exists():
            commit_once(path,canonical(solve(case,local['score'])))
        item=json.loads(path.read_bytes())
        check((item['law'],item['index'])==(case['law'],case['index']))
        out.append(item)
        if item['index']==31:
            print(item['law'],[sum(v['score'][k][0] for v in out[-32:]) for k in KEYS],flush=True)
    print(sum(v['count'] for v in out),sum(v['cpu'] for v in out))
    path=ROOT/'delay.json'
    if not path.exists():
        commit_once(path,canonical(out))
    else:
        saved=json.loads(path.read_bytes())
        for seq in (out,saved):
            for item in seq:
                del item['cpu']
        check(saved==out)
