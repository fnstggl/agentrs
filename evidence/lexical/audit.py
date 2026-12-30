"""Replay host receipts and grade fresh D01 graphs. Verification by author."""
import json
import hashlib
import subprocess
import sys
import time
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from panel import HERE, MODES, require
from sources import jobs,tape

sys.path.insert(0,str(HERE.parent/'lab'))
from graph import Program


def read(name,b,mode):
    return json.loads((HERE/f'{name}{b}{mode}.json').read_text())


def validate(name,b,f,r):
    base=next(tape(b))
    words=base[:8]+[q['w'] for q in r['log']]+base[16:]
    require(len(words)==len(set(words))==32)
    require(r['host']['prefixes']==384)
    rows=[[w,f(w)] for w in words]
    for e,row in zip(r['log'],rows[8:16],strict=True):
        require(row==[e['w'],e['y']])
        if e.get('at') is not None:
            p=e['predictions']
            require(p[0][e['at']]!=p[1][e['at']])
            if r['mode']!='blind':
                require(e['choice']==(p.index(e['y']) if e['y'] in p else -1))
    lock=r['lock']
    require(hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()==r['host']['sha16'])
    require(lock['raw']==lock['restore'])
    require(lock['work']['nodes']<=24000 and r['revised']['work']['nodes']<=32000)
    return rows


def requests():
    for name,b,f in jobs():
        base,qs=tape(b)
        held=[f(w) for w in qs]
        require(len(set(qs))==128 and not set(base)&set(qs))
        for mode in MODES:
            r=read(name,b,mode)
            rows=validate(name,b,f,r)
            for n in (16,32):
                lock=r['lock']
                arms={mode:lock['raw']}
                if n==32:
                    arms[mode+'_revised']=r['revised']['raw']
                if mode=='primary':
                    for a in ['cut','sham','restore','target','parent']:
                        if a in lock:
                            arms[a]=lock[a]
                    arms.update({a:d['raw'] for a,d in r['base'].items()})
                    if n==32:
                        arms.update({a+'_new':d['raw'] for a,d in r['fresh'].items()})
                for a,raw in arms.items():
                    yield name,b,n,a,raw,rows[:n],qs,held


def grade(job):
    name,b,n,a,raw,rows,qs,held=job
    if raw is None:
        return [name,b,n,a,None,0,0,None,0,None]
    payload=json.dumps([raw,rows,qs])
    before=time.perf_counter()
    p=subprocess.run([sys.executable,'-I','-B',str(HERE.parent/'latent_lab'/'verify.py'),'--deploy'],
                     text=True,input=payload,capture_output=True,check=True)
    elapsed=time.perf_counter()-before
    head,answers=json.loads(p.stdout)
    graph=Program.load(raw)
    stats=[[0,0],[0,0]]
    for w,y in rows:
        for bit,t in zip(graph.run(list(map(int,w))),y,strict=True):
            stats[bit][int(t)]+=1
    require(head==[int(u<v) for u,v in stats])
    whole=sum(x==y for x,y in zip(held,answers,strict=True))
    bits=sum(x==y for x,y in zip(''.join(held),''.join(answers),strict=True))
    counts=defaultdict(Counter)
    for w,y,pred in zip(qs,held,answers,strict=True):
        s=graph.initial
        for x,t,out in zip(map(int,w),y,pred,strict=True):
            counts[s,x][t]+=1
            s,o=graph.step(s,x)
            require(head[o]==int(out))
    lower=sum(min(c['0'],c['1']) for c in counts.values())
    require(lower<=3072-bits)
    return [name,b,n,a,head,whole,bits,hashlib.sha256(raw.encode()).hexdigest(),lower,elapsed]


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as ex:
        for item in ex.map(grade,requests()):
            print(json.dumps(item,separators=(',',':')),flush=True)
