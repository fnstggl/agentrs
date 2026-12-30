"""No references to source, worker, judge, or any held labels."""
from learner import *
import lzma,base64,time,hashlib
from pathlib import Path
from sys import stdin,stdout

weights=np.asarray(json.loads(lzma.decompress(base64.b64decode(Path(__file__).with_name('training.txt').read_bytes())))['weights'])
def emit(obj):
    print(json.dumps(obj,separators=(',',':')),flush=True)
def ask(obj):
    emit(obj)
    return json.loads(stdin.readline())

def fresh(w,y,f,count,mode='ordered',seed=0):
    start=time.process_time_ns()
    m=Search(f)
    m.observe(w,y)
    m.grow(count,mode,seed)
    r=m.snapshot()
    r['cpu']=time.process_time_ns()-start
    return r

def learn(msg):
    first,y,seed,mode,donor,wrong=msg
    u,v=[(tuple(a),k) for a,k in (donor,wrong)]
    s=Search(u)
    s.observe(first,y)
    s.grow(4)
    start=s.snapshot()
    planned=Search(u) if mode=='blind' else s
    if planned!=s:
        planned.observe(first,y)
        planned.grow(4)
    events=[]
    earlier=[]
    if mode=='primary':
        for arm,fragment_ in [('none',None),('wrong',v)]:
            earlier.append([arm,fresh(first,y,fragment_,4)])
    for j in range(8):
        w,obj=offer(planned,seed+j,planned.words,weights,mode)
        obj.update(word=w)
        y1=ask(['buy',obj])
        if mode=='blind':
            planned.observe([w],[obj['forecast'][0]])
            planned.grow(2)
        s.observe([w],[y1])
        s.grow(2)
        events.append(s.snapshot())
    lock=events[-1]
    g=graph(lock['best'][0])
    raw=deploy(g)
    late,yl=ask(['lock',raw])
    after=Search(u)
    after.observe(s.words+late,s.labels+yl)
    for f in s.open:
        # Replay the exact active set as a subset, then add four new parents.
        after.donor=FLAT[f]
        after.grow(1)
    after.donor=u
    after.grow(4)
    result=dict(initial=start,controls8=earlier,events=events,late=after.snapshot(),
                imagined=planned.snapshot() if mode=='blind' else None)
    return result

def alternatives(msg):
    w,y,donor,wrong,seed=msg
    u,v=[(tuple(a),k) for a,k in (donor,wrong)]
    out={}
    for n in (16,32):
        x,t=w[:n],y[:n]
        arms={}
        for a,h,m in [('cold',u,'ordered'),('none',None,'ordered'),('wrong',v,'ordered'),('random',u,'random'),('flat',None,'flat')]:
            arms[a]=fresh(x,t,h,20,m,seed)
        arms['reordered']=fresh(x[::-1],t[::-1],u,20)
        arms['repeat']=fresh(x[:8],t[:8],u,20)
        arms['pool']=fresh(x,t,None,M)
        arms['donorOnly']=fresh(x,t,u,1)
        # Prefix expansion schedule with fewer refreshes but the same nominal width.
        alt=Search(u)
        for j in (8,12,16):
            i=len(alt.words)
            alt.observe(x[i:j],t[i:j])
            alt.grow(4 if j==8 else 8)
        alt.observe(x[16:],t[16:])
        arms['coarse']=alt.snapshot()
        out[n]=arms
    return out

if __name__=='__main__':
    for line in stdin:
        kind,data=json.loads(line)
        t=time.process_time_ns()
        r=learn(data) if kind=='episode' else alternatives(data)
        emit(['complete',r,time.process_time_ns()-t])
