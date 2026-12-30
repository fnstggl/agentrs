"""Live repair with identical input and answer boundaries to episode.py."""
from episode import ask,emit,weights,alternatives
from invert import *
import sys,time

def review(s,n,reopen):
    s.grow(n)
    if isinstance(s,Repair) and reopen:
        s.reopen(reopen)

def cold(w,y,u,style='inverse',width=20,n=12):
    t=time.process_time_ns()
    s=Repair(u,style)
    s.observe(w,y)
    review(s,width,n)
    return dict(s.snapshot(),cpu=time.process_time_ns()-t)

def all_arms(msg):
    w,y,donor,wrong,seed=msg
    u,v=[(tuple(a),k) for a,k in (donor,wrong)]
    results=alternatives(msg)
    for n in (16,32):
        a=results[n]
        a['directCold']=a['cold']
        for label,frag,style in [('cold',u,'inverse'),('absent',None,'inverse'),('unrelated',v,'inverse'),
                                 ('forwardCold',u,'forward'),('shuffled',u,'random')]:
            a[label]=cold(w[:n],y[:n],frag,style)
        a['reversedCold']=cold(w[:n][::-1],y[:n][::-1],u)
        a['noFresh']=cold(w[:8],y[:8],u)
        # Spend the price of 12 full replacements on direct parent growth instead.
        a['wider']=cold(w[:n],y[:n],u,width=37,n=0)
    return results

def live(msg):
    first,y,seed,mode,donor,wrong=msg
    u,v=[(tuple(a),k) for a,k in (donor,wrong)]
    s=Search(u) if mode=='direct' else Repair(u,'forward' if mode=='forward' else 'inverse')
    s.observe(first,y)
    review(s,4,4)
    start=s.snapshot()
    plan=s
    if mode=='blind':
        plan=Repair(u)
        plan.observe(first,y)
        review(plan,4,4)
    earlier=[]
    if mode=='primary':
        earlier=[('none',cold(first,y,None,width=4,n=4)),('wrong',cold(first,y,v,width=4,n=4))]
    events=[]
    for j in range(8):
        w,obj=offer(plan,seed+j,plan.words,weights,mode)
        obj.update(word=w)
        bit=ask(['buy',obj])
        if plan is not s:
            plan.observe([w],[obj['forecast'][0]])
            review(plan,2,4 if j in (3,7) else 0)
        s.observe([w],[bit])
        review(s,2,4 if j in (3,7) else 0)
        events.append(s.snapshot())
    raw=deploy(graph(events[-1]['best'][0]))
    late,yl=ask(['lock',raw])
    s.observe(late,yl)
    review(s,4,4)
    return dict(initial=start,controls8=earlier,events=events,late=s.snapshot(),
                imagined=plan.snapshot() if mode=='blind' else None)

if __name__=='__main__':
    for line in sys.stdin:
        kind,data=json.loads(line)
        t=time.process_time_ns()
        r=live(data) if kind=='episode' else all_arms(data)
        emit(['complete',r,time.process_time_ns()-t])
