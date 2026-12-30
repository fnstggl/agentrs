"""Host records every request before returning a response. Author verification."""
from pathlib import Path
from contextlib import contextmanager
import time,subprocess,json,sys,hashlib
from source import family,rows,check
from learner import graph,fragment,deploy,predict,TAIL,FLAT
HERE=Path(__file__).resolve().parent

@contextmanager
def child(name):
    with subprocess.Popen([sys.executable,'-B',str(HERE/name)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd=HERE) as p:
        def send(obj):
            p.stdin.write(json.dumps(obj)+'\n')
            p.stdin.flush()
        def recv():
            line=p.stdout.readline()
            if not line:
                raise RuntimeError('no reply')
            return json.loads(line)
        try:
            yield send,recv
            p.stdin.close()
            check(p.wait(timeout=10)==0)
        finally:
            if p.poll() is None:
                p.kill()

def run(seed,f,mode,buy,recv,demo):
    w=rows(seed+100,8)
    y=f(w)
    buy(['episode',[w,y,790500+(seed%17)*37,mode,*demo]])
    log=[]
    for i in range(8):
        op,obj=recv()
        h=obj['word']
        check(op=='buy' and h not in w and type(h)==int and 0<=h<2**24)
        for (idx,loss,flip),p in zip(obj['candidates'],obj['forecast'],strict=True):
            check(int(predict(graph(idx),[h])[0])^(flip*TAIL)==p)
        log.append(obj)
        w.append(h)
        y.append(f([h])[0])
        buy(y[-1])
    op,raw=recv()
    check(op=='lock')
    digest=hashlib.sha256(raw.encode()).hexdigest()
    late=rows(seed+200,16,w)
    w+=late
    y+=f(late)
    buy([late,y[-16:]])
    op,r,cpu=recv()
    check(op=='complete' and raw==deploy(graph(r['events'][-1]['best'][0])))
    result=dict(words=w,labels=y,buys=log,episode=r,sha16=digest,cpu=cpu)
    if mode=='primary':
        buy(['alternatives',[w,y,*demo,seed]])
        op,r,cpu=recv()
        check(op=='complete')
        result.update(rivals=r,control_cpu=cpu)
    return result

def collect(seed,name,p):
    t=time.process_time_ns()
    sources=family(seed)
    demo=rows(seed+300,16)
    cards=[fragment(demo,sources[a](demo)) for a in ['donor','wrong']]
    donorcpu=time.process_time_ns()-t
    f=sources[name]
    results={}
    for mode in ('primary','disagree','blind','passive','reverse'):
        results[mode]=run(seed,f,mode,*p,[a for a,b in cards])
    check(len(set(tuple(v['episode']['initial']['best']) for v in results.values()))==1)
    # Blind and active share the first probe and initial beam, later feedback differs.
    check(results['blind']['buys'][0]==results['primary']['buys'][0])
    return dict(seed=seed,name=name,donors=cards,donorcpu=donorcpu,arms=results)

def grade(record,p):
    send,recv=p
    seed,name=record['seed'],record['name']
    f=family(seed)[name]
    arms=record['arms']
    excluded=[w for a in arms.values() for w in a['words']]+rows(seed+300,16)
    qs=rows(seed+400,128,excluded)
    target=f(qs)
    out={}
    def mark(label,a,n,r,edit='live'):
        g=graph(r['best'][0])
        raw=deploy(g,edit)
        x,y=a['words'][:n],a['labels'][:n]
        send([raw,x,y,qs])
        head,ans=recv()
        check(len(ans)==128)
        if edit!='cut':
            u=predict(g,qs)
            check(((u*head[1])|((TAIL^u)*head[0])).tolist()==ans)
        misses=[(x^y).bit_count() for x,y in zip(ans,target,strict=True)]
        check(label not in out)
        out[label]=[misses.count(0),1280-sum(misses),head,hashlib.sha256(raw.encode()).hexdigest()[:16]]
    check(len({tuple(a['words'][16:]) for a in arms.values()})==1)
    for mode,a in arms.items():
        ep=a['episode']
        check(a['labels']==f(a['words']))
        for n in (16,32):
            mark(mode+str(n),a,n,ep['events'][-1])
        mark(mode+'Plus',a,32,ep['late'])
    a=arms['primary']
    ep=a['episode']
    mark('start',a,8,ep['initial'])
    for k,r in ep['controls8']:
        mark(k+'8',a,8,r)
    for n in (16,32):
        for kind in ('sham','cut','restore'):
            mark(kind+str(n),a,n,ep['events'][-1],kind)
        check(out['primary'+str(n)]==out['restore'+str(n)])
        check(out['sham'+str(n)][:3]==out['primary'+str(n)][:3])
        for k,r in a['rivals']['16'].items():
            mark(k+str(n),a,n,r)
    for k,r in a['rivals']['32'].items():
        mark(k+'New',a,32,r)
    return out

def main(first,count):
    with child('episode.py') as p, child('judge.py') as judge:
        for seed in range(first,first+count):
            for name in ('cascade','mixed','misleading','keep','relabel'):
                t=time.monotonic()
                r=collect(seed,name,p)
                r['scores']=grade(r,judge)
                r['elapsed']=time.monotonic()-t
                print(json.dumps(r,separators=(',',':')),flush=True)

if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
