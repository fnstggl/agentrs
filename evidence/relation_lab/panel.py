"""The host commits each purchase and graph before disclosing replies."""
from contextlib import contextmanager,ExitStack
import json,sys,subprocess,time,hashlib
from host import *
from synth import compile_graph

MODES=('live','blind','entropy','random')
@contextmanager
def process(file):
    with subprocess.Popen([sys.executable,'-B',file],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        def send(o):
            p.stdin.write(json.dumps(o)+'\n')
            p.stdin.flush()
        def receive():
            s=p.stdout.readline()
            check(s)
            return json.loads(s)
        try:
            yield send,receive
            p.stdin.close()
            check(p.wait(timeout=20)==0)
        finally:
            if p.poll() is None:p.kill()

def freeze(g):
    return tuple(tuple(tuple(a) for a in c) for c in g)

def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()

def play(ports,f,seed,w):
    arms={}
    for m,(send,receive) in ports.items():
        y=list(map(f,w))
        send([m,w,y,200000+97*seed])
        arms[m]=dict(x=list(w),y=y,events=[])
    for j in range(8):
        for m,(send,receive) in ports.items():
            a=arms[m]
            code,v=receive()
            x=tuple(v['x'])
            check(code=='offer' and len(x)==6 and x not in a['x'] and all(type(i)==int and 1<=i<=8 for i in x))
            check(len(v['two'])==len(v['bits'])==2 and set(v['bits'])<={0,1})
            a['events'].append(v)
            y=f(x)
            a['x'].append(x)
            a['y'].append(y)
            send(y)
    for m,(_,receive) in ports.items():
        code,raw=receive()
        check(code=='lock')
        arms[m]['lock']=digest(raw)
    late=passive(seed+80001,16,[x for a in arms.values() for x in a['x']])
    for m,(send,_) in ports.items():
        replies=list(map(f,late))
        send([late,replies])
        arms[m]['x']+=late
        arms[m]['y']+=replies
    for m,(_,receive) in ports.items():
        code,r=receive()
        check(code=='end' and digest(compile_graph(freeze(r['log'][-1]['g'])))==arms[m]['lock'])
        arms[m].update(r)
    check(all(a['initial']==arms['live']['initial'] for a in arms.values()))
    check(arms['live']['events'][0]==arms['blind']['events'][0])
    return arms

def entries(arms):
    for mode,a in arms.items():
        for n in (16,32):
            yield mode+str(n),mode,n,a['log'][-1],'live'
        yield mode+'Plus',mode,32,a['late'],'live'
    live=arms['live']
    yield 'initial','live',8,live['initial'],'live'
    for n in (16,32):
        for edit in ('cut','sham','restore'):
            yield edit+str(n),'live',n,live['log'][-1],edit
        for name,e in live['controls']['16'].items():
            yield name+str(n),'live',n,e,'live'
    for name,e in live['controls']['32'].items():
        yield name+'New','live',32,e,'live'

def verify(arms,judge,q,z):
    send,receive=judge
    out={}
    for name,mode,n,e,edit in entries(arms):
        a=arms[mode]
        raw=compile_graph(freeze(e['g']),edit)
        send([raw,a['x'][:n],a['y'][:n],q])
        head,p=receive()
        mask=sum((u!=v)<<j for j,(u,v) in enumerate(zip(p,z,strict=True)))
        check(name not in out)
        out[name]=[len(q)-mask.bit_count(),head,hex(mask),digest(raw)]
    for n in ('16','32'):
        check(out['live'+n]==out['restore'+n] and out['live'+n][:3]==out['sham'+n][:3])
    return out

def panel(lo,num):
    with ExitStack() as stack:
        ports={m:stack.enter_context(process('run.py')) for m in MODES}
        judge=stack.enter_context(process('grade.py'))
        for i in range(lo,lo+num):
            for task in ('batch','both','nested','product','inverse'):
                f,g=family(task,i)
                w,bill=opening((f,g),i+28000)
                pair=[]
                for k,h in enumerate((f,g) if task not in ('product','inverse') else (f,)):
                    t=time.monotonic()
                    arms=play(ports,h,i,w)
                    qs,z,calls=test(h,i+36000)
                    scores=verify(arms,judge,qs,z)
                    pair.append(dict(side=k,arms=arms,scores=scores,calls=calls,elapsed=time.monotonic()-t))
                if len(pair)>1:
                    for m in MODES:
                        a,b=[v['arms'][m] for v in pair]
                        check(a['initial']==b['initial'] and a['events'][0]==b['events'][0])
                print(json.dumps(dict(task=task,seed=i,screen=bill,pair=pair),separators=(',',':')),flush=True)
if __name__=='__main__':
    panel(*map(int,sys.argv[1:]))
