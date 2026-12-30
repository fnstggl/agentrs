"""Second host. Compute complete and cold controls from the recorded paid tape."""
import panel
from panel import play,process,entries,digest,freeze
from contextlib import ExitStack
from host import family,opening,row,test,passive,bind
from rewrite import *
from grade import Program
from audit import ceiling

def synthesize(p,w,y,stages=(44,44),mode='ordered'):
    s=Search(p,mode)
    s.add(w,y)
    for n in stages:s.grow(n)
    return s.snapshot()

def controls(prior,library,a):
    w,y=a['x'],a['y']
    result={}
    for n in (16,32):
        x,z=w[:n],y[:n]
        t=time.process_time_ns()
        out=dict(cold=synthesize(prior,x,z),reversed=synthesize(prior,x[::-1],z[::-1]),
                 randomSearch=synthesize(prior,x,z,mode='shuffle'),
                 fixed=synthesize(prior,x,z,()),replay=synthesize(prior,x[:8],z[:8]))
        s=Search(prior)
        for j in range(0,16,8):
            s.add(x[j:j+8],z[j:j+8])
            s.grow(44)
        if n==32:s.add(x[16:],z[16:])
        out['sparse']=s.snapshot()
        out['cold']['groupCPU']=time.process_time_ns()-t
        t=time.process_time_ns()
        # Index the full set in one pass. Selection is independent of activation order.
        p=eval_many(library[0],x)
        counts=(p^np.asarray(z,dtype=np.uint8)).sum(1)
        delta=np.minimum(counts,n-counts)
        i=int(delta.argmin())
        out['full']=dict(g=library[0][i],loss=int(delta[i]),depth=library[1][i],
                         bill={'graphRows':len(x)*len(p)},cpu=time.process_time_ns()-t)
        result[str(n)]=out
    return result

def pairs(f,seed,n=16):
    # Change a nonunit value consistently throughout a vector. Preserve
    # the equality partition exactly. Never deliver choices to the learner.
    rng=Random(seed)
    used_rows=set()
    out=[]
    calls=0
    for _ in range(30000):
        a=row(rng,True)
        if a in used_rows or max(a)<=8 or any(1<x<9 for x in a):continue
        calls+=1
        if not f(a):continue
        for v in sorted(set(a)-{1}):
            b=tuple(max(a)+1 if x==v else x for x in a)
            if b in used_rows:continue
            calls+=1
            if f(b):continue
            used_rows.update((a,b))
            out.extend((a,b))
            break
        if len(out)==2*n:break
    return out,[1,0]*(len(out)//2),calls

def run(seed,task,ports,judge,p,library):
    twins=family(task,seed)
    w,bill=opening(twins,seed+28000)
    pair=[]
    for side,f in enumerate(twins if task not in ('product','inverse') else twins[:1]):
        arms=play(ports,f,seed,w)
        arms['live']['controls']=controls(p,library,arms['live'])
        stub=arms['live']
        stub['startFixed']=synthesize(p,w,stub['y'][:8],())
        x,y,calls=test(f,seed+36000)
        a,b,t=pairs(f,seed+41000) if task not in ('product','inverse') else ([],[],0)
        check(ceiling(a,b)==len(b)//2)
        send,recv=judge
        results={}
        for name,m,n,e,op in list(entries(arms))+[('initialFixed','live',8,stub['startFixed'],'live')]:
            g=freeze(e['g'])
            raw=compile_graph(g,op)
            send([raw,arms[m]['x'][:n],arms[m]['y'][:n],x+a])
            h,pred=recv()
            errs=[u!=v for u,v in zip(y+b,pred,strict=True)]
            correct=sum(not (left or right) for left,right in zip(errs[128::2],errs[129::2],strict=True))
            check(name not in results)
            results[name]=[128-sum(errs[:128]),h,hex(sum(v<<j for j,v in enumerate(errs))),digest(raw),correct]
        for n in ('16','32'):
            check(results['live'+n]==results['restore'+n] and results['live'+n][:3]==results['sham'+n][:3])
        pair.append(dict(side=side,arms=arms,scores=results,calls=calls,diagnosticCalls=t,diagnosticPairs=len(b)//2))
    if len(pair)==2:
        for m in ports:
            h,k=(a['arms'][m] for a in pair)
            check(h['initial']==k['initial'] and h['events'][0]==k['events'][0])
    return dict(task=task,seed=seed,screen=bill,pair=pair)

def catalog(p):
    seen,_,bill=make(p.roots,p.fs)
    gs=sorted(seen,key=lambda g:(seen[g][1],size(g),g))
    return gs,[seen[g][1] for g in gs]

if __name__=='__main__':
    prior=Prior()
    t=time.process_time_ns()
    library=catalog(prior)
    setup=time.process_time_ns()-t
    with ExitStack() as stack:
        ports={m:stack.enter_context(process('rewrite.py')) for m in panel.MODES}
        judge=stack.enter_context(process('grade.py'))
        for seed in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
            for task in ('batch','both','nested','product','inverse'):
                start=time.monotonic()
                data=run(seed,task,ports,judge,prior,library)
                data.update(librarySetup=setup,elapsed=time.monotonic()-start)
                print(json.dumps(data,separators=(',',':')),flush=True)
