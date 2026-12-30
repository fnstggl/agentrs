"""Public parser study. The solver never imports the host or assessor."""
import json,sys,resource
from time import process_time_ns
from .stream_trial import sample,trial
from .stream_session import (train,cold,run,randoms,fit,predict,deploy,WIDTH)
from .stream_verify import audit,_score
from .worlds.stream_edit import device
from .run import digest

KINDS=('escape','nest','keep','relabel')

def budget_restart(base,data,key,cap):
    """Treat online CPU cost as a floor for a favorable batch comparator.
    Finish the last started search. Return best transcript fit, shortest code,
    then prefer the wider solver. No criterion uses exam accuracy."""
    start=process_time_ns()
    attempts=[]
    best=None
    j=0
    while process_time_ns()-start<cap or not attempts:
        w=WIDTH*2**min(3,j//2)
        mode=('diverse','shuffle')[j%2]
        g,bill=cold(base,data,key+j,mode,w)
        m=(g,fit(g,data))
        err=sum(sum(x!=z for x,z in zip(predict(m,v),y)) for v,y in data)
        score=(err,len(g),-w)
        if best is None or score<best:
            winner,selected,best=g,j,score
        attempts.append(dict(width=w,mode=mode,stats=bill,loss=err,identity=digest(g)))
        j+=1
    return winner,dict(cpu_ns=process_time_ns()-start,attempts=attempts,selected=selected)

def packet(seed,kind,policy,blind):
    b,d,q=sample(seed,kind)
    r=trial(seed,kind,policy,library=True)
    # A second set of frozen reconstructions, blind to trials and grader.
    for name,mode,width in [('flat','stream',WIDTH),('flat_wide','diverse',4*WIDTH)]:
        r['graphs'][name],r['bill'][name]=cold(b,r['data'][:16],seed,mode,width,False)
    r['graphs']['timed'],r['bill']['timed']=budget_restart(b,r['data'][:16],seed,r['bill']['live']['cpu_ns'])
    assert r['bill']['timed']['cpu_ns']>=r['bill']['live']['cpu_ns']
    # Graphs for added controls use only the same prefix and first 8 purchases.
    # Persist enough to replay every alternative trajectory.
    others=r['buyers']={}
    for mode in ('blind','cut','fixed','passive','no_challenge'):
        graph,rows,c,ev,_=run(b,d,q,seed,blind if mode=='blind' else policy,mode)
        others[mode]=dict(graph=graph,extra=rows[8:],bill=c,events=digest(ev),
                          choices=[z['index'] for z in ev])
    return r

def grade(row,clean=True):
    start=process_time_ns()
    seed,kind=row['seed'],row['kind']
    base,hidden=device(seed,kind)
    scores=audit(row,clean=clean)
    scores['before']={'8':_score(base['graph'],fit(base['graph'],row['data'][:8]),hidden)}
    # Verify cold chronology, not just a renamed score.
    assert row['graphs']['chronological']==row['graphs']['live']
    for a,x in row['buyers'].items():
        data=row['data'][:8]+x['extra']+row['data'][16:]
        assert len(data)==32 and all(len(w)==10 and y==predict((hidden['graph'],hidden['labels']),w)
                                    for w,y in x['extra'])
        scores['buyer_'+a]={str(n):_score(x['graph'],fit(x['graph'],data[:n]),hidden) for n in (16,32)}
    # Relabel the displays AFTER the graph is frozen. The fresh task uses
    # precisely the same observations with the new display codes.
    perm=[1,3,0,2]
    target=dict(graph=hidden['graph'],labels=[perm[v] for v in hidden['labels']])
    data=[(w,[perm[v] for v in y]) for w,y in row['data']]
    g=row['graphs']['live']
    scores['fresh_display']={str(n):_score(g,fit(g,data[:n]),target) for n in (16,32)}
    return dict(kind=kind,seed=seed,required=len(hidden['graph']),learned=len(g),scores=scores,
                grading_ns=process_time_ns()-start)

def execute(h,path):
    start=process_time_ns()
    def practice():
        return (sample(11900000+h*100+i,'practice') for i in range(16))
    live,blind=train(practice()),train(practice(),blind=True)
    with open(path,'x') as f:
        def record(row):
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)
        record(dict(history=h,live=live,blind=blind))
        for j in range(16):
            seed=12000000+h*100+j
            twins=[]
            for kind in KINDS:
                a=packet(seed,kind,live['weights'],blind['weights'])
                if kind in ('escape','nest'):
                    twins.append(digest([a['data'][:8],a['data'][8][0],a['events'][:1]]))
                record(a)
            assert twins[0]==twins[1]
        record(dict(history=h,cpu_ns=process_time_ns()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def verify(path):
    with open(path) as f:
        rows=list(map(json.loads,f))
    h=rows[0]['history']
    assert rows[-1]['history']==h and len(rows)==66
    for i,r in enumerate(rows[1:-1]):
        assert (r['seed'],r['kind'])==(12000000+h*100+i//4,KINDS[i%4])
        result=grade(r)
        print(json.dumps(result,separators=(',',':')),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='verify':
        verify(sys.argv[2])
    else:
        execute(int(sys.argv[1]),sys.argv[2])
