"""Development fork. Public prefix, prepaid forecasts, locked graphs, later requests."""
import sys,json,subprocess,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from strata import host
from search import *

def training(s):
    return dict(states=s.states.copy(),cost=dict(s.cost))

def batch(g):
    return graph(g['machine'],g['mask'])

def sham(raw):
    o=json.loads(raw)
    o['nodes'].append(['affine',o['out'],1,0])
    o['out']=len(o['nodes'])-1
    return json.dumps(o,separators=(',',':'),sort_keys=True)

def infer(tape):
    source=iter(tape[8:])
    def lookup(w,forecast):
        x,y=next(source)
        require(x==w)
        return y
    return identify(lookup)

def direct(tape):
    # Strong cheap control knows the two possible timing laws.
    # A live input is certified on probe nine.
    # Its next probe contains adjacent pulses. No geometry used.
    from machine import anchor,decode
    w,v=tape[8]
    pts,word=anchor(0,3)
    require(w==word)
    a=decode(pts,v)
    w,y=tape[9]
    require(set(w)=={a,192})
    return simple if w.count(a)==y else ((0,1,1),(0,1,0))

def experiment(h,k,judge):
    # Calibration is the sole polarity fit. y is normalized before search.
    spec,flip=host.group(h)[k]
    first,_,late=host.public(h)
    seed=431  # identical for every invocation, independent of hidden group
    receipt=[]
    def ask(w,record):
        receipt.append(dict(question=list(w),before=record))
        value=host.read(spec,flip,w)
        receipt[-1]['raw']=value
        return 64-value if receipt[0]['raw']==64 else value
    prefix=[(tuple(w),ask(w,dict(stage='commission'))) for w in first]
    start=time.process_time_ns()
    tape,m,anchor,s,lock,n=learn(prefix,ask,seed)
    runtime={'live':time.process_time_ns()-start}
    info={'live':training(s)}
    history=lock.copy()
    firstlock=batch(lock)
    require(direct(tape)==m)
    arms={'live':lock,'raw':s.chosen(m,tape,False),'old':pick(original,simple,tape),
          'cut':dict(lock,machine=simple),'restore':history}
    def rebuild(name,data,model,steps):
        t=time.process_time_ns()
        alt=Maps(seed)
        alt.revise(data,model,steps)
        arms[name]=alt.chosen(model,data)
        info[name]=training(alt)
        runtime[name]=time.process_time_ns()-t
    # Match the total number of graded maps, including regrades.
    steps=sum(e[1]+1 for e in s.states)-1
    rebuild('pooled16',tape,direct(tape),steps)
    rebuild('replay',tape[:8],simple,steps)
    rebuild('frozen',tape,simple,steps)
    rebuild('reverse',tape[::-1],infer(tape)[0],steps)
    frozen={name:batch(a) for name,a in arms.items()}
    frozen['sham']=sham(frozen['live'])
    require(frozen['live']==firstlock==frozen['restore'])
    # The same 16 passive observations now open for every frozen arm.
    for w in late:tape.append((tuple(w),ask(w,dict(stage='later'))))
    require(len(tape)==32 and len(set(w for w,_ in tape))==32)
    t=time.process_time_ns()
    s.revise(tape,m,12)
    arms['reopen']=s.chosen(m,tape)
    info['reopen']=training(s)
    runtime['extra']=time.process_time_ns()-t
    rebuild('pooled32',tape,direct(tape),steps+13)
    require(all(frozen[name]==batch(arms[name]) for name in frozen if name!='sham'))
    # Oracle field is measured by the judge AFTER deployment. Never a candidate.
    field=[int(host.read(spec,0,[v]+[192]*31)>0) for v in range(192)]
    raw=frozen|{'reopen':batch(arms['reopen']),'pooled32':batch(arms['pooled32']),
                'oracleField':graph(m,field)}
    queries=host.goals(h)
    y=np.array([host.read(spec,flip,w) for w in queries])
    scores={}
    for name,code in raw.items():
        for cap in ((16,32) if name in frozen or name=='oracleField' else (32,)):
            # Fresh deserialization, reset state, polarity fit from first response.
            calibration=receipt[:cap][0]['raw']
            judge.stdin.write(json.dumps([code,calibration,queries])+'\n')
            judge.stdin.flush()
            pred=np.array(json.loads(judge.stdout.readline()))
            require(pred.shape==y.shape==(1024,))
            err=np.abs(pred-y).reshape(2,512)
            scores[name+str(cap)]=dict(correct=(err==0).sum(1).tolist(),ae=err.sum(1).tolist(),
                          digest=hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest())
    for cap in ('16','32'):
        require(scores['live'+cap]==scores['sham'+cap]==scores['restore'+cap])
    return dict(h=h,kind=k,n=n,anchor=anchor,m=m,receipt=receipt,info=info,cpuNS=runtime,
        graphs=raw,scores=scores,locked=firstlock,charge=dict(commission=8,active=8,late=16,
        oracle=192,queries=1024),missedSites=sum(i!=j for i,j in zip(field,lock['mask'])))

if __name__=='__main__':
    with subprocess.Popen([sys.executable,'-I','-B','deploy.py'],stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,text=True) as judge:
        for h in range(int(sys.argv[1]),int(sys.argv[2])):
            for kind in host.KINDS:
                d=experiment(h,kind,judge)
                print(json.dumps(d,separators=(',',':')),flush=True)
        judge.stdin.close()
        require(judge.wait()==0)
