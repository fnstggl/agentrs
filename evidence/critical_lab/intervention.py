from order import *
from certify import orientation
from audit import read,subsets
from project import inputs,project
from screen import fresh
from emit import emit
import json,time

def run(r):
    t0=time.process_time()
    i,kind=r['seed'],r['kind']
    ask=project(i,kind)
    init,late,q=inputs(i)
    tape=r['first'].copy()
    assert tape==[[x,ask(x)] for x in init]
    w=np.array(json.loads(Path('prior.json').read_text())['w'])
    s=np.random.default_rng([i,921])
    goal=s.integers(1,32,(96,10))
    # No source, grant, clock or activity labels are passed to resolve or design.
    bank=[]
    events=[]
    def update(tape,old,rng):
        b=Belief(tape)
        p=b.weights(w)
        d=Resolve(b)
        g,u=d.sample(p,rng,old)
        return g,u,dict(d.bills),p
    for n in range(8,17):
        bank,u,bill,p=update(tape,bank,s)
        assert all(orientation(g) is not None for g in bank)
        certain=len(bank)==1 and not u
        e=dict(n=n,bank=bank,censored=u,work=bill,proved=certain)
        events.append(e)
        if n==16:break
        if len(bank)>1:
            x,fore,v,cost=design(bank,s,goal,p)
        else:
            # If all pairs are settled, stop premium design. If timed out,
            # directly probe an unresolved pair. Every iteration gets one row.
            x=(M[PAIR[u[0].bit_length()-1]] if u else s.integers(1,32,N)).tolist()
            fore=[read(subsets(bank[0]),x)]
            v=0.
            cost=int(bool(u))
        e.update(x=x,predicted=fore,value=v,tried=cost)
        assert fore==[read(subsets(g),x) for g in bank]
        y=ask(x)
        e['actual']=y
        tape.append([x,y])
    cpu=time.process_time()-t0
    lock=paths(bank[0])
    body=emit(lock)
    extension=[[x,ask(x)] for x in late]
    cold={}
    for key,data in [('cold16',tape),('reverse',tape[:1]+tape[:0:-1]),('cold32',tape+extension)]:
        begin=time.process_time()
        others,un,work,p=update(data,[],np.random.default_rng([i,921]))
        cold[key]=dict(bank=others,censored=un,work=work,cpu=time.process_time()-begin)
    names=['live','cut','sham','restore']+list(cold)
    programs=[emit(lock,k) for k in names[:4]]+[emit(paths(cold[k]['bank'][0])) for k in cold]
    assert programs[0]==programs[3]==body
    xs=[x for x,y in tape+extension]+q
    out=fresh(programs,xs)
    grade=np.array([ask(x) for x in xs])
    scores={}
    for name,pred in zip(names,out):
        scores[name]=[int(np.sum(grade[32:]==(pred[32:]+(grade[:n]-pred[:n])[0]))) for n in [16,32]]
    assert np.array_equal(out[0],out[3]) and np.array_equal(out[0],out[2])
    assert np.array_equal(out[0][:16],grade[:16])
    g=r['posthoc']['pair_graph']
    assert not certain or g==bank[0]
    assert all(not e['proved'] or e['bank']==[g] for e in events)
    return dict(seed=i,kind=kind,events=events,cpu=cpu,cold=cold,score=scores,true_graph=g,terms=lock,
        bytes=len(body),exact=g==bank[0],proved=certain,first_proof=next((e['n'] for e in events if e['proved']),None))

if __name__=='__main__':
    for r in map(json.loads,open('results.jsonl')):
        if r['kind'] in ('relay','fork'):
            print(json.dumps(run(r),separators=(',',':')),flush=True)
