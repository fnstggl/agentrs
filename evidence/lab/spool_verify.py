"""Reconstruct and grade the buffer study without any solver imports."""
from collections import Counter
from pathlib import Path
import sys,subprocess,json,hashlib
from .worlds.spool import device
from .stream_verify import _fit,_walk,_score
from .stream_crosscheck import count

CHILD="""
import sys,runpy,json
program=runpy.run_path(sys.argv[1])['Program']
raw,states,words=json.load(sys.stdin)
p=program.load(raw)
json.dump([p.initial,[[p.step(tuple(s),a) for a in range(4)] for s in states],
           [p.run(w+[0]) for w in words]],sys.stdout)
"""

def physical(m):
    assert 1<=len(m)<=5 and all(len(r)==4 and all(type(v) is int and -3<=v<len(m) for v in r) for r in m)
    states=[[0]*len(m)]
    g=[]
    for s in states:
        row=[]
        for column in zip(*m,strict=True):
            t=[(s+[2,1,0])[v] for v in column]
            if t not in states:states.append(t)
            row.append(states.index(t))
        g.append(row)
    return g,states

def projection(g,states,d):
    votes=[[0]*4 for _ in range(3)]
    for w,y in d:
        for j,v in zip(_walk(g,w),y,strict=True):
            votes[states[j][0]][v]+=1
    labels=[r.index(max(r)) for r in votes]
    return [labels[s[0]] for s in states]

def isolate(raw,g,s,l,d):
    words=[w for w,y in d]
    out=subprocess.check_output([sys.executable,'-I','-B','-S','-c',CHILD,
        str(Path(__file__).with_name('graph.py').resolve())],
        input=json.dumps([raw,s,words]),text=True,timeout=15)
    initial,steps,traces=json.loads(out)
    assert initial==s[0]
    assert steps==[[[s[t],l[i]] for t in row] for i,row in enumerate(g)]
    assert traces==[[l[i] for i in _walk(g,w)] for w in words]

def back(m,w,labels):
    # Predict each output by pursuing dependencies into earlier prefixes.
    answers=[]
    for j in range(len(w)+1):
        i=0
        for a in reversed(w[:j]):
            i=m[i][a]
            if i<0:
                answers.append(labels[-1-i])
                break
        else:answers.append(labels[0])
    return answers

def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()

def check(r,h,i,clean=True):
    k=r['kind']
    assert k==('short','long','splice','keep','relabel')[i%5] and r['seed']==61000000+100*h+i//5
    b,t,w=device(r['seed'],k)
    d=r['data']
    assert w==[tuple(x) for x,y in d[:8]]
    labels=list(dict.fromkeys(v for x,y in d[:8] for v in y))
    assert len(labels)==3 and [len(x) for x,y in d]==[6]*8+[10]*8+[12]*16
    for rows in [d,*r['extra'].values()]:
        for x,y in rows:
            assert [t['labels'][i] for i in _walk(t['graph'],x)]==y
    z=r['live']
    bank=[]
    assert len(z['events'])==8
    for j,item in enumerate(z['events'],8):
        e=item['before']
        assert digest(e)==item['seal'] and e['prior']==digest(d[:j])
        assert e['carried']==bank and e['word']==d[j][0]
        assert e['predictions']==[back(m,e['word'],labels) for m in e['candidates']]
        bank=[m for m,y in zip(e['candidates'],e['predictions'],strict=True) if y==d[j][1]]
        assert bank==item['survivors']
    g=r['graphs']
    assert g['live']==z['winner']
    assert z['retained']==(g['live'] in bank)
    assert all(back(m,x,labels)==y for m in z['finalists'] for x,y in d[:16])
    if z['finalists']:assert z['finalists'][0]==g['live']
    restored=[row[:] for row in g['cut']]
    if r['edge']:
        j,a,old,new=r['edge']
        assert j==0 and old>=1 and restored[j][a]==new==g['source'][0][a]
        restored[j][a]=old
    assert restored==g['live']
    scores={}
    for name,m in {**g,**{s+'32':v for s,v in r['late'].items()}}.items():
        graph,states=physical(m)
        rows=d if name not in r['extra'] else d[:8]+r['extra'][name]+d[16:]
        points=(32,) if name.endswith('32') else (16,32)
        scores[name]={}
        for n in points:
            flat=count(graph,rows[:n],t)
            assert flat[:2]==_score(graph,_fit(graph,rows[:n]),t)
            out=projection(graph,states,rows[:n])
            scores[name][str(n)]=dict(flat=flat,shared=_score(graph,out,t),states=len(graph))
            if name=='live' and clean:isolate(r['programs'][str(n)],graph,states,out,rows)
    for name,graph in r['flat_tables'].items():
        scores[name]={}
        for n in (16,32):
            flat=count(graph,d[:n],t)
            assert flat[:2]==_score(graph,_fit(graph,d[:n]),t)
            scores[name][str(n)]=dict(flat=flat,shared=flat[:2],states=len(graph))
    return dict(seed=r['seed'],kind=k,scores=scores)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    header,*rows=map(json.loads,(root/f'run{h}.jsonl').read_text().splitlines())
    assert len(rows)==20 and header['history']==h
    with (root/f'grade{h}.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            print(json.dumps(check(r,h,i),separators=(',',':')),file=f,flush=True)
