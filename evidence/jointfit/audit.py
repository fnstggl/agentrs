"""Second implementation of reference behavior and scoring. Same author."""
import json,sys,copy,subprocess
from pathlib import Path
from itertools import permutations
from collections import Counter
from random import Random

def direct(k,p,w,tags):
    before=[]
    after=[]
    for a,tag in zip(w,tags,strict=True):
        op=p[a]
        if op==0:
            before.append(tag)
            after=[]
        elif op==1:
            if len(before)>k:after.append(before.pop())
        elif k==0:before=[]
        elif after:before.append(after.pop())
        yield before[-1] if before else 0

def color(x):return [1,3,0,2][x%4]

def simulate(g,w,z):
    state=[0]*len(g['table'][0])
    for a,t in zip(w,z,strict=True):
        nxt=[0 if s==-1 else t if s==-2 else state[s] for s in g['table'][a]]
        if a not in g['guard'] or nxt[0]:state=nxt
        yield state[0]

def run_vm():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from lab.graph import Program
    obj,items=json.load(sys.stdin)
    parser=Program(obj)
    raw=copy.deepcopy(obj)
    raw['nodes'][-1][-1]=list(range(25))
    tagging=Program(raw)
    # Zero payload is invalid. Rebind that input entry to a different
    # constant without altering any valid action. All head slots may occur.
    sham=copy.deepcopy(obj)
    assert sham['nodes'][1][0]=='gather'
    sham['nodes'][1][2][0]=1
    dummy=Program(sham)
    answers=[]
    for x in items:
        y=parser.run(x)
        assert dummy.run(x)==y
        answers.append([tagging.run(x),y])
    print(json.dumps(answers))

def clean(obj,items):
    result=subprocess.run([sys.executable,'-I','-B',__file__,'--vm'],
        input=json.dumps([obj,items]),text=True,check=True,capture_output=True)
    return json.loads(result.stdout)

def audit(r,main,post):
    from interface import queries
    from copygraph import choose,induce
    from extend import learn
    k,p=r['source'],r['binding']
    tape=r['tape']
    assert len(tape)==32
    assert r['initial']==[row[:2] for row in tape[:8]]
    assert r['late']==[row[:2] for row in tape[16:]]
    for w,y,c in tape:
        assert y==list(direct(k,p,w,range(1,len(w)+1))) and list(map(color,y))==c
    for j,(decision,y) in enumerate(r['actions'],8):
        assert [decision['w'],y]==tape[j][:2]
        assert decision==json.loads(json.dumps(choose([row[:2] for row in tape[:j]])))
        for g,claim in zip(decision['bank'],decision['forecasts'],strict=True):
            assert list(simulate(g,decision['w'],range(1,len(y)+1)))==claim
    for n in (8,16,32):
        match=[[q,list(b)] for q in (0,1) for b in permutations(range(3))
               if all(list(direct(q,b,w,range(1,len(w)+1)))==y for w,y,c in tape[:n])]
        assert match==r['library'+str(n)]==[[k,p]]
        shuffled=[row[:2] for row in tape[:n]]
        Random(48).shuffle(shuffled)
        assert induce(shuffled)[0]==r['locks'][{8:'initial',16:'live',32:'all32'}[n]]
        assert learn(shuffled)[0]==post['models'][str(n)]
    held=list(queries(p))
    truth=[list(direct(k,p,w,x)) for w,x in held]
    q=[[25*a+t for a,t in zip(w,tags)] for w,tags in held]
    collisions=sum(any(w==v and tags==list(range(1,len(w)+1)) for v,y,c in tape) for w,tags in held)
    assert collisions==0 and len(q)==128
    def check(obj,g,n):
        if 'failed' in obj:
            assert len(g['table'][0])>32
            return 0
        counts=[Counter() for _ in range(25)]
        fitted=0
        for w,y,c in tape[:n]:
            z=list(simulate(g,w,range(1,len(w)+1)))
            fitted+=z==y
            for s,t in zip(z,c,strict=True):counts[s][t]+=1
        assert fitted==obj['fit']
        head=[max(range(4),key=d.__getitem__) for d in counts]
        assert head==obj['program']['nodes'][-1][-1]
        pairs=clean(obj['program'],q)
        rows=[]
        for (w,tags),y,(raw,value) in zip(held,truth,pairs,strict=True):
            assert raw==list(simulate(g,w,tags))
            assert [head[z] for z in raw]==value
            rows.append([int(y==raw),int(value==list(map(color,y))),sum(a==b for a,b in zip(y,raw)),len(y)])
        assert rows==obj['scores'] and list(map(sum,zip(*rows)))==obj['totals']
        return 1
    checked=0
    for name,g in r['locks'].items():
        for n in ([32] if name=='all32' else [16,32]):
            checked+=check(main['results'][name+str(n)],g,n)
    for name,g in post['models'].items():
        for n in ([32] if name=='32' else [16,32]):
            checked+=check(post['output'][name+'_'+str(n)],g,n)
    out=post['output']
    for n in (16,32):
        key='16_'+str(n)
        assert out[key]==out['restore_'+str(n)]
        assert out[key]['totals'][0]==128 and out['cut_'+str(n)]['totals'][0]<128
        # All cold color failures correspond to uncalibrated tags.
        seen=set(v for _,y,_ in tape[:n] for v in y)
        misses=[j for j,y in enumerate(truth) if any(v not in seen and color(v)!=0 for v in y)]
        assert misses==[i for i,s in enumerate(out[key]['scores']) if not s[1]]
        print(k,n,'seen',sorted(seen),'missing-color streams',len(misses),
              'first 96 raw',sum(t[0] for t in main['results']['live'+str(n)]['scores'][:96]))
    a,b=[copy.deepcopy(out['16_'+str(n)]['program']) for n in (16,32)]
    for obj in (a,b):obj['nodes'][-1][-1]=[]
    assert a==b
    print(k,'verified',checked,'fresh deployments, unique library entry after 8, shared graph, exact recovery')

if __name__=='__main__':
    if len(sys.argv)>1:
        run_vm()
    else:
        for row in zip(*(map(json.loads,open(f+'.jsonl')) for f in ['tapes','scores','post']),strict=True):
            audit(*row)
