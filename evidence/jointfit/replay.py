"""Run the submitted D01 graph in fresh Python, then prove equivalence by paired reachability."""
import json
from pathlib import Path
import subprocess
import sys

vm = Path(__file__).resolve().parents[1]/'lab'/'graph.py'
sys.path.insert(0, str(vm.parent.parent))
from lab.graph import Program

def verify(obj, bit):
    p = Program.load(json.dumps(obj))
    seen = set()
    todo = [(p.initial,0,[])]
    for q,y,w in todo:
        if (q,y) in seen:
            continue
        seen.add((q,y))
        for i in range(4):
            nxt,out=p.step(q,i)
            if out!=y:
                return w
            todo.append((nxt,y^int(i==bit),w+[i]))
    return None

def isolated(obj,w):
    payload = json.dumps([json.dumps(obj),w+[0]])
    return json.loads(subprocess.check_output([sys.executable,'-I','-B',str(vm)],input=payload,text=True))

first=json.load(open('first.json'))
later=json.load(open('checked.json'))
assert later['pair'][0]['record']==later['pair'][1]['record']
for i,r in enumerate(later['pair']):
    old=first['events'][i]['program']
    assert verify(old,i)==[0,1]
    print('finite',i,isolated(old,[0,1]),'expected final 1')
    d=r['d']
    g=json.loads(d['lock'])
    assert g==r['record']['paths'][[p['y'] for p in r['record']['paths']].index(d['tape'][-1][1])]['g']
    assert d['program']['nodes'][4][2]==sum(g,[])
    for n in [16,32]:
        # Deterministic continuation for a regression test. No performance comparison.
        tape=d['tape'].copy()
        for j in range(2,n):
            w=[j//4,j%4] if j<16 else [1,j//16,j%4,j//4%4]
            reply=[0]
            for a in w:
                reply.append((reply[-1]+int(a==i))%2)
            tape.append([w,reply])
        counts=[[0]*4 for _ in g]
        for w,reply in tape:
            s=0
            for a,v in zip([None]+w,reply,strict=True):
                if a is not None:
                    s=g[s][a]
                counts[s][v]+=1
        obj=json.loads(json.dumps(d['program']))
        labels=[row.index(max(row)) for row in counts]
        assert obj['nodes'][6][2]==labels
        obj['nodes'][6][2]=labels
        assert verify(obj,i) is None
        cut=json.loads(json.dumps(obj))
        cut['nodes'][4][2][i]=0
        assert verify(cut,i)==[i]
        assert isolated(cut,[i])==[0,0]
        cut['nodes'][4][2][i]=1
        assert cut==obj and isolated(cut,[i])==[0,1]
        assert isolated(obj,[0,1])[-1]==1
        print('conditional',i,n,'all words exact, deletion fails, restore exact')
