"""Cross-runtime verification from evidence/order. No target or solver state in VM processes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json,sys,subprocess,tempfile

worker="""
import sys,json
from graph import Program
g=Program(json.load(sys.stdin))
assert g.initial==(0,)
found={g.initial}
todo=[g.initial]
table={}
while todo:
    state=todo.pop()
    assert len(found)<=6
    row=[]
    for x in range(10):
        dest,y=g.step(state,x)
        row.append([dest[0],y])
        if dest not in found:
            todo.append(dest)
            found.add(dest)
    table[state[0]]=row
print(json.dumps(table))
"""
def check(line):
    h,k,twin,n,name,g=json.loads(line)
    a=tasks[h,k,twin]['scores'][str(n)][name]
    p=a['p']
    # Analytic check for every event in every reachable state, including absorbing state.
    expected={}
    for i in range(len(p)+1):
        row=[]
        for x in '0123456789':
            dest=i+int(p[i:i+1]==x)
            row.append([dest,a['head'][int(dest==len(p))]])
        expected[str(i)]=row
    proc=subprocess.run([sys.executable,'-I','-S','-c',worker],cwd=folder,
             text=True,input=json.dumps(g),capture_output=True,check=True)
    assert json.loads(proc.stdout)==expected
    return (h,k,twin,n,name),g

tasks={}
for f in sorted(Path('.').glob('87[02]??.json')):
    for t in json.loads(f.read_text())['tasks']:
        tasks[t['h'],t['k'],t['twin']]=t
assert len(tasks)==320
with tempfile.TemporaryDirectory() as folder:
    worker=Path('../lab/graph.py').read_text().split("if __name__=='__main__':")[0]+worker.replace('from graph import Program','')
    # One interpreter per export. Keep stdout free of anything but its transition table.
    with ThreadPoolExecutor(max_workers=3) as ex:
        graphs=dict(ex.map(check,sys.stdin))
    counts=Counter()
    for key,t in tasks.items():
        for n in (16,32):
            for name in t['scores'][str(n)]:
                g=graphs[*key,n,name]
                counts['first' if key[0]<87200 else 'second']+=1
            assert graphs[*key,n,'live']==graphs[*key,n,'restore']
            assert graphs[*key,n,'live']!=graphs[*key,n,'cut']
        def stripped(m):
            g=json.loads(json.dumps(graphs[*key,m,'live']))
            g['nodes'][g['out']][2]=[0,0]
            return g
        assert stripped(16)==stripped(32)
print(json.dumps(dict(tasks=len(tasks),fresh_processes=len(graphs),panels=counts),sort_keys=True))
