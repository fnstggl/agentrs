"""Read logged observations, independently reconstruct outputs and score.
The optional second pass replays the exact buyer on recorded histories.
"""
import json,sys
from pathlib import Path
from random import Random
from copy import deepcopy
from .check_field import _require,_graph,_answer,_decode,_measure,_labels,_edits,device


def grade(g,rows,target):
    return list(_measure(_graph(g),_labels(g,rows),target))


def audit(r):
    key=r['key']
    base,h=device(key,r['kind'])
    def draw(k,n):
        return [_answer(h,_decode(x,k)) for x in Random((key+5)*100+k).sample(range(4**k),n)]
    initial=draw(5,8)
    tail=draw(7,16)
    _require(r['first']['q']==grade(r['first']['g'],initial,h),'initial')
    for a in ('learned','blind','fixed','cover','pool','chance'):
        v=r[a]
        ev=v['events']
        _require(len(ev)==len(set(tuple(e['w']) for e in ev))==8,'queries')
        _require(v['bill']['letters']==48 and v['bill']['fee']==8,'charge')
        _require(v['bill']['passive']==sum(e['j']==-1 for e in ev)==8-v['bill']['active'],'purchases')
        data=initial[:]
        stopped=False
        for e in ev:
            _require(len(e['w'])==6 and all(t in range(4) for t in e['w']),'alphabet')
            _require(-1<=e['j']<24 and 0<=e['generated']<=12,'choices')
            if a!='chance':
                stopped=stopped or e['top']==0
                _require(stopped==(e['j']==-1),'stop')
            _require((e['other'] is None)==(e['votes']==1),'forecast disagreement')
            if 0<=e['j']<e['generated']:
                _require(e['votes']>1,'generated word fails to separate')
            data.append(_answer(h,e['w']))
        g=v['g']
        broken=deepcopy(g)
        if v['edits']:
            _,s,j,*_=v['edits'][0]
            broken[s][j]=base['graph'][s][j]
        _edits(base,dict(edits=v['edits'],graphs=dict(fixed=base['graph'],live=g,restore=g,edge=broken)))
        def check_both(x):
            _require(x['start']==grade(x['g'],data,h) and x['late']==grade(x['g'],data+tail,h),'fit')
        check_both(v)
        if a in ('learned','fixed'):
            c=v['checks']
            for k in ('cut','restored','restart'):
                check_both(c[k])
            _require(c['revised']['q']==grade(c['revised']['g'],data+tail,h),'revision')
            _require(c['cut']['g']==broken and c['restored']['g']==g,'substitution')
    return True


def verify(root):
    n=0
    for i in range(8):
        for k in ('compound','nested','keep','relabel'):
            path=Path(root)/f'dialogue_{i}_{k}.jsonl'
            rows=list(map(json.loads,path.open()))
            _require([r['key'] for r in rows]==[862000+i*100+j for j in range(16)],'allocation')
            for r in rows:
                _require(r['kind']==k,'kind')
                n+=int(audit(r))
    return n


def reproduce(root,i):
    from .dialogue_run import trial,teach,practice
    fits=list(map(json.loads,Path('dialogue_train.jsonl').open()))
    regenerated=teach(practice(i))
    _require(regenerated['weights']==fits[i]['weights'],'fit')
    n=0
    for k in ('compound','nested','keep','relabel'):
        path=Path(root)/f'dialogue_{i}_{k}.jsonl'
        for row in map(json.loads,path.open()):
            again=json.loads(json.dumps(trial(row['key'],k,regenerated['weights'])))
            for x in (row,again):
                for a in ('learned','blind','fixed','cover','pool','chance'):
                    del x[a]['bill']['cpu_ns']
            _require(row==again,'replay')
            n+=1
    return n

if __name__=='__main__':
    print(verify(sys.argv[1]) if len(sys.argv)==2 else reproduce(sys.argv[1],int(sys.argv[2])))
