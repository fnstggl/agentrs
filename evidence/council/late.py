"""Fork the identical 16-slot checkpoint. Controls vary proposal information only."""
import json
import sys
import numpy as np
from .interface import history
from .records import (CACHE,ROOT,read,archive,measure,require,path,
                      digest,canonical,commit_once,eligible)
from .proposals import turn,rank
from .deploy import bill,decide
from .fit import emit
from .rival import solve_report
from .revise import initialize


def advance(model,x,y,prior,stages):
    """Read only the supplied prefix. Persist ranks for independent restoration."""
    net,sha,features = model
    state = [np.array(o,dtype=np.int32) for o in prior]
    log = []
    for n in stages:
        step,state,final = turn('live',n,net,x,y,state,features)
        log.append(step)
    return dict(theta=sha,trace=log,proposals=final[0],utility=final[1],
                state=[o.tolist() for o in state])


def section(model,x,y,prior,stages):
    history(x,y,len(x))
    require(stages[-1]==len(x),'decision prefix')
    result = advance(model,x,y,prior,stages)
    objective = rank(x,y,result['proposals'])
    row = decide('live',dict(banks={'live':result},objective=objective))
    block = dict(bank=result,objective=objective,prefix=digest(canonical([x,y])),
                 artifact=digest(row['raw'].encode()))
    return row,block


def matched(block,row,prev,n):
    source = prev['blocks'][str(n)]
    name = 'live' if n==16 else 'fresh'
    original = source['banks'][name]
    require(block['prefix']==source['prefix'],'original evidence')
    require(all(original[k]==v for k,v in block['bank'].items() if k!='state'),'original proposals')
    require(all(source['objective']['values'][key]==v
                for key,v in block['objective']['values'].items()),'original objective')
    require(prev['arms'][name if n==16 else 'fresh-cold']['raw']==row['raw'],'changed winner')


def branches(tape,quiet):
    x,y = tape['x'],tape['y']
    for r in [tape,quiet]:
        history(r['x'],r['y'],32)
        require(r['sha']==digest(canonical([r['x'],r['y']])),'source')
    require(all(tape[k][:16]==quiet[k][:16] for k in ['x','y']),'clone')
    require(quiet['x'][16:]==[[0]*9]*16,'neutral')
    return dict(early=(x[:16],y[:16]),mid=(x[:24],y[:24]),late=(x,y),
                replay=(x[:16]*2,y[:16]*2),quiet=(quiet['x'],quiet['y']),
                invert=(x,y[:24]+[[1-v for v in w] for w in y[24:]]),
                restore=(x,y),fresh=(x,y))


def fit(tape,quiet,model,old=None,conventional=None):
    variants = branches(tape,quiet)
    blocks,arms = {},{}
    def add(label,parent,stages):
        x,y = variants[label]
        state = [] if parent is None else blocks[parent]['bank']['state']
        (row,block),fee = measure(section,model,x,y,state,stages)
        total = fee if parent is None else bill(blocks[parent]['cost'],fee)
        if label=='quiet':
            require(eligible(quiet['cost'],10),'neutral buyer cap')
        blocks[label] = dict(block,cost=total,fee=fee)
        arms[label+('' if label=='early' else '-cold')] = dict(row,cost=total)
    add('early',None,[4,8,12,16])
    add('mid','early',[20,24])
    add('late','mid',[28,32])
    for label in ('replay','quiet'):
        add(label,'early',[20,24,28,32])
    add('invert','mid',[28,32])
    add('restore','mid',[28,32])
    for key in ('bank','objective','prefix','artifact'):
        require(blocks['late'][key]==blocks['restore'][key],'restoration')
    if old:
        matched(blocks['early'],arms['early'],old,16)
        arms['fresh-cold'] = dict(old['arms']['fresh-cold'],reused=True)
        arms['projected-cold'] = dict(conventional['arms']['projected-cold'],reused=True)
        require(old['sha']==tape['sha']==conventional['sha'],'reuse')
    else:
        add('fresh',None,[32])
        arms['projected-cold'] = emit(lambda:solve_report(*variants['fresh']))
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],blocks=blocks,arms=arms)


def main(b,stop=0):
    require(b in ['delay','rival'],'schedule')
    stage = 'late-'+b
    if path(stage).exists():
        read(stage)
        return
    p = CACHE/stage
    p.mkdir(exist_ok=True,parents=True)
    table,fee = measure(initialize)
    setups = lambda:sorted(p.glob('setup-*.json'))
    commit_once(p/f'setup-{len(setups())}.json',canonical(fee))
    tapes,quiet = read('tapes-'+b),read('quiet-'+b)
    old,baseline = (read('smoothfit-rival'),read('fit-rival')) if b=='rival' else ({},{})
    archive(stage,lambda g,k:fit(tapes[g,k],quiet[g,k],table[g-375500]['live'],
                                 old.get((g,k)),baseline.get((g,k))),stop)
    if path(stage).exists():
        commit_once(ROOT/(stage+'-setup.json'),canonical([json.loads(f.read_bytes()) for f in setups()])+b'\n')


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
