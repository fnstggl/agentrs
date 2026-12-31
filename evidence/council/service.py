"""Measured repeated service. Read one prefix from its public log per call."""
import json
import sys
import numpy as np
import torch
from lab.council import build,execute,fit
from .fit import score
from .proposals import turn,rank
from .deploy import decide
from .revise import initialize
from .rival import setup,solve_report
from .smooth import mass
from .interface import history,invert
from .records import (CACHE,ROOT,path,archive,read,measure,eligible,canonical,digest,
                      commit_once,require)

METHODS = ('retain','cache','reset','fresh','statistics','projection','score')


def increment(state,x,y):
    start = state.get('n',0)
    a = np.array([x[start:]],np.int32)
    b = np.array([y[start:]],np.int32)^invert(y)
    if not start:
        state.update(logs=np.zeros(2),counts=np.zeros((2,25,25,6)))
    h = np.arange(25)
    prior,c,win = a[:,:,:-1,None],a[:,:,1:,None],b[:,:,:,None]
    other = prior!=h
    for i in range(2):
        weights,z = mass(a,b,25,bool(i))
        counts = state['counts'][i]
        state['logs'][i] += z[0]
        np.add.at(counts,(c,h,win+2*other),weights)
        np.add.at(counts,(c,prior,win+4),(weights*other).sum(-1,keepdims=True))
    state['n'] = len(x)
    p = np.exp(state['logs'][1]-np.logaddexp(*state['logs']))
    value = (1-p)*state['counts'][0]+p*state['counts'][1]
    return torch.from_numpy(value[None].astype(np.float32))


def start_and_slots(name,state,x,y):
    if name=='retain':
        return state.get('n',0),state.get('slots',[])
    if name=='cache':
        for n in range(len(x)-4,0,-4):
            k = canonical([x[:n],y[:n]])
            if k in state:
                return n,state[k][0]
    return 0,[]


def store_size(name,state):
    if name=='cache':
        return sum(len(k)+sum(t.nbytes for t in slots)+len(raw) for k,(slots,raw) in state.items())
    if name=='retain':
        return 8+sum(t.nbytes for t in state['slots'])
    if name=='statistics':
        return 8+state['logs'].nbytes+state['counts'].nbytes
    return 0


def serve(name,model,state,x,y,single):
    n = len(x)
    history(x,y,n)
    work = {}
    if name in ('projection','score'):
        (a,r),w = (solve_report if name=='projection' else score)(x,y)
        work['details'] = w
        raw = build(a,r).dump()
    else:
        net,sha,features = model
        start,slots = start_and_slots(name,state,x,y)
        if name in ('statistics','fresh'):
            start = n-4
        if name=='statistics':
            value = increment(state,x,y)
            features = lambda _x,_y:value
        traces = []
        for j in range(start+4,n+1,4):
            stats,slots,proposals = turn('live',j,net,x,y,slots,features)
            traces.append(stats)
            if not single and name=='cache':
                state[canonical([x[:j],y[:j]])] = (slots,canonical(stats))
        if name=='retain':
            state.update(n=n,slots=slots)
        bank = dict(trace=traces,proposals=proposals[0],utility=proposals[1],theta=sha)
        objective = rank(x,y,bank['proposals'])
        result = decide('live',dict(banks={'live':bank},objective=objective))
        raw = result['raw']
        work.update(bank=bank,objective=objective,key=result['work']['key'])
    z = execute(raw,x)
    head = fit(z,y)
    return dict(raw=raw,work=work,head=head.tolist(),persistent=store_size(name,state),
                sha=digest(canonical([x,y])),bytes=len(raw.encode()))


def session(method,tape,model,single):
    state = {}
    out = {}
    spent = 0.
    for n in ([32] if single else [4,8,16,32]):
        record,fee = measure(serve,method,model,state,tape['x'][:n],tape['y'][:n],single)
        spent += fee['cpu']
        ok = spent<=5 and eligible(fee) and eligible(tape['cost'],10)
        out[str(n)] = dict(record,fee=fee,spent=spent,ok=ok)
    return out


def jobs(tape,model,index):
    runs = {}
    for key in ['sequence','single']:
        order = METHODS[index:]+METHODS[:index]
        runs[key] = {name:session(name,tape,model,key=='single') for name in order}
        runs[key]['order'] = order
        index = (index+3)%len(METHODS)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],runs=runs)


def grade(tape,record,goal):
    from .grade import scores
    require(tape['sha']==record['sha']==digest(canonical([tape['x'],tape['y']])),'public tape')
    reports = {}
    for key,jobs in record['runs'].items():
        arms = {}
        for name in METHODS:
            grades = {}
            for i,v in jobs[name].items():
                n = int(i)
                x,y = tape['x'][:n],tape['y'][:n]
                require(v['sha']==digest(canonical([x,y])),'prefix identity')
                item,cost = measure(scores,v['raw'],x,y,goal,v['ok'])
                require(item['head']==v['head'],'clean refit')
                grades[i] = dict(item,cost=cost)
            arms[name] = grades
        reports[key] = arms
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],runs=reports)


def run(stage):
    tapes = read('tapes-two')
    if stage=='grade':
        records,goals = read('service'),read('goals')
        archive('served',lambda g,k:grade(tapes[g,k],records[g,k],goals[g,k]))
        return
    require(stage=='run','stage')
    if path('service').exists():
        read('service')
        return
    p = CACHE/'service'
    p.mkdir(exist_ok=True,parents=True)
    table,fee = measure(initialize)
    _,load_fee = measure(setup)
    files = lambda:sorted(p.glob('setup-*.json'))
    commit_once(p/f'setup-{len(files())}.json',canonical(dict(learned=fee,ordinary=load_fee)))
    positions = {k:i%len(METHODS) for i,k in enumerate(tapes)}
    archive('service',lambda g,k:jobs(tapes[g,k],table[g-375500]['live'],positions[g,k]))
    commit_once(ROOT/'service-setup.json',canonical([json.loads(f.read_bytes()) for f in files()])+b'\n')


if __name__=='__main__':
    run(sys.argv[1])
