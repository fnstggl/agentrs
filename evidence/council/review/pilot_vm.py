"""Full state and input check of interpreted D01 programs."""
from functools import lru_cache

import numpy as np
from joints.review.integer_read import Interpreter
if __package__:
    from . import pilot_source as s
else:
    import pilot_source as s


def machine(appeal,v):
    s.check(type(appeal) is bool,'appeal bit')
    ranks = np.asarray(s.ranks(v))
    return np.sum(ranks[:,:,None]>ranks[:,None,:],axis=0)>len(v)//2


def views(g,tokens,state):
    result,bits = g.step(tokens,state)
    a = [np.broadcast_to(c,tokens.shape) for c in result]
    return np.column_stack(a) if a else np.empty((len(tokens),0),dtype=np.int64),bits


def operands(program, v, edit):
    # Read tables by their operands. A vote compares ranks via a rank
    # difference plus 24. Its only other table is a strict threshold.
    calls = program.instructions
    s.check(program.initial.tolist()==[0]*3 and set(program.writes)=={0,1,2},'program cells')
    votes = len(v)
    banks = {}
    positives = []
    totals = 0
    majority = [int(2*k>votes) for k in range(votes+1)]
    for i,(op,args) in enumerate(calls):
        if op!='gather':
            continue
        src,tab = args
        row = tab.tolist()
        source,indices = calls[src]
        if source=='input':
            j = row[-1]
            s.check(0<=j<votes and row==[*v[j],j],'challenge rank operand')
            banks[i] = ('own',j)
        elif source=='read':
            key,j = divmod(row[-1]-8,3)
            expected = 1 if edit=='history' else key+1
            s.check(0<=key<2 and indices==[expected] and 0<=j<votes
                    and row[:-1]==[24-u for u in v[j]],'opponent rank operand')
            banks[i] = (key,j)
        else:
            s.check(source=='combine','table address')
            if row==majority:
                totals += 1
            else:
                s.check(row==[0]*25+[1]*24,'strict comparison')
                a,b = (banks[q] for q in indices)
                s.check(a==('own',b[1]),'same voter')
                positives.append(b)
    s.check(totals==2 and sorted(positives)==[(i,j) for i in range(2) for j in range(votes)],
            'all comparisons')


@lru_cache(1024)
def prove(raw,appeal,v,edit='intact'):
    program = Interpreter(raw)
    operands(program,v,edit)
    better = machine(appeal,v)
    alphabet = np.arange(25,dtype=np.int64)
    init,bits = views(program,alphabet,list(program.initial))
    s.check(np.all(init[:,0]==1) and np.all(init[:,1:]==alphabet[:,None]),'reset behavior')
    # Include *unreachable* pairs of leader and previous proposal as well.
    L,P,event = np.indices((25,25,25)).reshape(3,-1)
    wanted = (event!=L) & (better[event,L] | (appeal & better[event,P]))
    result,obs = views(program,event,[1,L,P])
    s.check(np.all(obs==wanted) and np.all(result[:,0]==1)
        and np.all(result[:,1]==np.where(wanted,event,L))
        and np.all(result[:,2]==event),'full one-step relation')
    return dict(states=625,transitions=15650)


@lru_cache(384)
def vm(raw,x):
    g = Interpreter(raw)
    data = np.asarray(x,dtype=np.int64)
    s.check(data.ndim==2 and data.shape[1] in (9,25) and data.shape[0]>0,'VM batch')
    memory = list(g.initial)
    out = np.empty((len(x),data.shape[1]-1),dtype=np.int64)
    for i,column in enumerate(data.T):
        memory,z = g.step(column,memory)
        if i>0:
            out[:,i-1] = z
    s.check(np.all((out==0)|(out==1)),'VM binary terminal')
    return out.astype(np.uint8).tobytes(),g.cost
