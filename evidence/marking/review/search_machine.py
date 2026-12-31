"""Check every reachable and unreachable assignment of up to two one-bit cells."""
from collections import deque
from functools import lru_cache
import numpy as np
if __package__:
    from . import search_sites as s
else:
    import search_sites as s

a,check = s.a,s.check
INDEX = {tuple(row):i for i,row in enumerate(s.ARGS.tolist())}
LINES = np.arange(4096)
FLAGS = ((LINES>>np.arange(12)[:,None])&1).astype(bool)
STATES = np.arange(4)[:,None]


def references(group,case):
    truth,sign = a.target(group,case)
    if len(truth)==1:
        return [[truth[0],-1,-1,-1]],sign
    parallel,*fields = truth
    left,right = INDEX[tuple(fields[:4])],INDEX[tuple(fields[4:8])]
    forms = [[fields[-1],right,int(not parallel),s.LITERAL+left]]
    if parallel:
        forms.append([fields[-1],left,0,s.LITERAL+right])
    return forms,sign


def expression(code,op):
    col,r,pos,j = code
    if r==-1:
        return col
    def pair(i,k):
        return ['and',int(i),['not',int(k)]]
    def mem(k):
        x,y,u,v = s.ARGS[k]
        return pair(x,y),pair(u,v)
    fire,stop = mem(r)
    if j<0:
        aux = None
    elif j<24:
        aux = j if j<12 else ['not',j-12]
    elif j<s.LITERAL:
        raw = pair(*s.PAIR[(j-24)%132])
        aux = raw if j<156 else ['not',raw]
    else:
        aux = [op,*mem(j-s.LITERAL)]
    if aux is not None:
        if pos==1:
            fire = ['and',fire,aux]
        if pos==2:
            stop = ['or',stop,aux]
    parent = ['and',['hold',fire,stop],col]
    return ['and',parent,aux] if aux is not None and pos==0 else parent


def compact(expr):
    ops = [['input'],['constant',0],['constant',1]]
    cells = []
    def push(*node):
        v = list(node)
        if node[0]!='write' and v in ops:
            return ops.index(v)
        ops.append(v)
        return len(ops)-1
    def gate(x):
        return push('compare',x,2)
    def lower(t):
        if type(t) is int:
            return push('gather',0,t)
        tag,*args = t
        xx = [lower(v) for v in args]
        if tag=='not':
            return push('select',gate(xx[0]),1,2)
        x,y = xx
        if tag in ('and','or'):
            return push('select',gate(x),*([y,1] if tag=='and' else [2,y]))
        check(tag in ('hold','track','cut','sham'),'operation')
        h = len(cells)
        cells.append(0)
        old = retain = push('read',h)
        if tag!='hold':
            trigger = push('compare',1,1 if tag=='track' else 2)
            retain = push('select',trigger,*([1,old] if tag=='sham' else [old,1]))
        start = gate(x)
        carry = push('select',gate(y),1,retain)
        push('write',h,push('select',start,2,carry))
        return old
    return dict(out=lower(expr),nodes=ops,initial=cells)


def direct(code,cut):
    col,r,pos,idx = code
    if r<0:
        return np.broadcast_to(FLAGS[col],(4,4096)),np.zeros((4,4096),int)
    def terms(j):
        g,h,k,m = s.ARGS[j]
        return FLAGS[g]&~FLAGS[h],FLAGS[k]&~FLAGS[m]
    old = (STATES&1)>0
    other = (STATES&2)>0
    fire,block = terms(r)
    extra = 0
    if idx<0:
        gate = None
    elif idx<24:
        gate = FLAGS[idx%12]^(idx>=12)
    elif idx<s.LITERAL:
        j,k = s.PAIR[(idx-24)%132]
        gate = (FLAGS[j]&~FLAGS[k])^(idx>=156)
    else:
        gate = other
        u,v = terms(idx-s.LITERAL)
        extra = 2*(u if cut else (u|(other&~v)))
    out = old&FLAGS[col]
    if gate is not None:
        if pos==0:
            out = out&gate
        elif pos==1:
            fire = fire&gate
        else:
            block = block|gate
    return out,(fire|(old&~block))+extra


def instructions(layout,swap):
    # Internal position zero is the parent except when its inputs contain
    # the nested factor. The interpreter uses an external parent-low encoding.
    acc = []
    state = np.zeros((4,4096),int)
    for tag,*args in layout['nodes']:
        if tag=='input':
            v = LINES
        elif tag=='gather':
            check(args[0]==0,'field input')
            v = FLAGS[args[1]]
        elif tag=='constant':
            v = args[0]
        elif tag=='read':
            v = (STATES>>(args[0]^int(swap)))&1
        elif tag=='write':
            state += np.asarray(acc[args[1]],int)<<(args[0]^int(swap))
            v = None
        elif tag=='compare':
            v = acc[args[0]]==acc[args[1]]
        else:
            check(tag=='select','D01 instruction')
            v = np.where(*(acc[j] for j in args))
        acc.append(v)
    return np.broadcast_to(acc[layout['out']],state.shape),state


def program(row,code,op):
    expr = expression(code,op)
    layout = compact(expr)
    check(a.raw(expr)==a.raw(row['tree']) and a.raw(layout)==a.raw(row['compact']),'syntax')
    decoded = []
    for node in layout['nodes']:
        decoded.append(['gather',0,a.field(node[2])] if node[0]=='gather' else node)
    body = a.raw(dict(layout,nodes=decoded))
    units = len(decoded)+4096*sum(v[0]=='gather' for v in decoded)
    size = (len(decoded),len(layout['initial']),units,len(body),a.sha(body))
    check(size==tuple(row[k] for k in ('nodes','cells','units','size','sha')) and
          size[0]<=256 and size[1]<=2 and units<=65536,'D01 bytes')
    swap = code[3]>=s.LITERAL and code[2]!=0
    got = instructions(layout,swap)
    val = direct(code,op=='cut')
    check(all(np.array_equal(q,z) for q,z in zip(got,val)),'all states')
    return got


def execute(machine,x):
    mark,update = machine
    state = np.zeros(len(x),int)
    output = []
    for word in np.asarray(x).T:
        output.append(mark[state,word])
        state = update[state,word]
    return np.stack(output,axis=1).astype('u1')


def separate(left,ls,right,rs):
    seen = {(0,0)}
    todo = deque([(0,0,[])])
    tested = 0
    while todo:
        q,z,w = todo.popleft()
        tested += 4096
        different = (left[0][q]^ls)!=(right[0][z]^rs)
        if different.any():
            word = w+[int(different.argmax())]
            x = (execute(left,[word])^ls)[0].tolist()
            y = (execute(right,[word])^rs)[0].tolist()
            check(x[:-1]==y[:-1] and x[-1]!=y[-1],'first separating prefix')
            return dict(exact=False,tests=tested,word=word,actual=x,expected=y)
        successors = left[1][q]+4*right[1][z]
        for i in sorted(np.unique(successors,return_index=True)[1].tolist()):
            high,low = divmod(int(successors[i]),4)
            if (low,high) not in seen:
                seen.add((low,high))
                todo.append((low,high,w+[i]))
    return dict(exact=True,tests=tested,pairs=len(seen))
