"""Apply the standalone typed integer interpreter to high and low byte frames."""
from functools import lru_cache
import numpy as np
from joints.review.integer_read import Interpreter
if __package__:
    from . import telemetry_source as s
else:
    import telemetry_source as s


def run(program,words):
    rows=np.asarray(words,dtype=np.int64)
    s.require(rows.ndim==2 and rows.shape[0]>0 and 1<=rows.shape[1]<=24,'batch')
    s.valid(words,rows.shape[1])
    cells=list(program.initial)
    out=np.empty_like(rows)
    for clock,frame in enumerate(rows.T):
        cells,_=program.step(frame//256,cells)
        cells,alarm=program.step(256+frame%256,cells)
        out[:,clock]=alarm
    s.require(np.all((out==0)|(out==1)),'output bit')
    return out.tolist()


@lru_cache(256)
def evaluate(raw,batch):
    program=Interpreter(raw)
    return run(program,[list(w) for w in batch]),program.cost


def application(raw,words):
    return evaluate(raw,tuple(map(tuple,words)))


@lru_cache(4096)
def decode(raw):
    # Follow edges backwards from the readout and all cell updates.
    # The recognizer accepts only the restricted dataflow checked here.
    check=s.require
    g=Interpreter(raw)
    calls=g.instructions
    seen=set()

    def take(i,opcode):
        name,args=calls[i]
        check(name==opcode,'expected '+opcode)
        seen.add(i)
        return args

    def literal(x,n):
        check(take(x,'constant')==[n],'literal')

    check(g.initial.tolist()==[0]*17 and set(g.writes)==set(range(17)),'reset and updates')
    seen.update(i for i,(op,_) in enumerate(calls) if op=='write')
    low,old_high,token=take(g.writes[0],'select')
    take(token,'input')
    check(take(old_high,'read')==[0],'held high byte')
    flag,one=take(low,'compare')
    literal(one,1)
    key,pad=take(flag,'gather')
    check(key==token and pad.tolist()==[0]*256+[1]*256,'byte marker')

    # Each reference update selects between the frame bit and the
    # same old reference bit. Decode the guard separately.
    gate=None
    inputs={}
    for i in range(16):
        cond,src,ref=take(g.writes[i+1],'select')
        check(gate is None or gate==cond,'common gate')
        gate=cond
        check(take(ref,'read')==[i+1],'reference index')
        source,table=take(src,'gather')
        hi=i>=8
        check(source==(old_high if hi else token),'byte route')
        check(table.tolist()==[(j>>(i%8))&1 for j in range(256 if hi else 512)],'bit route')
        inputs[src,ref]=i
    choice,yes=take(gate,'compare')
    literal(yes,1)
    enabled,rule,no=take(choice,'select')
    check(enabled==low,'write timing')
    literal(no,0)
    posted=rule==g.output
    if not posted:
        literal(rule,1)

    def changed(index):
        eq,zero,one=take(index,'select')
        literal(zero,0)
        literal(one,1)
        address=tuple(take(eq,'compare'))
        check(address in inputs,'old bit comparison')
        return inputs[address]

    total,events=take(g.output,'gather')
    edges=[]
    while calls[total][0]=='combine':
        total,product=take(total,'combine')
        cond,r,zero=take(product,'select')
        literal(zero,0)
        l,yes=take(cond,'compare')
        literal(yes,1)
        i,j=changed(l),changed(r)
        check(i!=j,'distinct endpoints')
        edges.append((i,j))
    literal(total,0)
    n=len(edges)
    check(1<=n<=32 and events.tolist()==[0]+[1]*n,'existential aggregation')
    # Some changes may be unused by the installed edge set. Require
    # exactly one difference node per channel even in that case.
    predicates=[i for i,(name,args) in enumerate(calls) if name=='select' and
             calls[args[1]][0]==calls[args[2]][0]=='constant']
    check(sorted(changed(i) for i in predicates if i!=choice)==list(range(16)),'all deltas')
    check(seen==set(range(len(calls))),'unexplained instruction')
    return posted,tuple(reversed(edges))


def verify_program(raw,posted,edges,edit='intact'):
    s.neighbors(tuple(edges))
    s.require(type(posted) is bool and edit in ('intact','sham','cut','clock','restore'),'treatment')
    actual,terms=decode(raw)
    expected=[]
    for m in edges:
        i=(m&-m).bit_length()-1
        j=m.bit_length()-1
        pair=(i,j)
        if edit=='cut':
            pair=(0,1)
        if edit=='sham':
            pair=(j,i)
        expected.append(pair)
    s.require(list(terms)==expected and actual is (posted and edit!='clock'),'effective graph')
    return actual,([3] if edit=='cut' else edges)
