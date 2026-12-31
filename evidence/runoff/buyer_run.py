"""Fresh paid probes, isolated learner locks, strong competitors and fresh refits."""
from pathlib import Path
import time,json,sys
from lab.graph import check
from lab.runoff_value import Value
from work.route import canonical,digest
from .credit import CREDIT,ARMS,HERE,ROOT
from .host import source,port,charges
from .inquire import BUYERS,acquire
from .pilot import read,judge,lock
from .rival import freeze
from .writer_run import inputs,procedures,infer
from .writer_panel import IX,put
from .train import read as load_state,statehash
from .replay import from_log

DATA = ROOT/'buyers'
PAID = [(g,k,b) for b in BUYERS for g,k,_ in IX]


def models():
    nets,_ = procedures()
    arms = json.loads((HERE/'credit.json').read_bytes())['arms']
    policies = {}
    for k in ARMS:
        v = arms[k]
        p = Value(v['width'])
        saved = load_state(CREDIT/f'{k}.pt')
        check(saved['sha']==v['save']['sha'] and saved['count']==9000 and saved['mode']==k)
        p.load_state_dict(saved['net'])
        check(statehash(p.state_dict())==v['save']['weights'])
        policies[k] = p.eval()
    return nets,policies,inputs()


def solve(phase,i,ix,modules):
    g,k,b = ix
    if phase=='paid':
        nets,policies,spec = modules
        tape = acquire(port(source(g,k),g),nets['live'],policies,spec,b)
        tape['bill'] = charges(tape['x'])
        return tape
    tape = read(DATA,i,'paid',ix)
    if phase in ('learn','reset'):
        nets,policies,spec = modules
        if phase=='reset':
            new = acquire(from_log(tape),nets['live'],policies,spec,b)
            new['bill'] = charges(new['x'])
            check(canonical(new)==canonical(tape))
        used = nets if b=='delayed' else {'live':nets['live']}
        result = infer(used,spec[2],tape)
        if phase=='learn':
            return result
        ref = read(DATA,i,'learn',ix)
        check(canonical(result)==canonical(ref))
        return dict(paid=digest(canonical(tape)),learn=digest(canonical(result)))
    if phase=='score':
        return judge(g,k,tape,read(DATA,i,'learn',ix))
    check(b=='delayed')
    if phase=='local':
        return lock(tape)
    if phase in ('16','32'):
        n = int(phase)
        option,cost = freeze(tape['x'][:n],tape['y'][:n])
        return dict(chosen=option,timing=cost)
    check(phase=='compare')
    a = read(DATA,i,'local',ix)
    for h in ('16','32'):
        other = read(DATA,i,h,ix)['chosen']
        check(a[h]['prefix']==other['prefix'] and not set(a[h]['models']).intersection(other['models']))
        for field in ('models','sha'):
            a[h][field].update(other[field])
    return judge(g,k,tape,a)


def run(phase,ids):
    DATA.mkdir(parents=True,exist_ok=True)
    modules = models() if phase in ('learn','paid','reset') else None
    for i in ids:
        ix = PAID[i]
        dest = DATA/f'{i:03}.{phase}'
        if dest.exists():
            read(DATA,i,phase,ix)
            continue
        t,c = time.process_time(),time.monotonic()
        data = solve(phase,i,ix,modules)
        put(dest,ix,data,t,c)
        if i%80<3 or i==len(PAID)-1:
            print(phase,i,time.process_time(),flush=True)


if __name__=='__main__':
    action = sys.argv[1]
    length = len(PAID) if action in ('paid','learn','score','reset') else len(IX)
    run(action,range(*map(int,sys.argv[2:])) if len(sys.argv)>2 else range(length))
