"""Cold intervention and inverse from 25 pair correlations on an 8 by 8 tile."""
from collections import Counter
from itertools import combinations
import os
import subprocess

COUNTERS = ('coarse_candidates','parity_match','blocks','quarter_candidates','quarter_match',
            'signed_candidates','signed_match','dot_products','pair_trials','triples','correlation_checks','solutions')
CAP = 100_000_000


def negative(t):
    return (-(t//8)%8)*8+(-t%8)


SHIFTS = sorted(u for u in range(1,64) if u<=negative(u) and not (u//8%2 and u%2==0))
assert len(SHIFTS)==25


def width(a,b,m):
    return b+(a*m+4)//8


def decode_candidates(tape,mode):
    data = [abs(y) for y in tape['y']]
    for a in range(9,24):
        b = data[0]-width(a,0,17)
        if not 1<=b<=12:
            continue
        if data[1]!=width(a,b,17 if mode=='Single' else 34):
            continue
        response = {width(a,b,(34-k)*(1 if mode=='Single' else 2)):k for k in range(17)}
        k = [-1]*64
        k[0] = 17
        for t,y in zip(SHIFTS,data[2:]):
            if y not in response or (t==negative(t) and response[y]%2):
                break
            k[t] = k[negative(t)] = response[y]
        else:
            if 289-16*16<=sum(max(v,0) for v in k)<=289:
                yield a,b,k


def recover(queries,path=None,cap=CAP):
    path = path or os.environ['COATING_INVERSE']
    text = ''.join(' '.join(map(str,[cap]+k))+'\n' for a,b,k in queries)
    output = subprocess.run([path],input=text,text=True,capture_output=True,check=True)
    models,work = [],[]
    for (a,b,k),line in zip(queries,output.stdout.splitlines(),strict=True):
        status,*values = map(int,line.split())
        stats = dict(zip(COUNTERS,values))
        n = values[len(COUNTERS)]
        results = values[len(COUNTERS)+1:]
        if n!=len(results) or len(set(results))!=len(results):
            raise RuntimeError('inverse dimensions')
        work.append(dict(a=a,b=b,complete=bool(status),**stats))
        if status:
            models.extend((a,b,shape) for shape in results)
    return models,work


def acquire(port):
    tape = dict(x=[],y=[])
    def ask(x):
        if not 1<=len(x)<=6 or len(tape['x'])>=32:
            raise ValueError('probe')
        y = port(x.copy())
        tape['x'].append(x)
        tape['y'].append(y)
        return abs(y)
    v = ask([0])
    w = ask([0,0])
    sign = 1 if tape['y'][0]>0 else -1
    if v==w:
        m = ask([0,SHIFTS[0]]*3)
        if m>110:
            return 'Offset',tape,ask
        mode = 'Single'
        for t in SHIFTS[1:]:
            ask([0,t])
    else:
        a,b = [(a,v-width(a,0,17)) for a in range(9,24)
               if width(a,0,34)-width(a,0,17)==w-v][0]
        m = ask([0,0,0,SHIFTS[0],SHIFTS[0]])
        if m==width(a,b,85):
            return 'Keep' if sign>0 else 'Flip',tape,ask
        mode = 'Double'
        for t in SHIFTS[1:]:
            ask([0,0,t,t])
    return mode,tape,ask


def positions(mask):
    return [i for i in range(64) if mask>>i&1]


def shifts(mask):
    return [sum(1<<((i//8+v//8)%8*8+(i+v)%8) for i in positions(mask)) for v in range(64)]


def amount(mode,table,word):
    if mode=='Offset':
        return 17*(1+sum(i!=j for i,j in zip(word,word[1:])))
    if mode in ('Keep','Flip'):
        return len(word)*17
    once = twice = 0
    for t in word:
        twice |= once&table[t]
        once |= table[t]
    return once.bit_count()+(twice.bit_count() if mode=='Double' else 0)


def split(mode,support,work):
    if not 1<len(support)<=4096:
        raise ValueError('disagreement support size')
    tables = [shifts(mask) for a,b,mask in support]
    work['mask_translations'] += 64*len(tables)
    best = None
    repeat = 2 if mode=='Double' else 1
    for i,j in combinations(range(65),2):
        u = j-1
        # Include collapsed triples to allow for unknown calibration.
        predicted = [width(a,b,(t[0]|t[i]|t[u]).bit_count()*repeat)
                     for (a,b,_),t in zip(support,tables)]
        work['triple_tests'] += len(support)
        counts = Counter(predicted)
        cost = sum(n*n for n in counts.values())
        if best is None or cost<best[0]:
            best = cost,[0,i,u]*repeat,predicted
            if cost==len(support):
                break
    if best[0]==len(support)**2:
        raise ValueError('unseparated classes')
    return best[1:]


def palette(mode,tables,work):
    """Legal repeated positions and one greedy trajectory to extend the measured range."""
    best = {}
    def offer(line):
        m = amount(mode,tables,line)
        work['calibration_trials'] += 1
        work['calibration_tokens'] += len(line)
        if m not in best or (len(line),line)<(len(best[m]),best[m]):
            best[m] = line
        return m
    if mode not in ('Single','Double'):
        for length in range(1,7):
            offer([i%2 for i in range(length)])
        return best
    path = [0]
    offer(path)
    for length in range(2,7):
        _,new = max((offer(path+[t]),-t) for t in range(64))
        path = path+[-new]
    return best


def refit(mode,a,b,tables,tape,work):
    """Choose a two-point calibration design by minimizing an exact error bound."""
    known = [amount(mode,tables,w) for w in tape['x']]
    work['fitted_positions'] += sum(map(len,tape['x']))
    def residual(m):
        return 8*width(a,b,m)-8*b-a*m
    for m,y in zip(known,tape['y']):
        if width(a,b,m)!=abs(y):
            raise ValueError('candidate incompatible')
    n = len(known)
    m1 = sum(known)
    m2 = sum(v*v for v in known)
    t0 = sum(residual(v) for v in known)
    t1 = sum(residual(v)*v for v in known)
    left = 32-n
    high = {'Single':64,'Double':128}.get(mode,204)
    low = 34 if mode=='Double' else 17
    choices = palette(mode,tables,work)
    best = None
    for x in sorted(choices):
        for y in sorted(choices):
            if y<x:
                continue
            for i in ([left] if x==y else range(1,left)):
                work['designs'] += 1
                j = left-i
                first,second = m1+i*x+j*y,m2+i*x*x+j*y*y
                pos,weight = t0+i*residual(x)+j*residual(y),t1+i*x*residual(x)+j*y*residual(y)
                det = 32*second-first**2
                if det<=0:
                    continue
                intercept = second*pos-first*weight
                slope = 32*weight-first*pos
                top = max(abs(intercept+low*slope),abs(intercept+high*slope))
                if best is None or top*best[1]<best[0]*det:
                    best = (top,det,i,j,x,y)
    if best is None:
        raise ValueError('degenerate fit')
    top,det,i,j,x,y = best
    return [choices[x]]*i+[choices[y]]*j,dict(upper_numerator=top,upper_denominator=8*det,
                                              range=[low,high],quantities=[x,y],counts=[i,j])


def run(port,path=None,cap=CAP):
    mode,tape,ask = acquire(port)
    sign = 1 if tape['y'][0]>0 else -1
    work = Counter()
    if mode in ('Single','Double'):
        alternatives = list(decode_candidates(tape,mode))
        work['candidate_scales'] = len(alternatives)
        models,logs = recover(alternatives,path,cap)
        tape['inversions'] = logs
        tape['support'] = [[a,b,hex(u)] for a,b,u in models]
        if not models or not all(r['complete'] for r in logs):
            return None,tape
        tape['survivors'] = [len(models)]
        while len(models)>1:
            if len(models)>4096 or len(tape['x'])>=32:
                return None,tape
            line,values = split(mode,models,work)
            seen = ask(line)
            models = [m for m,y in zip(models,values) if y==seen]
            tape['survivors'].append(len(models))
        (a,b,mask), = models
        table = shifts(mask)
        tile = positions(mask)
        work['mask_translations'] += 64
    else:
        allowed = [(a,b) for a in range(9,24) for b in range(1,13)
                   if all(width(a,b,amount(mode,[],x))==abs(y) for x,y in zip(tape['x'],tape['y']))]
        if len(allowed)!=1:
            raise ValueError('control ambiguity')
        (a,b), = allowed
        table,tile = [],list(range(17))
    tape['identified'] = len(tape['x'])
    extra,tape['calibration'] = refit(mode,a,b,table,tape,work)
    for line in extra:
        ask(line)
    tape['work'] = dict(work)
    return (mode,tile,a,b,sign),tape
