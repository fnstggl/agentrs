"""A deterministic, lawful interrogation for the twelve-flag span family."""
import hashlib
import json
from random import Random

U = (1<<12)-1
# A directed cut code for seven named wires. The rows were found on
# synthetic seven-wire cuts alone. Restriction to fewer columns is valid.
CUTS = (92,108,53,97,35,104,14,71,25)
COVER = tuple(1+sum(1<<(1+(i+s)%11) for s in (1,3,4,5,9)) for i in range(11))
READ_E = tuple(sum(1<<j for j in range(12) if j>>i&1) for i in range(4))


def require(ok):
    if not ok:
        raise ValueError('outside the signed span design')


def digest(v):
    data = json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def bits(mask):
    return [i for i in range(12) if mask>>i&1]


def cover(x):
    y = U^x
    return [x,U,x,U,y,U,y,U]


def witness(query):
    possible = []
    for x in COVER:
        z = query('cover',cover(x))
        if z[1]:
            return 'Concurrent',x
        if z[3]:
            return 'Sequence',x
        if z[7] and not z[5]:
            return 'Sequence',x^U
        if z[5]:
            possible.append(x^U)
    # No Sequence rise under a complete cover. At most half the surviving
    # complement candidates need direct verification.
    require(1<=len(possible)<=4)
    for w in possible[:len(possible)//2]:
        if query('singleton',[w,U]+[0]*6)[1]:
            return 'Concurrent',w
    return 'Concurrent',possible[len(possible)//2]


def start_pair(query,law,w):
    active,absent = bits(w),bits(U^w)
    displayed = []
    def read(t):
        i = len(displayed)
        p,q = READ_E[i:i+2] if i<4 else (0,0)
        if law=='Sequence':
            word = [t,w,U,w,p,w,w,q]
            index = 2
        else:
            word = [t,U,w,w,p,w,w,q]
            index = 1
        z = query('first-start',word)
        if i<4:
            displayed.extend([z[4],z[7]])
        return z[index]

    if law=='Sequence':
        def second(t):
            return query('second-start',[w,t,U,0,0,0,0,0])[2]
        def recover(see,group,negative):
            j = 0
            for k in range(3):
                t = sum(1<<p for i,p in enumerate(group) if i>>k&1)
                j += see((U^t) if negative else t)<<k
            require(j<len(group))
            return group[j]
        a,b = recover(read,active,False),recover(read,absent,True)
        c,d = recover(second,active,False),recover(second,absent,True)
    else:
        def find(group):
            # Flipping one bit destroys A and C together iff that bit is
            # a required literal of their conjunction.
            result = []
            for i,v in enumerate(group):
                if len(result)+len(group)-i==2:
                    result.extend(group[i:])
                    break
                if len(result)==2:
                    break
                if not read(w^(1<<v)):
                    result.append(v)
            require(len(result)==2)
            return result
        (a,c),(b,d) = find(active),find(absent)
        single = [(1<<a)|(1<<d),(1<<c)|(1<<b),U]
        if not query('pairing',single+[0]*5)[2]:
            b,d = d,b
    require(len(displayed)==4)
    e = sum(v<<k for k,v in enumerate(displayed))
    require(0<=e<12 and len({a,b,c,d,e})==5)
    return a,b,c,d,e


def guard(query,law,start,known_d=None):
    a,b,c,d,e = start
    idle = [i for i in range(12) if i not in start and
            (known_d is None or i not in known_d)]
    require(len(idle) in (5,7))
    on = (1<<a)|(1<<c)|(1<<e)
    selected = 0
    for k in (0,3,6):
        tests = [sum(1<<p for j,p in enumerate(idle) if mask>>j&1) for mask in CUTS[k:k+3]]
        if law=='Sequence' and known_d is not None:
            u,v,t = [z|(1<<known_d[0])|(1<<e) for z in tests]
            word = [on,u,on,v,on,t,on,U]
            slots = [3,5,7]
        else:
            u,v,t = [z|(1<<(a if known_d is None else c)) for z in tests]
            if law=='Sequence':
                word = [on,on,u,on,v,on,t,on]
                slots = [3,5,7]
            else:
                word = [on,u,on,v,on,t,on,U]
                slots = [2,4,6]
        reply = query('D' if known_d is None else 'B',word)
        selected |= sum((1-reply[s])<<(j+k) for j,s in enumerate(slots))
    columns = [sum(((v>>j)&1)<<i for i,v in enumerate(CUTS)) for j in range(len(idle))]
    valid = [(p,q) for j,p in enumerate(idle) for i,q in enumerate(idle)
             if i!=j and columns[j]&~columns[i]==selected]
    require(len(valid)==1)
    return valid[0]


def infer(query):
    first = query('zero',[0]*8)
    flip = first[0]
    require(first==[flip]*8)
    def ask(role,word):
        return [v^flip for v in query(role,word)]
    direct = ask('ones',[U]*8)
    require(len(set(direct))==1)
    if direct[0]:
        label = ask('static',list(READ_E)+[0]*4)
        e = sum(v<<k for k,v in enumerate(label[:4]))
        require(e<12)
        rule = 'Rewire' if e else ('Invert' if flip else 'Keep')
        assignment = [i for i in range(12) if i!=e][:8]+[e]
    else:
        rule,w = witness(ask)
        first = start_pair(ask,rule,w)
        a,b,c,d,e = first
        D = guard(ask,rule,first)
        B = guard(ask,rule,first,D)
        assignment = [a,b,*B,c,d,*D,e]
        require(len(set(assignment))==9)
    return dict(law=rule,assignment=assignment,flip=flip)


def probe(ask):
    x,y,log = [],[],[]
    def order(role,word):
        require(len(x)<32 and len(word)==8 and all(type(t) is int and 0<=t<=U for t in word))
        log.append(dict(prefix=digest([x,y]),order=word.copy(),role=role))
        response = ask(word.copy())
        require(type(response) is list and len(response)==8 and
                all(type(v) is int and v in (0,1) for v in response))
        x.append(word)
        y.append(response.copy())
        return response
    answer = infer(order)
    answer['solved'] = len(x)
    filler = Random(77221)
    while len(x)<32:
        order('fill',[filler.randrange(4096) for _ in range(8)])
    return dict(x=x,y=y,events=log,proof=answer)


def fit(x,y):
    """Proof decoder for a complete transcript of this policy alone."""
    require(len(x)==len(y)==32)
    k = 0
    def respond(word):
        nonlocal k
        require(x[k]==word)
        k += 1
        return y[k-1]
    return probe(respond)['proof']
