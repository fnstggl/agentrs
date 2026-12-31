"""Synthetic source and fixed competitors reconstructed independently of the solver."""
from random import Random
import numpy as np


BIN = dict(add=np.add,sub=np.subtract,min=np.minimum,max=np.maximum)
WINDOWS = ('lag','delta','sum3','min3','max3')
KINDS = ('keep','invert','reroute','branch','path')
OPEN = [[[v*int(i==0)]*6 for i in range(8)] for v in (0,3)]


def check(valid,where):
    if not valid:
        raise ValueError(where)


def device(g,kind):
    """Preorder indexes and exclusive end indexes replace path labels."""
    rng = Random(8261710+g)
    leaves = [*range(6),rng.randrange(6)]
    for i in range(6,0,-1):
        k = rng.randrange(i+1)
        leaves[k],leaves[i] = leaves[i],leaves[k]
    # Store each subtree as its preorder tokens. A span of 1 is a leaf.
    work = [[(j,1)] for j in leaves]
    for length in range(6,0,-1):
        j = rng.randrange(length)
        left,right = work[j:j+2]
        token = tuple(BIN)[rng.randrange(4)]
        work[j:j+2] = [[(token,1+len(left)+len(right)),*left,*right]]
    tokens = work[0]
    chosen = {}
    for law in ('branch','path'):
        valid = [(i,j) for i,(_,size) in enumerate(tokens)
                 for j in range(i+1,13) if (j<i+size)==(law=='path')]
        chosen[law] = valid[rng.randrange(len(valid))]
    names = [WINDOWS[rng.randrange(5)] for _ in range(2)]
    sign = (-1)**rng.randrange(2)
    route = 1+rng.randrange(5)
    if kind in KINDS[:3]:
        return {'keep':(0,1),'invert':(0,-1),'reroute':(route,sign)}[kind]
    wrapped = dict(zip(chosen[kind],names,strict=True))
    stack = []
    for i in range(12,-1,-1):
        v,size = tokens[i]
        t = v if size==1 else [v,stack.pop(),stack.pop()]
        stack.append([wrapped[i],t] if i in wrapped else t)
    check(len(stack)==1,'source expression')
    return stack[0],sign


def shape(t):
    if type(t) is int:
        check(0<=t<6,'column')
        return [t],0
    check(type(t) is list and len(t) in (2,3),'arity')
    leaves,n = shape(t[1])
    if len(t)==2:
        check(t[0] in WINDOWS,'window')
        return leaves,n+1
    check(t[0] in BIN,'binary')
    others,k = shape(t[2])
    return leaves+others,n+k


def window(op,a):
    """The last axis is time. No padding for sums or the first available extrema."""
    if op=='delta':
        return np.diff(a,axis=-1,prepend=np.zeros_like(a[...,:1]))
    if op=='lag':
        return np.concatenate((np.zeros_like(a[...,:1]),a[...,:-1]),axis=-1)
    if op=='sum3':
        x = a.cumsum(axis=-1)
        x[...,3:] = x[...,3:]-x[...,:-3]
        return x
    check(op in ('min3','max3'),'unknown window')
    # Repeating the first present entry leaves the min and max unchanged.
    padded = np.concatenate((a[...,:1],a[...,:1],a),axis=-1)
    views = np.lib.stride_tricks.sliding_window_view(padded,3,axis=-1)
    return (views.min if op=='min3' else views.max)(axis=-1)


def arithmetic(tree,x):
    if type(tree) is int:
        return x[...,tree]
    if len(tree)==2:
        return window(tree[0],arithmetic(tree[1],x))
    return BIN[tree[0]](arithmetic(tree[1],x),arithmetic(tree[2],x))


def orientation(predicted,labels):
    cost = [int(abs(labels-predicted).sum()),int(abs(labels+predicted).sum())]
    return (-1 if cost[1]<cost[0] else 1),cost


def draw(seed,n,t=8):
    r = Random(seed)
    return [[[r.randint(-3,3) for _ in range(6)] for _ in range(t)] for _ in range(n)]


def blind(buyer,g):
    if buyer=='paired':
        raw = draw(8561710+g,10)
        result = list(OPEN)
        for a,b in zip(raw[::2],raw[1::2]):
            result.append(a)
            for j in range(6):
                result.append([u[:j]+v[j:j+1]+u[j+1:] for u,v in zip(a,b)])
        return result[:32]
    return OPEN+draw(8461710+g,30)


def _pairs(a,b):
    return np.stack([f(a[:,None],b[None,:]) for f in BIN.values()]).reshape(-1,*a.shape[1:])


def short_tree(index):
    if index<6:
        return index
    if index<36:
        return [WINDOWS[index//6-1],index%6]
    j = index-36
    if index >=180:
        j,place = divmod(j-144,3)
        unary = WINDOWS[j//144]
        j %= 144
    pair = [tuple(BIN)[j//36],(j//6)%6,j%6]
    if index<180:
        return pair
    if place==0:
        return [unary,pair]
    pair[place] = [unary,pair[place]]
    return pair


def short(x,y):
    """Enumerate all expressions using tensor products, retaining tie order."""
    channels = np.moveaxis(x,-1,0)
    unary = [window(f,channels) for f in WINDOWS]
    basic = _pairs(channels,channels)
    library = [channels,*unary,basic]
    for f,u in zip(WINDOWS,unary,strict=True):
        stack = np.stack([window(f,basic),_pairs(u,channels),_pairs(channels,u)],axis=1)
        library.append(stack.reshape(-1,*x.shape[:2]))
    z = np.concatenate(library).astype(np.int16)
    check(z.shape==(2340,*y.shape),'short population')
    cost = np.stack([abs(z-y).sum((1,2)),abs(z+y).sum((1,2))],axis=1)
    err = cost.min(1)
    ids = [0,int(err[:6].argmin()),int(err.argmin())]
    names = dict(zip(('start','raw','fixed'),map(short_tree,ids)))
    check(all(np.array_equal(arithmetic(short_tree(i),x),z[i]) for i in ids),'library entries')
    return names,dict(tried=len(z),indices=ids,losses=cost[ids].tolist(),
                      ties=int(np.sum(err==err.min())),distinct=len(set(map(np.ndarray.tobytes,z))))


def profiles():
    # Public native search's fixed synthetic panel, in channel-major order.
    s = 0x3923bf79d8e595ef
    mask = (1<<64)-1
    probes = []
    for _ in range(6*128):
        s ^= (s<<13)&mask
        s ^= s>>7
        s ^= (s<<17)&mask
        probes.append(((s>>32)*7>>32)-3)
    return np.array(probes).reshape(6,16,8).transpose(1,2,0)


def population(limit):
    """Commutative binary ops use unordered pairs, subtraction uses ordered pairs."""
    counts = {}
    for l in range(1,limit+1):
        for u in range(3 if l<=2 else 2):
            pairs = sum(counts[k,v]*counts[l-k,u-v] for k in range(1,l)
                        for v in range(u+1))
            diagonal = 0 if (l|u)&1 else counts[l//2,u//2]
            base = 6*int((l,u)==(1,0))+5*counts.get((l,u-1),0)
            counts[l,u] = base + pairs + 3*((pairs+diagonal)//2)
    return sum(counts.values())


def stacked(t):
    if type(t) is int:
        return False
    if len(t)==2:
        return (type(t[1]) is list and len(t[1])==2) or stacked(t[1])
    return stacked(t[1]) or stacked(t[2])


def d01(body,x):
    """Execute this compiler's instruction subset from its serialized graph."""
    # Each column in the register matrix describes a node or a cell.
    d = x.reshape(len(x),-1,3)+3
    words = d[:,:,0]+7*(d[:,:,1]+7*d[:,:,2])
    nodes = [tuple(n) for n in body['nodes']]
    tables = {i:np.array(n[2]) for i,n in enumerate(nodes) if n[0]=='gather'}
    state = np.tile(body['initial'],(len(x),1))
    values = np.empty((len(x),len(nodes)),dtype=np.int64)
    writes = [(j,s) for op,*a in nodes if op=='write' for j,s in [a]]
    out = []
    for tick,word in enumerate(words.T):
        for i,(op,*a) in enumerate(nodes):
            if op=='write':
                continue
            if op=='input':
                z = word
            elif op=='constant':
                z = a[0]
            elif op=='read':
                z = state[:,a[0]]
            elif op=='combine':
                z = values[:,a[0]] + values[:,a[1]]
            elif op=='affine':
                z = values[:,a[0]]*a[1]+a[2]
            elif op=='select':
                z = np.where(values[:,a[0]],values[:,a[1]],values[:,a[2]])
            elif op=='compare':
                z = values[:,a[0]]==values[:,a[1]]
            elif op=='gather':
                j = values[:,a[0]]
                check(j.min()>=0 and j.max()<len(tables[i]),'lookup bounds')
                z = tables[i][j]
            else:
                raise ValueError('unexpected D01 node')
            if op in ('combine','affine'):
                check(z.min()>=-2**31 and z.max()<2**31,'integer overflow')
            values[:,i] = z
        for dest,src in writes:
            state[:,dest] = values[:,src]
        if tick%2==1:
            out.append(values[:,body['out']].copy())
    return np.stack(out,axis=1)
