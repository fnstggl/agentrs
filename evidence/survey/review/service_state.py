"""Functional replay of survey forecasts, component state and hidden tile storage."""
import marshal
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import cho_factor

from survey.review import survey_math as a, read_survey as paid
from survey.review import waypoint_math as w, waypoint_forward as net, late_read as late

MAX_BYTES = 8*1024*1024
ROOT = Path('work/.cache/survey/learn')
METHODS = ('retained','erased','cache','fresh','incremental')
CHECKS = dict(repeat=[4,8,16,32],final=[32])
check = a.check


def prefix(x,y):
    compact = paid.compact(x,np.abs(y))
    if compact:
        return compact[0],None
    allowed = w.feasible(x,y)
    check(allowed,'empty reference bank')
    seen = np.flatnonzero(allowed[0][2])
    fact = cho_factor(net.literal_covariance()[np.ix_(seen,seen)])
    labels = []
    for _,ids,rel in allowed:
        check(np.array_equal(seen,np.flatnonzero(rel)),'fixed measured sites')
        labels.append(late.orient(ids,rel,fact,seen,len(x)))
    states,index = np.unique(labels,axis=0,return_inverse=True)
    planes = net.frames(states,len(x))
    return None,([q[0] for q in allowed],index.reshape(-1),planes)


def parent_forest(x,y,code):
    # Fresh independent replay of the entire prefix. Preserve the uncompressed
    # parent links so a difference in the serialized incremental state is visible.
    parents = list(range(576))
    colors = [0]*576
    visited = set()

    def resolve(p):
        bit = 0
        while parents[p]!=p:
            bit ^= colors[p]
            p = parents[p]
        return p,bit

    end,ref = w.refer(x[2:],code)
    change = (np.abs(y[2:])==2)
    for i,j,flip in zip(end.ravel().tolist(),ref.ravel().tolist(),change.ravel().tolist(),strict=True):
        visited.update((i,j))
        u,h = resolve(i)
        v,k = resolve(j)
        different = h^k^flip
        if u==v:
            check(not different,'inconsistent parity')
        else:
            u,v = sorted((u,v))
            parents[v] = u
            colors[v] = different
    return [(1-2*colors[p])*(parents[p]+1) if p in visited else 0 for p in range(576)]


def forest(x,y,codes,started):
    return (len(x),{(tuple(list(code)) if started else code):parent_forest(x,y,code) for code in codes})


def process_inputs(visible,tiled):
    frames = visible.reshape(-1,24,24)
    inputs = np.concatenate([frames,-frames])
    if tiled:
        wrapped = np.pad(inputs,((0,0),(2,2),(2,2)),mode='wrap')
        parts = [wrapped[:,i:i+16,j:j+16] for i in (0,12) for j in (0,12)]
        blocks = np.stack(parts,axis=1).reshape(-1,16,16)
    else:
        blocks = inputs
    return inputs,blocks


def activation(params,x,h=None):
    def conv(block,z):
        return torch.conv2d(z,params[block+'.weight'],params[block+'.bias'])
    features = torch.stack((x,x.abs()),dim=1)
    remaining = 1
    if h is None:
        h = F.silu(conv('start',features))
        remaining = 2 if x.size(-1)==16 else 3
    for _ in range(remaining):
        data = torch.cat((h,features),dim=1)
        h = F.silu(conv('mix',F.pad(data,(1,1,1,1),'circular'))+.5*h)
    if x.size(-1)==16:
        return h[:,:,2:-2,2:-2]
    return conv('end',h)[:,0]


@torch.inference_mode()
def tile_or_frame(params,planes,old,tiled):
    x,blocks = process_inputs(planes,tiled)
    sequence = [piece.tobytes() for piece in blocks]
    missing = {}
    hits = 0
    for j,k in enumerate(sequence):
        if k in old:
            hits += 1
        elif k not in missing:
            missing[k] = j
    if missing:
        selected = torch.tensor(blocks[list(missing.values())],dtype=torch.float32)
        additions = activation(params,selected).numpy()
        for k,part in zip(missing,additions,strict=True):
            old[k] = part.tobytes()
    flat = np.frombuffer(b''.join(old[k] for k in sequence),dtype=np.float32)
    if tiled:
        # Assemble the four halo-free interiors without reusing an output frame.
        hh = flat.reshape(len(x),4,16,12,12)
        top = np.concatenate((hh[:,0],hh[:,1]),axis=-1)
        bottom = np.concatenate((hh[:,2],hh[:,3]),axis=-1)
        hidden = np.concatenate((top,bottom),axis=-2)
        out = activation(params,torch.tensor(x,dtype=torch.float32),torch.from_numpy(hidden)).numpy()
    else:
        out = flat.reshape(len(x),24,24)
    plus,minus = np.split(out,2)
    z = ((plus-minus)/2).reshape(planes.shape)
    return z,dict(requests=len(sequence),old=hits,new=len(missing))


def store(state):
    # Encode only locally reconstructed objects. No untrusted marshalled input.
    if not state:
        return b''
    data = marshal.dumps(state)
    if type(state) is dict and len(data)>MAX_BYTES:
        order = list(state)
        for i in range(0,len(order),32):
            for key in order[i:i+32]:
                state.pop(key)
            data = marshal.dumps(state)
            if len(data)<=MAX_BYTES:
                break
    check(len(data)<=MAX_BYTES,'bounded storage')
    return data


def select(support,z):
    bank,index,planes = support
    occupied = planes[:,0]!=0
    missing = occupied[:,None] & (planes[:,1:]==0)
    check(np.array_equal(missing.sum(1),occupied),'mask partition')
    losses = np.logaddexp(0.,-z[:,1:]*planes[:,:1])
    risk = (missing*losses).sum((1,2))/occupied.sum(1)
    choice = int(np.argmin(risk[index]))
    frame = index[choice]
    filled = np.where(occupied[frame],planes[frame,0],z[frame,0])>0
    return dict(kind='program',code=list(bank[choice]),field=filled.astype(int).tolist()),choice


def request(method,x,y,plan,parameters,seal,loaded,state_bytes):
    control,support = plan
    current = marshal.loads(state_bytes) if state_bytes else None
    log = dict(loaded=False)
    if control:
        model = control
    else:
        codes,index,planes = support
        tested = len(w.REPS)
        if method=='incremental':
            if current:
                check(current[0]<len(x) and set(codes)<=current[1].keys(),'support can only contract')
                tested = len(current[1])
            current = forest(x,y,codes,current is not None)
        if method in ('incremental','fresh'):
            z = net.forward(parameters,planes)
            count = len(planes)*planes.shape[1]*2
            log.update(new=count,requests=count,old=0)
        else:
            table = {} if current is None else current
            z,stats = tile_or_frame(parameters,planes,table,method!='cache')
            log.update(stats)
            current = None if method=='erased' else table
        model,j = select(support,z)
        log.update(loaded=not loaded,eligible=len(codes),tested=tested,index=j,
                   prior=seal,logits=a.sha(z.tobytes()))
        loaded = True
    outgoing = store(current)
    log.update(bytes=len(outgoing),stored=a.sha(outgoing))
    return model,log,loaded,outgoing
