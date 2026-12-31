"""Receive a conditional update fragment without old marks, constants or labels."""
from functools import lru_cache
import json
from lab.graph import Program
from lab.interactions import PAIRS
from . import compose,pooled
from work.route import require,digest,canonical

ARMS = ('none','deleted','intact','wrong','restored','role')


def updates(nodes):
    require(nodes[75]==['compare',74,2] and nodes[89]==['affine',9,16,0],'interface')
    last, = [i for i,v in enumerate(nodes) if v[:2]==['write',9]]
    return slice(90,last+1)


@lru_cache(2)
def skeleton(k):
    a = json.loads(compose.encode(k,[0]*79))['nodes']
    return canonical(a[updates(a)])


def identity(nodes):
    choices = [k for k in (2,3) if canonical(nodes)==skeleton(k)]
    require(len(choices)==1,'unrecognized relationship')
    return choices[0]


def extract(raw,weights):
    a = json.loads(raw)
    if len(a['initial'])==4:
        return None
    nodes = a['nodes']
    piece = nodes[updates(nodes)]
    k = identity(piece)
    require(compose.encode(k,weights)==raw,'donor must match')
    bit = ''.join(str(int(v!=0)) for v in weights[13:])
    return dict(nodes=piece,edges=bit)


def send(packet,arm):
    if packet is None or arm in ('none','deleted'):
        return None
    if arm=='role':
        return dict(mode=identity(packet['nodes']))
    q = json.loads(canonical(packet))
    if arm=='wrong':
        edges = q['edges']
        q['edges'] = ''.join(edges[PAIRS.index(tuple(sorted(((i+1)%12,(j+1)%12))))] for i,j in PAIRS)
        require(len(canonical(q))==len(canonical(packet)) and
                q['edges'].count('1')==edges.count('1'),'bad sham width')
    return q


def receiver_inputs(x,y):
    post,_,_,_,_ = compose.prior(x,y)
    return post.ordermass,{i:compose.scaled(compose.signal(post,i),320) for i in (2,3)}


def attach(payload,info):
    mass,weights = info
    label = None
    graft = None
    if payload is not None:
        if 'mode' in payload:
            require(set(payload)=={'mode'} and payload['mode'] in (2,3),'label')
            label = payload['mode']
        else:
            require(set(payload)=={'edges','nodes'} and len(payload['edges'])==66
                    and set(payload['edges'])<={'0','1'},'packet')
            label = identity(payload['nodes'])
            graft = payload
    k = max(range(4),key=lambda j:mass[j]*(9 if j==label else 1))
    used = k==label
    params = weights.get(k,[]).copy()
    if used and graft:
        params[13:] = [a*int(s) for a,s in zip(params[13:],graft['edges'],strict=True)]
    a = json.loads(compose.encode(k,params))
    nodes = a['nodes']
    if k>=2:
        if used and graft:
            nodes[updates(nodes)] = graft['nodes']
        # Same fixed threshold storage for every recipient conditional graph.
        pad = 6320
        width = (len(nodes[74][2])-1)//2
        require(nodes[33][0]=='constant' and nodes[74][:2]==['gather',73]
                and width<=pad,'threshold')
        nodes[33][1] += pad-width
        nodes[74][2] = [0]*(pad+1)+[1]*pad
    raw = Program(a).dump()
    return dict(raw=raw,mode=pooled.MODES[k],used=used,condition=params,
                sent=len(canonical(payload)) if payload is not None else 0,
                hash=digest(raw.encode()))
