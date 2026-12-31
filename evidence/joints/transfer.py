"""Send one orientation-free predicate. Receive only its byte and eight local replies."""
import sys
from lab.graph import Program
from .predicate import GROUPS,orbit
from .synthesis import export
from .induce import init
from .records import (read,path,archive,measure,require,eligible,canonical,digest,
                      receipt,setup)
from .recipient import FIRST,POLICIES

REP = [g[0] for g in GROUPS]
CLAIM = {'Mesh':6,'Stop':7,None:None}


def extract(raw):
    program = Program.load(raw)
    require(program.dump()==raw,'serialization')
    local = [o[2][8:12] for o in program.ops if o[0]=='gather' and len(o[2])==32]
    require(len(local)==16 and len(set(local))==1,'shared local predicate')
    mask = sum(v<<k for k,v in enumerate(local[0]))
    return bytes([min(orbit(mask))])


def send(source,mode):
    if mode=='none':
        return b''
    if mode in ('mesh','stop'):
        return bytes([6 if mode=='mesh' else 7])
    message = extract(source)
    if mode=='wrong':
        return bytes([REP[(REP.index(message[0])+1)%len(REP)]])
    return b'' if mode=='deleted' else message


def receiver(model,x,y,packet,call,filtered,suggest):
    require(isinstance(packet,bytes) and len(packet)<=1,'message length')
    use = packet[0] if packet else None
    if suggest:
        require(not packet,'independent suggestion')
        use = CLAIM[call]
    if filtered and use!=CLAIM[call]:
        use = None
    shapes = [1.]*len(GROUPS)
    if use is not None:
        require(use in REP,'canonical')
        if use not in (0,15):
            shapes[REP.index(use)] *= 12
    p = [s/sum(shapes) for s in shapes]
    idx,info = model.choose(x,y,dict(late=p),'live')
    return dict(export(idx,'intact'),info=info,used=use)


def row(t,donors,model,b):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    require(len(x)==8 and t['sha']==digest(canonical([x,y])),'receipt')
    arms = {}
    def run(label,mode,source=None,filtered=False):
        packet,wire = measure(send,source,mode)
        result,cost = measure(receiver,model,x,y,packet,t['data']['call'],filtered,
                              label=='guard_only')
        within = eligible(wire) and eligible(cost) and wire['cpu']+cost['cpu']<=10
        result.update(prefix=t['sha'],wire=wire,cost=cost,within=within,length=len(packet),
                      packet=packet[0] if packet else None,
                      source=digest(source.encode()) if source is not None else None)
        arms[label] = {'8':result}
    def both(label,mode,source=None):
        run(label,mode,source)
        if b=='guard':
            run('gate_'+label,mode,source,True)
    run('none','none')
    for label in ('mesh','stop'):
        both(label,label)
    if b=='guard':
        run('guard_only','none')
    for n in ('16','32'):
        for mode in ('intact','deleted','restore','wrong','opposite'):
            name = mode+'_'+n
            label = ('Stop' if k=='Mesh' else 'Mesh') if mode=='opposite' else k
            trial = donors[g-1000,label]['arms']['live'][n]
            require(trial['hash']==digest(trial['raw'].encode()),'source')
            both(name,mode,trial['raw'])
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


def main(b):
    require(b in POLICIES,'buyer')
    tag = 'transfer-'+b
    if path(tag).exists():
        read(tag,FIRST)
        return
    model = setup(tag,init)
    donors = read('learned-info')
    t = read('recipient-'+b,FIRST)
    archive(tag,lambda g,k:row(t[g,k],donors,model,b),first=FIRST)
    receipt(tag)


if __name__=='__main__':
    main(sys.argv[1])
