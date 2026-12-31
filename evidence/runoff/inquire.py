"""Live buyer. Only a metered callable and public design, never a simulator or host key."""
import torch
from lab.runoff_value import action_features,forecast,BLIND
from lab.graph import check
from work.route import digest,canonical

BUYERS = ('delayed','short','blind','scramble','entropy')


@torch.no_grad()
def commit(net,policies,design,ix,tables,x,y,policy):
    check(10<=len(x)==len(y)<16 and x[:10]==design[:10] and len(set(map(tuple,x)))==len(x))
    observation = torch.zeros(1,len(design))
    visible = torch.zeros_like(observation,dtype=torch.bool)
    for w,v in zip(x,y):
        j = design.index(w)
        observation[0,j] = v
        visible[0,j] = True
    belief = net(observation,ix,visible)
    pred = forecast(belief,tables)
    features = action_features(belief,ix,observation,visible,pred)
    check(policy in BUYERS)
    if policy=='entropy':
        utility = features[0,:,BLIND+3]
    else:
        mode = 'live' if policy in ('delayed','short') else policy
        raw = features[:,:,:BLIND] if policy=='blind' else features
        utility = policies[mode](raw)[0,:,int(policy!='short')]/10
    check(torch.isfinite(utility).all())
    j = int(utility.masked_fill(visible[0,10:],-float('inf')).argmax())
    check(not visible[0,10+j])
    return dict(at=len(y),index=j,limit=32-len(y),prefix=digest(canonical([x,y])),
                state=digest(b''.join(z.numpy().tobytes() for z in belief)),
                values=utility.tolist(),expected=pred[0,10:].tolist())


def acquire(port,net,policies,inputs,policy):
    spec,ix,tables = inputs
    design = spec['x']
    x,y,events = [],[],[]
    def buy(w):
        check(w not in x and len(x)<32)
        x.append(w.copy())
        y.append(port(w.copy()))
    for w in design[:10]:
        buy(w)
    while len(x)<16:
        step = commit(net,policies,design,ix,tables,x,y,policy)
        events.append(step)
        buy(design[step['index']+10])
    for w in design:
        if w not in x:
            buy(w)
    check(len(y)==32)
    return dict(x=x,y=y,events=events)
