"""Optional checkpoint-to-plan check. Requires the locally trained tensor files."""
from collections import Counter
import hashlib
from io import BytesIO
if __package__:
    from . import deployed as d
else:
    import deployed as d
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fingerprint(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        arr=v.cpu().numpy()
        h.update(d.canonical([k,arr.dtype.str,arr.shape]))
        h.update(arr.tobytes())
    return h.hexdigest()


def weights(h,logs,digests,bill):
    torch.manual_seed(2371353+h)
    layers=nn.ModuleDict(dict(seed=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,24),nn.Tanh()),
                              send=nn.Linear(24,8),step=nn.GRUCell(16,24),
                              place=nn.Linear(24,8),read=nn.Linear(24,7)))
    states={"initial":layers.state_dict()}
    for r,name in zip(logs,("early","middle","learned"),strict=True):
        path=d.ROOT/".cache"/f"compiler-{h}-{r['stop']}.pt"
        raw=path.read_bytes()
        bill["local_file_hash_matches"]+=int(d.sha(raw)==r["state"])
        bundle=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
        d.same([fingerprint(pair[0]) for pair in bundle],r["digests"],"tensor digests")
        states[name]=bundle[0][0]
        if name=="learned":
            states["scramble"]=bundle[1][0]
        bill["files"]+=1
    d.same({k:fingerprint(t) for k,t in states.items()},digests,"deployment digest")
    return states


def forward(state,mu,pair):
    base=torch.tensor(mu,dtype=torch.float32)
    lag=torch.tensor(pair,dtype=torch.float32)
    avg=lag.mean(-1)
    x=torch.stack((base,lag.diag(),base*(1-base),avg,(lag*lag).mean(-1),
                   avg.mean().expand_as(avg)),1)
    def project(name,x):
        return F.linear(x,state[name+".weight"],state[name+".bias"])
    x=torch.tanh(project("seed.2",F.silu(project("seed.0",x))))
    step=nn.GRUCell(16,24)
    step.load_state_dict({k:state["step."+k] for k in step.state_dict()})
    for _ in range(2):
        msg=project("send",x)
        links=(lag@msg)/192
        offset=msg.mean(0)*avg[:,None]
        x=step(torch.cat([links,links-offset],-1),x)
    peaks,idx=project("place",x).softmax(1).max(1)
    code=idx.tolist()
    emissions=(torch.sigmoid(project("read",x))*base[:,None]).T.numpy()
    readout=np.vstack((mu,emissions))
    q=np.rint(np.clip(readout,0,1)*240).astype(np.uint8)
    table=np.zeros((8,193),np.uint8)
    table[0,:192]=q[0]
    labels={q[0].tobytes():0}
    assigned=[]
    for j in code:
        i=labels.setdefault(q[j].tobytes(),len(labels))
        table[i,:192]=q[j]
        assigned.append(i)
    plan=d.compact(assigned+[0],table)
    slots=dict(proposed=d.sha(code),confidence=float(peaks.mean()),
               sizes=np.bincount(assigned,minlength=len(labels)).tolist(),classes=len(labels))
    return plan,slots


@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    banks=d.saved_banks()
    pilots=d.records()
    counts=Counter()
    for h in range(8):
        logs,rows=d.unpack((d.ROOT/f"compiled-{h}.xz.b64").read_bytes())
        states=weights(h,logs,d.bindings(logs,h),counts)
        for j,r in enumerate(rows):
            src=pilots[h*4+j]
            for b,v in r["paths"].items():
                parent=src["paths"][b]
                for cap,lock in v["fits"].items():
                    q,_,protected=d.calibrated(parent["paid"][:int(cap)])
                    if protected:
                        continue
                    programs,mass,_=banks[d.sha(q)]
                    base,lag=d.moments(programs,mass)
                    for name,slot in lock["info"]["slots"].items():
                        a,m=base,lag
                        if name=="blind":
                            m=np.zeros_like(lag)
                        if name=="complete":
                            ex=parent["exact"]["fits"][cap]["stats"]
                            a,m=d.moments(ex["witnesses"],ex["weights"])
                        net=states[name if name in states else "learned"]
                        plan,meta=forward(net,a,m)
                        d.same(meta,slot,"slot details")
                        d.same(plan,lock["plans"][name],"compiled tensor output")
                        counts[name]+=1
    return counts


if __name__=="__main__":
    print(d.canonical(audit()).decode())
