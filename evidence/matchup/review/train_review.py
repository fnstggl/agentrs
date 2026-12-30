"""Replay practice only. No held labels, outputs or registers enter this reader."""
import base64
from collections import Counter
import hashlib
import io
from itertools import combinations
import json
import lzma
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
from lab.ordinal import Revision

P = list(combinations(range(8),2))
SITES = [(i,j,0) for i,j in P]+[(a,b,1) for i,j in P for a,b in ((i,j),(j,i))]
A,B,D = np.array(SITES).T
LENGTHS = (16,16,32,8,16,32,4,16,2,32)
ARMS = ("true","rotate","blind")


def canonical(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v).hexdigest()


def require(x,why):
    if not x:
        raise ValueError(why)


def same(x,y,why):
    require(canonical(x)==canonical(y),why)


def digest(net):
    h = hashlib.sha256()
    for key,tensor in sorted(net.state_dict().items()):
        x = tensor.detach().numpy()
        h.update(canonical([key,x.dtype.str,x.shape]))
        h.update(x.tobytes())
    return h.hexdigest()


def task(r):
    if r.random()<.1:
        return [],int(r.integers(2))
    length = int(r.integers(2,5))
    lag = int(r.integers(3))
    terms = []
    for k,index in enumerate(r.choice(28,length,replace=False)):
        i,j = P[index]
        delayed = int(k<lag)
        if delayed and r.integers(2):
            j,i = i,j
        terms.append((i,j,delayed,2*int(r.integers(2))-1))
    return terms,0


def schedules(h,j):
    rng = np.random.default_rng([417932,h,j])
    rules = [task(rng) for _ in range(20)]
    tape = rng.integers(0,256,(20,32,2,5),dtype=np.uint8)
    tape[:,0,1,:] = tape[:,0,0,:]
    # Independently reassign the forty positions of each left plan.
    bits = np.unpackbits(tape[:,1:12,0],axis=-1)
    tape[:,1:12,1] = np.packbits(rng.permuted(bits,axis=2),axis=2)
    goals = rng.integers(0,256,(20,96,2,10),dtype=np.uint8)
    return rules,tape,goals


def design(x):
    # Flatten the plan axis, then take same-time and lag-one cross products.
    b,n,_,s = x.shape
    bits = np.unpackbits(x.reshape(-1,s,1),axis=-1,bitorder="little").astype(np.int16)
    def contrast(m):
        z = m.reshape(b,n,2,-1)
        return z[:,:,0]-z[:,:,1]
    m = contrast(bits.sum((1,2),dtype=np.int16))[:,:,0]
    same = contrast(bits.transpose(0,2,1)@bits)
    lag = contrast(bits[:,:-1].transpose(0,2,1)@bits[:,1:])
    column = 8*A+B
    features = np.concatenate([same.transpose(2,0,1)[column[:28]],lag.transpose(2,0,1)[column[28:]]])
    return m,features.transpose(1,2,0)


def answers(d,rules):
    m,x = d
    z = m.copy()
    for b,(graph,_) in enumerate(rules):
        for i,j,d,s in graph:
            z[b] += s*x[b,:,SITES.index((i,j,d))]
    return (z>=0).astype(np.int8)^np.array([flip for g,flip in rules],np.int8)[:,None]


def inputs(d,bits,n,blind=False):
    m,x = d
    labels = (m[:,:n]>=0) if blind else bits[:,:n]==bits[:,0:1]
    sign = np.where(labels,1.,-1.).astype(np.float32)
    desc = np.broadcast_to(D[None,:,None],(len(m),84,1)).astype(np.float32)
    return tuple(torch.from_numpy(y) for y in ((m[:,:n].astype(np.float32)+.5)*sign,
                                               x[:,:n,:]*sign[:,:,None],desc))


def targets(d,labels,first):
    m,x = d
    return tuple(torch.from_numpy(y) for y in (m.astype(np.float32)+.5,x.astype(np.float32),
        np.where(labels==first[:,None],1.,-1.).astype(np.float32)))


def batch(h,j,counts):
    cases,short,long = schedules(h,j)
    for terms,f in cases:
        counts[f"{len(terms)}-{sum(a[2] for a in terms)}-{f}"] += 1
    d,e = design(short),design(long)
    paid,win = answers(d,cases),answers(e,cases)
    require((d[0][:,:12]==0).all(),"unbalanced practice opening")
    require(np.array_equal(paid[:,0],[1-f for g,f in cases]),"tie polarity")
    length = LENGTHS[j%10]
    true = inputs(d,paid,length)
    blind = inputs(d,paid,length,True)
    future = targets(e,win,paid[:,0])
    rotate = tuple(z.index_select(0,(torch.arange(20)-1)%20) for z in future)
    detail = dict(n=length,tape=sha(short.tobytes()),paid=sha(paid.tobytes()),
                  future=sha(long.tobytes()),answers=sha(win.tobytes()))
    return ((true,future),(true,rotate),(blind,future)),detail


def initialize(h,raw=None):
    states = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True) if raw else [None]*3
    require(len(states)==3,"arm count")
    models = []
    for saved in states:
        torch.manual_seed(781212+h)
        model = Revision()
        optim = torch.optim.AdamW(model.parameters(),lr=.004)
        if saved is not None:
            model.load_state_dict(saved[0])
            optim.load_state_dict(saved[1])
        models.append((model,optim))
    return models


def objective(model,context,later):
    margin,x,truth = later
    loss = []
    for w,uncertainty in model(*context):
        pred = margin+torch.matmul(x,w.unsqueeze(2)).squeeze(2)
        loss.append(F.softplus((-pred*truth)/uncertainty).mean())
    return torch.stack(loss).dot(torch.tensor([1.,2.,3.]))/6


def update(pair,example):
    net,opt = pair
    opt.zero_grad(set_to_none=True)
    loss = objective(net,*example)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=1.,error_if_nonfinite=True)
    opt.step()
    return [loss.detach().item(),norm.item()]


def serialize(models):
    buff = io.BytesIO()
    torch.save([(m.state_dict(),o.state_dict()) for m,o in models],buff)
    return buff.getvalue()


def segment(h,start,end,prior,counts):
    models = initialize(h,prior)
    initial = [digest(m) for m,_ in models]
    batches,steps = [],[]
    for j in range(start//20,end//20):
        args,detail = batch(h,j,counts)
        batches.append(detail)
        steps.append([update(pair,xy) for pair,xy in zip(models,args,strict=True)])
    raw = serialize(models)
    record = dict(history=h,size=end,previous=start,initial=initial,batches=batches,steps=steps,
                  digests=[digest(m) for m,_ in models],checkpoint=sha(raw),bytes=len(raw),
                  queries=128*(end-start),observed=sum(96+m["n"] for m in batches)*20,
                  parameters=sum(p.numel() for p in models[0][0].parameters()))
    return raw,record


def archive(root,h):
    source = root/f"training-{h}.xz.b64"
    raw = lzma.decompress(base64.b64decode(source.read_bytes().strip(),validate=True))
    rows = list(map(json.loads,raw.splitlines()))
    same([(r["history"],r["size"],r["previous"]) for r in rows],
         [(h,100,0),(h,1000,100),(h,10000,1000)],"archive coverage")
    require(raw==b"".join(canonical(z)+b"\n" for z in rows),"archive format")
    return rows


def compare_states(a,b):
    require(type(a)==type(b),"state type")
    if isinstance(a,torch.Tensor):
        require(a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b),"state tensor")
    elif isinstance(a,dict):
        require(a.keys()==b.keys(),"state dict")
        for k in a:
            compare_states(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        for x,y in zip(a,b,strict=True):
            compare_states(x,y)
    else:
        require(a==b,"optimizer scalar")


def check_segment(row,raw,record,local=None):
    timing = {"cpu","peak","training","wall"}
    same({k:v for k,v in row.items() if k not in timing},record,"training replay")
    require(len(raw)==row["bytes"] and sha(raw)==row["checkpoint"],"serialized checkpoint")
    if local is not None:
        stem = local/f"learn-{row['history']}-{row['size']}"
        metadata = json.loads(stem.with_suffix(".json").read_bytes())
        same({k:v for k,v in metadata.items() if k not in timing},record,"local metadata")
        data = stem.with_suffix(".pt").read_bytes()
        require(sha(data)==metadata["checkpoint"],"local bytes")
        def decode(v):
            return torch.load(io.BytesIO(v),map_location="cpu",weights_only=True)
        compare_states(decode(data),decode(raw))


def overlap():
    # Revisit only the practice rule draws. Rotation is conditioned on the
    # source episode's own polarity, so two empty rules have identical targets.
    features,form = Counter(),Counter()
    for h in range(8):
        for j in range(500):
            rng = np.random.default_rng([417932,h,j])
            rules = [task(rng) for _ in range(20)]
            for i,(terms,f) in enumerate(rules):
                other = rules[i-1][0]
                require(len(terms) in (0,2,3,4) and sum(t[2] for t in terms)<=2,"practice support")
                require(len(set(frozenset(t[:2]) for t in terms))==len(terms),"practice pairs")
                features.update(terms)
                form["identical_after_rotation"] += int(set(terms)==set(other))
                form["same_nonempty_rule"] += int(bool(terms) and set(terms)==set(other))
                form["share_signed_term"] += int(bool(set(terms)&set(other)))
    return dict(form,distinct_signed_primitives=len(features),term_occurrences=sum(features.values()))


def analytical(model,context,feedback=True):
    # Evaluate the recurrent equations explicitly from the tensors. No cell,
    # hidden activation or forward callback is borrowed from Revision here.
    params = {k:v.double() for k,v in model.state_dict().items()}
    m,x,d = [v.double() for v in context]
    def linear(label,v):
        return v@params[label+".weight"].T+params[label+".bias"]
    h = torch.tanh(linear("initial.0",d)).unsqueeze(2).expand(-1,-1,2,-1)
    rms = x.norm(dim=2)/np.sqrt(x.shape[2])
    n = x.shape[1]
    basis = x.transpose(1,2)/(1+rms[:,None,:])
    fitted = m
    coeff = torch.zeros_like(d[...,0])
    for _ in range(3):
        var = torch.einsum("bnk,bk->bn",x*x,coeff*coeff)
        rows = torch.stack((fitted/(1+rms),m/(1+rms),(fitted-m)/(1+rms),rms,var,
                            torch.full_like(m,1/np.sqrt(n))),-1)
        y = linear("send.0",rows)
        signal = linear("send.2",y*torch.sigmoid(y))/np.sqrt(n)
        odd = basis@signal[:,:,:8]
        even = (basis*basis)@signal[:,:,8:]
        inp = torch.stack((torch.cat((odd,even),-1),torch.cat((-odd,even),-1)),dim=2)
        def affine(kind,v):
            return (v@params["revise.weight_"+kind].T+params["revise.bias_"+kind]).chunk(3,-1)
        i0,i1,i2 = affine("ih",inp)
        h0,h1,h2 = affine("hh",h)
        gate = torch.sigmoid(i1+h1)
        fresh = torch.tanh(i2+torch.sigmoid(i0+h0)*h2)
        h = gate*h+(1-gate)*fresh
        value = linear("rank",h).squeeze(3)
        coeff = torch.tanh(value[:,:,0]-value[:,:,1])
        fitted = m+torch.einsum("bnk,bk->bn",x,coeff)
        yield coeff,.25+F.softplus(linear("noise.0",h.mean((1,2))))
        if not feedback:
            coeff = torch.zeros_like(coeff)
            fitted = m


def renamed(rows,p):
    def mask(v):
        return sum(1<<p[i] for i in range(8) if v>>i&1)
    return [[[mask(x) for x in a],[mask(x) for x in b],y] for a,b,y in rows]


def mapping(p):
    idx = []
    for i,j,d in SITES:
        a,b = int(p[i]),int(p[j])
        if not d and a>b:
            a,b = b,a
        idx.append(SITES.index((a,b,d)))
    return np.array(idx)


def action_inputs(rows,blind):
    x = np.asarray([[a,b] for a,b,y in rows],np.uint8)[None]
    bits = np.asarray([[y for a,b,y in rows]],np.int8)
    return inputs(design(x),bits,len(rows),blind)


def signed_gram():
    # The incidence dot product counts each shared assignment. Identical
    # product indicators require one further unit on their own diagonal.
    incidence = np.zeros((84,80),np.int16)
    for k,(i,j,d) in enumerate(SITES):
        for t in range(d,10):
            incidence[k,8*(t-d)+i] += 1
            incidence[k,8*t+j] += 1
    return (incidence@incidence.T+np.diag(10-D))/8


def sparse(steps,heads,G):
    require(len(steps)==len(heads),"round count")
    groups = np.array([P.index(tuple(sorted((i,j)))) for i,j,d in SITES])
    keep = []
    for row,target in zip(steps,heads):
        goal = np.asarray(target,dtype=float)
        rhs = G@goal
        allowed = ~np.isin(groups,groups[keep])
        pair = len(row["terms"])-len(keep)==2
        require(pair==(len(steps)==3),"step arity")
        if pair:
            i,j = np.nonzero(np.triu(np.outer(allowed,allowed)&(groups[:,None]!=groups),1))
            add = np.column_stack((i,j))
        else:
            add = np.flatnonzero(allowed)[:,None]
        # Solve all augmented normal equations directly. The deployment
        # implementation instead updates a residual covariance.
        z = np.column_stack((np.broadcast_to(np.asarray(keep,int),(len(add),len(keep))),add))
        M = G[z[:,:,None],z[:,None,:]]
        coeff = np.linalg.solve(M,rhs[z][...,None])[...,0]
        obj = goal@rhs-np.einsum("ij,ij->i",coeff,rhs[z])
        here = np.flatnonzero(np.all(z==row["terms"],axis=1))
        require(len(here)==1 and len(z)==row["options"],"candidate list")
        idx = int(here[0])
        def cost(columns):
            return goal@rhs-(rhs[columns]@np.linalg.solve(G[np.ix_(columns,columns)],rhs[columns]) if columns else 0)
        start = cost(keep)
        require(abs(obj[idx]-obj.min())<1e-9 and abs(obj[idx]-row["loss"])<1e-9,"rank")
        require(abs(start-obj[idx]-row["gain"])<1e-9,"gain")
        require(np.max(abs(coeff[idx]-row["weights"]))<1e-9,"projection weights")
        solo = [start-cost(keep+[int(q)]) for q in add[idx]]
        require(np.max(abs(np.array(solo)-row["individual"]))<1e-9,"singleton gains")
        keep = row["terms"]
    w = np.zeros(84)
    w[keep] = coeff[idx]
    return w


def integer_spec(w):
    unit = min(16384,int((8191*512-421)/(80.5+10*np.abs(w).sum())))
    return dict(base=unit,edges=np.rint(w*unit).astype(int).tolist(),bias=round(.5*unit))


def binary(spec,data):
    m,x = data
    return m.astype(np.int64)*spec["base"]+x@np.asarray(spec["edges"],np.int64)+spec["bias"]>=0


def counterexample(models):
    # A legal two-term practice law with simultaneous penalties (0,4) and
    # (1,4) is invariant to swapping 0 and 1 and yields both training bits.
    from matchup.propose import propose
    rows = [[[0]*5,[0]*5,1],[[255,0,0,0,0],[15,240,0,0,0],0]]
    p = [1,0,2,3,4,5,6,7]
    same(renamed(rows,p),rows,"invariant rows")
    net = models["10000"]
    for estimate,_ in net(*action_inputs(rows,False)):
        require(torch.equal(estimate,estimate[:,mapping(p)]),"symmetric estimates")
    graphs,_ = propose(models,rows,extended=False)
    graphs["dense"] = integer_spec(estimate[0].detach().numpy().astype(float))
    q = [[17]*4+[0]*6,[1]*4+[16]*4+[0]*2]
    twin = renamed([[*q,0]],p)[0][:2]
    data = design(np.asarray([[q,twin]],np.uint8))
    same(binary(graphs["rolling"],data)[0].astype(int).tolist(),[0,1],"tie witness")
    require(len(set(binary(graphs["dense"],data)[0]))==1,"dense symmetry")
    from matchup.project import build
    from lab.graph import Program
    for key in ("rolling","dense"):
        machine = Program.load(build(graphs[key]).dump())
        observed = [machine.run([*a,512,*(v+256 for v in b),512])[-1] for a,b in (q,twin)]
        same(observed,binary(graphs[key],data)[0].astype(int).tolist(),"counterexample execution")
    return dict(i04=graphs["rolling"]["edges"][SITES.index((0,4,0))],
                i14=graphs["rolling"]["edges"][SITES.index((1,4,0))],
                unit=graphs["rolling"]["base"],first=0,swapped=1)


def symmetric(models):
    from matchup.propose import propose
    # Comparing all eight together with two separate four-team shifts gives
    # the same attendance. A crossing penalty explains the observed loss.
    rows = [[[0]*5,[0]*5,1]]+[[[255,0,0,0,0],[15,240,0,0,0],0] for _ in range(15)]
    out,trace = propose(models,rows)
    q = np.random.default_rng(812643).integers(0,256,(1,1024,2,10),dtype=np.uint8)
    m,x = design(q)
    changed = Counter()
    for i in (0,1,2,4,5,6):
        p = list(range(8))
        p[i],p[i+1] = p[i+1],p[i]
        same(rows,renamed(rows,p),"symmetric input")
        idx = mapping(p)
        for name in ("rolling","dense"):
            spec = out[name]
            renamed_edges = np.asarray(spec["edges"])[idx]
            changed[name+"_bindings"] += int(not np.array_equal(renamed_edges,spec["edges"]))
            a = binary(spec,(m,x))
            b = binary(spec,(m,x[:,:,idx]))
            changed[name+"_decisions"] += int(np.count_nonzero(a!=b))
    return dict(changed)


def fixtures(h):
    rules,short,_ = schedules(h,0)
    x = design(short)
    y = answers(x,rules)
    # Select a practice fixture with an informative first prefix, never by
    # learned selections or by any held outcome.
    changed = np.any((y[:,:16]==y[:,0:1])!=(x[0][:,:16]>=0),axis=1)
    i = np.flatnonzero(changed)[0]
    return [[a,b,int(v)] for (a,b),v in zip(short[i].tolist(),y[i])]


def check_forward(model,rows,blind,trace):
    context = action_inputs(rows,blind)
    heads = model(*context)
    same(trace,dict(inputs=[sha(z.numpy().tobytes()) for z in context],
                    outputs=[sha(w[0].numpy().tobytes()) for w,_ in heads],
                    noise=[float(noise[0,0]) for _,noise in heads]),"forward hash")
    for obs,expected in zip(heads,analytical(model,context),strict=True):
        for z,target in zip(obs,expected):
            require(torch.allclose(z.double(),target,atol=2e-5,rtol=2e-5),"forward equations")
    return [w[0].numpy() for w,_ in heads]


def feedback(model,rows,perm):
    context = action_inputs(rows,False)
    transformed = action_inputs(renamed(rows,perm),False)
    idx = mapping(perm)
    sign = torch.tensor(np.where(np.arange(84)%3==1,1.,-1.),dtype=torch.float32)
    m,x,d = context
    require(torch.equal(x,transformed[1][:,:,idx]),"renamed columns")
    altered = [[a,b,y^(j==1)] for j,(a,b,y) in enumerate(rows)]
    require(all(torch.equal(a,b) for a,b in zip(action_inputs(rows,True),action_inputs(altered,True))),
            "blind dependence")
    original = model(*context)
    for (w,v),(u,z),(r,t) in zip(original,model(*transformed),model(m,x*sign,d),strict=True):
        for expected,got in ((w,u[:,idx]),(w,r*sign),(v,z),(v,t)):
            require(torch.allclose(expected,got,atol=2e-5,rtol=2e-5),"equivariance")
    open_loop = list(analytical(model,context,False))
    normal = list(analytical(model,context))
    require(torch.equal(normal[0][0],open_loop[0][0]),"first round")
    no_feedback = float((open_loop[2][0]-normal[2][0]).abs().max())
    changed = model(*action_inputs(altered,False))
    return dict(feedback_changes=int(no_feedback>1e-6),
                answer_changes=int(float((original[2][0]-changed[2][0]).abs().max())>1e-6))


def interventions(graphs,trace,G):
    spec = graphs["rolling"]
    same(graphs["replay"],spec,"deterministic replay")
    same(graphs["restore"],spec,"restoration")
    require(trace["rolling"]==trace["replay"] and trace["steps"]["rolling"]==trace["steps"]["replay"],
            "trace replay")
    weights = np.asarray(spec["edges"])
    idx = np.flatnonzero(weights)
    if len(idx)<2:
        same([graphs["cut"],graphs["sham"],trace["edit"]],[spec,spec,None],"null edits")
    else:
        # Use exact integer numerators for the single-term score loss.
        eff = (10-D)*weights**2
        order = sorted(idx,key=lambda j:(-eff[j],j))
        for tag,k,j in (("cut","target",order[0]),("sham","small",order[-1])):
            removed = weights.copy()
            removed[j] = 0
            same(graphs[tag],dict(spec,edges=removed.tolist()),"removed edge")
            require(trace["edit"][k]==j,"intervention site")
        expected = np.diag(G)[idx]*weights[idx]**2/spec["base"]**2
        require(np.allclose(expected,trace["edit"]["importance"]),"removal costs")
    p = np.random.default_rng(512847).permutation(8)
    dest = np.zeros_like(weights)
    dest[mapping(p)] = weights
    same(graphs["shuffle"],dict(spec,edges=dest.tolist()),"shuffled binding")


@torch.no_grad()
def diagnostics(h,models):
    from matchup.propose import propose
    from matchup.structure import gram
    mapping_names = {"initial":"0","n100":"100","n1000":"1000","rolling":"10000","rotate":"rotate","blind":"blind"}
    stats = Counter()
    G = signed_gram()
    require(np.array_equal(gram(),G),"Gram matrix")
    path = fixtures(h)
    perm = np.random.default_rng(938601+h).permutation(8).tolist()
    for n in (16,32):
        rows = path[:n]
        output,trace = propose(models,rows)
        require(not trace["keep"] and trace["passes"]==7,"deployment safeguard")
        require(sum(item["options"] for step in trace["steps"].values() for item in step)==trace["proposals"],
                "proposal charge")
        interventions(output,trace,G)
        for name,key in mapping_names.items():
            heads = check_forward(models[key],rows,name=="blind",trace[name])
            steps = trace["steps"]
            weights = sparse(steps[name],heads,G)
            same(output[name],integer_spec(weights),"integer deployment")
            if name=="rolling":
                same(output["first"],integer_spec(heads[0].astype(float)),"first")
                same(output["dense"],integer_spec(heads[-1].astype(float)),"dense")
                stopped = np.zeros(84)
                first = steps[name][0]
                stopped[first["terms"]] = first["weights"]
                same(output["stop"],integer_spec(stopped),"stop")
                for mode,count in (("single",6),("final",3)):
                    alt = sparse(steps[mode],[heads[-1]]*count,G)
                    same(output[mode],integer_spec(alt),"alternative search")
        stats.update(feedback(models["10000"],rows,perm))
        changed,_ = propose(models,renamed(rows,perm))
        idx = mapping(perm)
        for name in ("rolling","dense"):
            z = output[name]["edges"]
            renamed_z = np.asarray(changed[name]["edges"])[idx]
            stats[name+"_renaming_differences"] += int(not np.array_equal(z,renamed_z))
        inverted = [[a,b,1-y] for a,b,y in rows]
        same(propose(models,inverted)[0],output,"recode invariance")
        for bit in (0,1):
            old = [[a,b,int(sum(map(int.bit_count,a))>=sum(map(int.bit_count,b)))^bit] for a,b,y in rows]
            baseline,control = propose(models,old)
            require(control["keep"] and all(value==[] for value in baseline.values()),"old retention")
            same(control["blind"],trace["blind"],"blind deletion")
        stats["practice_prefixes"] += 1
    stats.update(symmetric(models))
    return stats


def uninterrupted(h,rows):
    raw,combined = segment(h,0,1000,None,Counter())
    same(combined["steps"],rows[0]["steps"]+rows[1]["steps"],"resume losses and gradient norms")
    same(combined["digests"],rows[1]["digests"],"resume tensors")
    require(sha(raw)==rows[1]["checkpoint"],"resume optimizer")


def gather(models,n,raw,h=0):
    states = initialize(h,raw)
    models[str(n)] = states[0][0].eval()
    if n==10000:
        for arm,(net,_) in zip(ARMS[1:],states[1:]):
            models[arm] = net.eval()


def audit(root,local=None,replay=segment):
    totals,forms,stress = Counter(),Counter(),Counter()
    files,deterministic = [],[]
    for h in range(8):
        path = f"training-{h}.xz.b64"
        files.append(f"{sha((root/path).read_bytes())}  matchup/{path}\n")
    require("".join(files)==(root/"training.sha256").read_text(),"training archive digests")
    for h in range(8):
        models = {"0":initialize(h)[0][0].eval()}
        counts = Counter()
        raw = None
        rows = archive(root,h)
        for row in rows:
            n = row["size"]
            raw,rec = replay(h,row["previous"],n,raw,counts)
            check_segment(row,raw,rec,local)
            gather(models,n,raw,h)
            totals.update(environments=n-row["previous"],batches=len(rec["steps"]),updates=3*len(rec["steps"]),
                          paid=rec["queries"],observed=rec["observed"],snapshots=1,
                          arm_states=len(rec["digests"]))
            deterministic.append(rec)
        stress.update(diagnostics(h,models))
        forms.update(counts)
        if h==0:
            uninterrupted(h,rows)
            witness = counterexample(models)
    return dict(totals=totals,practice_by_size_delay_flip=forms,practice_overlap=overlap(),
                pressure=stress,parameters=deterministic[0]["parameters"],
                uninterrupted=1000,symmetry_counterexample=witness,trajectory=sha(canonical(deterministic)))


if __name__=="__main__":
    root = Path("matchup")
    print(canonical(audit(root,root/".cache" if "--local" in sys.argv[1:] else None)).decode())
