"""Replay unsigned paired-practice training without held output or case data."""
from collections import Counter
from pathlib import Path
import base64
import io
import json
import lzma
import sys

from matchup.review import train_review as first
from matchup.review.train_review import canonical,sha,same,require,digest
import numpy as np
import torch
from torch.nn import functional as F
from lab.portable import Transport


def source_model(root,h,folder):
    """Check previous archive before loading any local model, or recreate in memory."""
    original = first.archive(root,h)
    p = folder/f"learn-{h}-10000.pt"
    if p.is_file():
        raw = p.read_bytes()
    else:
        raw = None
        for row in original:
            raw,rec = first.segment(h,row["previous"],row["size"],raw,Counter())
            first.check_segment(row,raw,rec)
    require(sha(raw)==original[-1]["checkpoint"],"prior source checkpoint")
    agent = first.initialize(h,raw)[0][0].eval().requires_grad_(False)
    require(digest(agent)==original[-1]["digests"][0],"true 10k source")
    return agent


def pairs(h,j):
    rng = np.random.default_rng([678013,h,j])
    laws = [first.task(rng) for _ in range(20)]
    related = []
    for graph,f in laws:
        edges = [(a,b,d,2*int(rng.integers(2))-1) for a,b,d,_ in graph]
        related.append((edges,1))
    def draw(count,length,balanced):
        tape = rng.integers(0,256,(20,count,2,length),dtype=np.uint8)
        if balanced:
            tape[:,0,1] = tape[:,0,0]
            bits = np.unpackbits(tape[:,1:1+balanced,0],axis=2)
            tape[:,1:1+balanced,1] = np.packbits(rng.permuted(bits,axis=2),axis=2)
        return tape
    return laws,related,draw(16,5,11),draw(8,5,7),draw(96,10,0)


def measure(h,j,stats):
    laws,related,a,b,c = pairs(h,j)
    d,r,g = first.design(a),first.design(b),first.design(c)
    y,z,q = first.answers(d,laws),first.answers(r,related),first.answers(g,related)
    require((d[0][:,:12]==0).all() and (r[0]==0).all(),"balanced counts")
    require(np.array_equal(a[:,0,0],a[:,0,1]) and np.array_equal(b[:,0,0],b[:,0,1]),"calibration")
    require((z[:,0]==0).all(),"inverted recipient")
    for k,(source,polarity) in enumerate(laws):
        target = related[k][0]
        require([e[:3] for e in source]==[e[:3] for e in target],"shared terms")
        require(0<=len(source)<=4 and sum(e[2] for e in source)<=2,"support")
        stats["empty"] += int(not source)
        stats["recipient_flips"] += int(related[k][1])
        stats["donor_flips"] += polarity
        stats["signs"] += len(source)
        stats["retained_signs"] += sum(i==j for i,j in zip(source,target))
        stats["all_signs_retained_nonempty"] += int(bool(source) and source==target)
        other = {e[:3] for e in related[k-1][0]}
        kept = {e[:3] for e in source}
        stats["rotated_same_unsigned"] += int(kept==other)
        stats["rotated_same_empty"] += int(not kept and not other)
        stats["rotated_any_shared"] += int(bool(kept&other))
    sig = sha(b"".join(v.tobytes() for v in (a,y,b,z,c,q)))
    return (d,y),(r,z),(g,q),sig


def unsigned(context,outputs):
    margin,changes,memory = context
    initial,middle,final = [z for z,_ in outputs]
    normalized = changes/(1+changes.square().mean(2,keepdim=True).sqrt())
    revised = margin+torch.matmul(changes,final.unsqueeze(2)).squeeze(2)
    def support(score):
        return (normalized*torch.sigmoid(-.5*score).unsqueeze(2)).sum(1)/np.sqrt(changes.size(1))
    raw,updated = support(margin),support(revised)
    indicators = [initial.abs(),middle.abs(),final.abs(),(initial-final).abs(),(middle-final).abs(),
                  raw.abs(),updated.abs(),raw*final,updated*final,normalized.square().mean(1),
                  normalized.abs().amax(1)]
    return torch.cat((torch.stack(indicators,dim=2),memory),dim=2)


@torch.no_grad()
def condition(agent,donor,recipient,goals):
    source = first.inputs(*donor,16)
    profile = unsigned(source,agent(*source))
    m,updates,_ = first.inputs(*recipient,8)
    require(torch.all(m.abs()==.5).item() and not updates[:,0].count_nonzero().item(),"balanced recipient")
    base,delta,wins = first.targets(*goals,recipient[1][:,0])
    evidence = (updates[:,1:],delta,base,wins)
    shifted = tuple(t.index_select(0,(torch.arange(len(t))-1)%len(t)) for t in evidence)
    return (profile,evidence),(profile,shifted)


def make(h,prior=None):
    saved = torch.load(io.BytesIO(prior),map_location="cpu",weights_only=True) if prior else (None,None)
    require(len(saved)==2,"paired arms")
    models = []
    for state in saved:
        torch.manual_seed(873122+h)
        learner = Transport()
        opt = torch.optim.AdamW(learner.parameters(),lr=.005)
        if state is not None:
            learner.load_state_dict(state[0])
            opt.load_state_dict(state[1])
        models.append((learner,opt))
    return models


def importance(model,terms):
    local = model.encode(terms)
    mean = local.mean(dim=1,keepdim=True)
    mixed = torch.cat((local,mean.expand_as(local)),dim=2)
    logits = model.evaluate(mixed).squeeze(2)
    return F.softplus(logits-2)+.0001


def objective(model,terms,evidence,primal=False):
    x,goals,margin,target = evidence
    w = importance(model,terms)
    ones = torch.ones((*x.shape[:2],1),dtype=x.dtype)
    xt = x.transpose(1,2)
    if primal:
        # Independent 84-coefficient normal equations for differential checks.
        beta = torch.linalg.solve(xt@x+torch.diag_embed(w.reciprocal()),xt@ones)
    else:
        adjoint = w.unsqueeze(2)*xt
        alpha = torch.linalg.solve(x@adjoint+torch.eye(x.size(1),dtype=x.dtype),ones)
        beta = adjoint@alpha
    prediction = (goals@beta.squeeze(2).unsqueeze(2)).squeeze(2)
    strength = .25+4*model.scale.sigmoid()
    score = margin+prediction*strength
    return F.softplus((-score*target)/2).mean()


def update(model,opt,example):
    opt.zero_grad(set_to_none=True)
    loss = objective(model,*example)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [loss.detach().item(),norm.item()]


def replay(h,start,end,agent,prior,stats):
    models = make(h,prior)
    before = [digest(net) for net,_ in models]
    source = digest(agent)
    batches = []
    for j in range(start//20,end//20):
        d,r,g,sig = measure(h,j,stats)
        args = condition(agent,d,r,g)
        updates = [update(net,opt,a) for (net,opt),a in zip(models,args,strict=True)]
        batches.append([sig,updates])
    require(digest(agent)==source and all(p.grad is None for p in agent.parameters()),"frozen source")
    raw = first.serialize(models)
    meta = dict(history=h,size=end,previous=start,source=source,batches=batches,initial=before,
                digests=[digest(net) for net,_ in models],checkpoint=sha(raw),bytes=len(raw),
                parameters=sum(x.numel() for x in models[0][0].parameters()),questions=120*(end-start))
    return raw,meta


def records(root,h):
    entry = root/f"portable-{h}.xz.b64"
    raw = lzma.decompress(base64.b64decode(entry.read_bytes().strip(),validate=True))
    lines = [json.loads(row) for row in raw.splitlines()]
    same([(q["history"],q["previous"],q["size"]) for q in lines],[(h,0,100),(h,100,1000),(h,1000,10000)],"coverage")
    require(b"".join(canonical(row)+b"\n" for row in lines)==raw,"archive format")
    return lines


def deterministic(meta):
    return {k:v for k,v in meta.items() if k not in ("cpu","wall","peak","fitting")}


def check(row,raw,meta,local=None):
    same(deterministic(row),meta,"training replay")
    require(len(raw)==row["bytes"] and sha(raw)==row["checkpoint"],"checkpoint identity")
    if local:
        stem = local/f"portable-{row['history']}-{row['size']}"
        same(deterministic(json.loads(stem.with_suffix(".json").read_bytes())),meta,"local metadata")
        data = stem.with_suffix(".pt").read_bytes()
        require(sha(data)==row["checkpoint"],"local tensor bytes")
        def decode(v):
            return torch.load(io.BytesIO(v),map_location="cpu",weights_only=True)
        first.compare_states(decode(raw),decode(data))


def gradients(net,args):
    """Cross-check the analytic dual used for training against a direct primal fit."""
    model = net.double()
    params = tuple(model.parameters())
    terms = args[0].double()
    evidence = tuple(x.double() for x in args[1])
    values = [objective(model,terms,evidence,primal=True),objective(model,terms,evidence),
              model.loss(terms,evidence)]
    traces = [torch.autograd.grad(loss,params) for loss in values]
    for value,gradient in zip(values[1:],traces[1:]):
        require(torch.allclose(values[0],value,rtol=1e-10,atol=1e-11),"primal value")
        for left,right in zip(traces[0],gradient,strict=True):
            require(torch.allclose(left,right,rtol=1e-9,atol=1e-10),"primal gradient")
    return sum(g.numel() for g in traces[0])


def pressure(h,agent,raw):
    donor,recipient,goals,_ = measure(h,0,Counter())
    live,rotated = condition(agent,donor,recipient,goals)
    require(torch.equal(live[0],rotated[0]),"fixed donor")
    require([list(x.shape) for x in live[1]]==[[20,7,84],[20,96,84],[20,96],[20,96]],"recipient shape")
    for x,y in zip(live[1],rotated[1],strict=True):
        require(torch.equal(x,torch.cat([y[1:],y[:1]])),"paired rotation")
    def invert(pair):
        return pair[0],pair[1]^1
    for args,other in zip((live,rotated),condition(agent,invert(donor),invert(recipient),invert(goals))):
        require(torch.equal(args[0],other[0]) and all(torch.equal(u,v) for u,v in zip(args[1],other[1])),
                "polarity dependence")
    m,x,roles = first.inputs(*donor,16)
    mask = torch.where(torch.arange(84)%3==0,-1.,1.)
    transformed = (m,x*mask,roles)
    mirrored = unsigned(transformed,agent(*transformed))
    require(torch.allclose(mirrored,live[0],rtol=1e-5,atol=1e-6),"column sign dependence")
    changed = goals[1].copy()
    changed[0,0] ^= 1
    variants = condition(agent,donor,recipient,(goals[0],changed))
    for i,(before,after) in enumerate(zip((live,rotated),variants)):
        require(torch.equal(before[0],after[0]),"future in donor")
        require(all(torch.equal(a,b) for a,b in zip(before[1][:-1],after[1][:-1])),"future in fit")
        same((before[1][-1]!=after[1][-1]).nonzero().tolist(),[[i,0]],"future assignment")
    count = 0
    for (model,opt),args in zip(make(h,raw),(live,rotated),strict=True):
        count += gradients(model,args)
    return count


def audit(root,folder=None,local=False,run=replay):
    base = root/".cache"
    if folder is None:
        folder = base
    total,overlap = Counter(),Counter()
    evidence = []
    for h in range(8):
        source = source_model(root,h,folder)
        raw = None
        stats = Counter()
        for row in records(root,h):
            a,b = row["previous"],row["size"]
            raw,meta = run(h,a,b,source,raw,stats)
            check(row,raw,meta,base if local else None)
            total.update(pairs=b-a,questions=meta["questions"],batches=len(meta["batches"]),
                         updates=2*len(meta["batches"]),bundles=1,arm_states=len(meta["digests"]))
            evidence.append(meta)
        overlap.update(stats)
        total["primal_gradient_entries"] += pressure(h,source,raw)
    return dict(totals=total,practice=overlap,parameters=evidence[0]["parameters"],
                trajectory=sha(canonical(evidence)),histories=8)


if __name__=="__main__":
    print(canonical(audit(Path("matchup"),local="--local" in sys.argv[1:])).decode())
