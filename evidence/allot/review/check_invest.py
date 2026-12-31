"""Readback of the second-revision structured buyer, including off-policy controls."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
import torch
from lab.allot_ep import Sites
from allot.evidence import encode
if __package__:
    from . import check_sites as s
else:
    import check_sites as s

v=s.v
check=v.check


def checkpoint(folder,path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=Sites().eval()
    state=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(state['net'])
    token=v.sha(b''.join(q.detach().numpy().astype('<f4').tobytes() for q in net.state_dict().values()))
    report=json.loads((folder/'ep-trained-10000.json').read_bytes())
    check(report['final']==token==state['report']['steps'][-1],'frozen estimator')
    return net,token


def weights(logmass):
    m=max(logmass)
    d=np.exp(np.asarray([max(x-m,-15) for x in logmass]))
    return d/d.sum()


def menu(rng,mu):
    anchors=rng.integers(256,size=(192,1))
    other=rng.integers(256,size=(192,48))
    left=np.tile(anchors,(1,48))
    right=other.copy()
    left[::2],right[::2]=other[::2],anchors[::2]
    pairs=(left^255)+256*right
    distance=np.abs(s.h.features(pairs)@mu)+rng.random((192,48))*.1
    distance[::4]=rng.random((48,48))
    top=np.argsort(distance,kind='stable')
    choices=[]
    for codes,order in zip(pairs,top):
        selected=[]
        for idx in order:
            a=int(codes[idx])
            if a not in selected:
                selected.append(a)
            if len(selected)==3:
                break
        check(len(selected)==3,'menu width')
        choices.append(selected)
    return choices


def unpack(item):
    u,z=[],[]
    for n,t in enumerate(item,1):
        u.extend([(t%256)^255]*n)
        z.extend([t//256]*n)
    return [u,z]


def discrete(choices,cloud,mechanism):
    # Each posterior draw gives a weighted compatibility tally.
    # A repeated slot under Queue only serves the leading successes.
    bits=(s.h.features(np.asarray(choices)).reshape(-1,16)@cloud.T>=0).reshape(-1,3,128)
    if mechanism=='Queue':
        bits[::2]=np.logical_and.accumulate(bits[::2],axis=1)
    categories=bits[:,0].astype(int)+2*bits[:,1]+3*bits[:,2]
    membership=categories[:,None,:]==np.arange(7)[None,:,None]
    n=membership.sum(2)
    unit=cloud/np.linalg.norm(cloud,axis=1,keepdims=True).clip(1e-7)
    centroid=membership@unit
    # E||E[u|c]||^2 - ||E[u]||^2.
    gain=((centroid**2).sum(2)/np.maximum(n,1)).sum(1)/128-(unit.mean(0)**2).sum()
    return n/128,gain


def order(words,cloud,law,priors):
    result=[discrete(words,c,m) for c,m in zip(cloud,law)]
    probabilities=np.stack([u for u,_ in result])
    spreads=np.stack([z for _,z in result])
    pred=(probabilities*priors[:,None,None]).sum(0)
    def entropy(p):
        return -(p*np.log(np.maximum(1.e-12,p))).sum(axis=-1)
    info=entropy(pred)-priors@entropy(probabilities)
    dispersion=priors@spreads
    score=entropy(pred)+1.25*info+3*dispersion
    return score,pred,info,dispersion


def inference(net,bank,x,y,adjust):
    ids,prob,info=encode(x,y,bank)
    signs=torch.from_numpy(s.h.features(ids)[None])
    prior=weights(info['mass'])
    rng=np.random.default_rng(59103+len(y))
    means,cloud,states=[],[],[]
    for j in range(2):
        # The registered six-step moment estimator and checkpoint are shared.
        # No acquisition, ranking or selection routines are imported.
        with torch.no_grad():
            path,cov,local=net(signs,torch.from_numpy(prob[j][None]),6,adjust)
        mu=path[-1,0].numpy()
        means.append(mu)
        projected=np.rint(mu*60/max(1e-8,max(abs(mu)))).astype(int).reshape(2,8).tolist()
        states.append(dict(rule=list(bank[j]),v=projected,mass=float(prior[j]),
                           state=v.sha(b''.join(t.numpy().tobytes() for t in local))))
        cloud.append(mu+rng.standard_normal((128,16))@np.linalg.cholesky(cov[0].numpy()).T)
    choices=menu(rng,prior@np.array(means))
    laws=[s.w.KNOWN[r] for r in bank]
    values,pred,info_gain,dispersion=order(choices,cloud,laws,prior)
    j,t=map(int,np.argsort(-values,kind='stable')[:2])
    return dict(item=unpack(choices[j]),other=unpack(choices[t]),decision=j,
                score=values[j],second=values[t],law=info_gain[j],dispersion=dispersion[j],
                predicted=pred[j].tolist(),alt=pred[t].tolist(),prices=info['meter'],
                candidates=states,sha=v.sha(choices),tied=abs(values[j]-values[t])<1e-11)


def verify(actual,logged,word):
    check(actual['item']==word and all(actual[k]==logged[k] for k in
          ('decision','other','candidates','sha','prices')),'chosen menu')
    check((logged['proposals'],logged['draws'],logged['comparisons'],logged['steps'])==
          (192,256,147456,12),'cost')
    err=max(float(np.max(abs(np.asarray(actual[k])-logged[k]))) for k in
            ('score','second','law','dispersion','predicted','alt'))
    check(err<1e-10,'distribution')
    return err


def audit(folder,path):
    net,digest=checkpoint(folder,path)
    bank=tuple(map(tuple,s.checkpoints(folder)[0]))
    rows=v.archive(folder,'tapes','invest')
    summary=Counter()
    worst=0.
    menus=[]
    for row in rows:
        x,y=v.evidence(row,'invest')
        d=row['data']
        check(len(d['events'])==32 and v.allowed(row['cost'],30),'length and budget')
        record=[]
        assignments=Counter()
        for i,event in enumerate(d['events']):
            check(event['obs']==i,'observations')
            if i<2:
                check(event['opening'],'commissioning')
                continue
            actual=inference(net,bank,x[:i],y[:i],True)
            worst=max(worst,verify(actual,event,x[i]))
            base=inference(net,bank,x[:i],y[:i],False)
            check(base['item']==event['base']['item'] and
                  abs(base['score']-event['base']['score'])<1e-10,'analytic control')
            a=int(base['item']!=x[i])
            assignments.update(actual=1,analytic=1,analytic_changes=a,tied=int(actual['tied']))
            t=None
            if i>2:
                b,r=d['events'][i-1]['prices']
                reverse=(1 if y[0]>=0 else -1)*(2*b+6*r)-y[i-1]
                shadow=inference(net,bank,x[:i],y[:i-1]+[reverse],True)
                z=event['switch']
                check(reverse==z['value'] and shadow['item']==z['item'] and
                      abs(shadow['score']-z['score'])<1e-10,'reversed evidence')
                t=int(shadow['item']!=x[i])
                assignments.update(reversed=1,reversed_changes=t)
            else:
                check('switch' not in event,'no third reading yet')
            record.append([a,t])
        check(d['work']==dict(calls=89,updates=1068,first_choices=30,withheld=30,
                              switched=29,comparisons=89*147456),'design work')
        summary.update(assignments)
        menus.append(record)
    return dict(archive=v.sha(rows),checkpoint=digest,counters=summary,
                differences=v.sha(menus),max_error=worst)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    path=Path(sys.argv[2]) if len(sys.argv)>2 else Path('work/.cache/allot/ep/trained-10000-6.pt')
    print(v.canonical(audit(folder,path)).decode())
