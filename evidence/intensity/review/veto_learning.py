"""Recover signed paired credits and both refusal fits using public practice only."""
from pathlib import Path
import gzip,json
import numpy as np
from intensity.review import intensity_math as m,training_read as tr

ROOT=Path('intensity')
NAMES=('true','shift')
check=m.check


def read(key):
    raw=gzip.decompress((ROOT/(key+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(m.canonical(rows)==raw and [r['g'] for r in rows]==list(tr.HISTORIES),key)
    return rows


def descriptors(signal,truth,offset,slope):
    # B x layouts x ticks x candidates. All moments are prefix-only.
    prediction=signal*slope[:,:,None,:]+offset[:,:,None,:]
    err=(prediction-truth[...,None])/160
    q=np.square(err)
    orders=q.reshape((*q.shape[:2],-1,8,q.shape[-1])).mean(3)
    mse=orders.mean(2)
    activity=np.sqrt(np.square(signal).mean(2))/640
    mean=signal.mean(2)/640
    features=np.stack([np.log1p(mse),np.abs(slope),activity,mean,np.abs(offset)/240,
        np.abs(err).mean(2),(np.abs(err)<=1).mean(2),np.log1p(orders).std(2),
        np.log1p(orders.max(2)),np.sqrt(mse)],axis=-1)
    u=features.clip(0,8)
    return np.concatenate([u,np.square(u),u.clip(max=1)],axis=-1),mse


def batch(x,y):
    ab=tr.inputs(x[:,:16])
    params=tr.fit_axis(*ab,y[:,:16])
    codes=tr.integer_candidates(params)
    f=tr.responses(ab,codes)
    target=y[:,:16].reshape(len(x),1,-1)
    value=tr.responses(ab,params[:,:,None,:]).squeeze(3)
    sign=np.where(target.mean(2)>=target[:,:,:15].mean(2),1.,-1.)
    relaxed=np.var(value-target*sign[...,None],axis=2)
    family=relaxed.argmin(1)
    ids=np.arange(len(x))
    raw=params[ids,family][:,None,:]*np.linspace(.78,1.24,9)[:,None]
    closest=np.square(raw-codes[ids,family,:9]).sum(2).argmin(1)
    base=(ids,family,closest)
    centered=tr.centered(f,2)
    ss=np.square(centered).sum(2)
    beta=np.einsum('bmij,bi->bmj',centered,tr.centered(target,2)[:,0])/np.maximum(1.e-10,ss)
    bias=target.mean(2,keepdims=True)-beta*f.mean(2)
    desc,mse=descriptors(f,target,bias,beta)
    delta=desc-desc[base][:,None,None,:]
    gap=tr.responses(tr.inputs(x[:,16:]),codes)*beta[:,:,None,:]+bias[:,:,None,:]
    z=y[:,16:].reshape(len(x),1,-1,1)
    out=np.square((gap-z)/160).mean(2)
    credit=out-out[base][:,None,None]
    weight=np.exp(-4*(np.log1p(mse)-np.log1p(mse.min((1,2),keepdims=True))))
    weight=.85*weight/weight.sum((1,2),keepdims=True)+.15/(13*33)
    check(delta.shape==(len(x),13,33,30) and np.max(abs(weight.sum((1,2))-1))<1.e-12,'shape')
    check(not np.any(delta[base]) and not np.any(credit[base]),'reference zero')
    return delta,credit,weight,np.column_stack((family,closest)).tolist()


def normal_equations(D,t,p):
    n,w=D.shape[0],D.shape[-1]
    z=D.reshape(-1,w)
    # Keep each predecessor's entire candidate array when shifting.
    target=t[np.r_[-1,0:n-1]]
    weighted=z.T*p.ravel()
    return weighted@z,weighted@t.ravel(),weighted@target.ravel()


def scores(D,t,p,fit):
    out={}
    for name,w in dict(none=np.zeros(30),**fit).items():
        z=D@w
        mismatch=(z<0)!=(t<0)
        out[name]=dict(squared=float((p*np.square(z-t)).sum()),
                       regret=float((p*np.abs(t)*mismatch).sum()))
    return out


def recover(practice,record):
    g=practice['g']
    check(record['orders']==0 and g==record['g'] and len(record['train'])==50 and
          len(record['check'])==5,'fit roster')
    G=np.zeros((30,30))
    b=np.zeros((2,30))
    zeros=0
    fitness=[]
    signs=[]
    for idx,log in enumerate(record['train']+record['check']):
        x,y=tr.generate(g,20*idx)
        prior=practice['log'][idx]
        check(log['start']==prior['start']==20*idx and prior['tape']==tr.seal(x,y),'paid source')
        D,t,p,ref=batch(x,y)
        check(log['sha']==tr.seal(D,t,p),('credit',g,idx))
        if idx<50:
            check(log['ref']==ref and log['count']==t.size and log['tape']==prior['tape'],'reference')
            m.fee(log['cost'])
            gram,truth,shift=normal_equations(D,t,p)
            G+=gram;b[0]+=truth;b[1]+=shift
            zeros+=int(np.count_nonzero(~np.any(D,axis=3)))
            if idx==49:
                check(m.sha(G.tobytes())==record['gram'],'Gram hash')
                H=G+.1*np.eye(30)
                fit={name:np.linalg.solve(H,t) for name,t in zip(NAMES,b)}
                check(all(np.array_equal(record['fit'][name],w) for name,w in fit.items()),'coefficients')
                check(np.linalg.norm(H@np.stack(list(fit.values())).T-b.T)<1.e-6,'normal equations')
        else:
            results=scores(D,t,p,fit)
            check(results==log['results'],'calibration')
            fitness.append(results)
            signs.append([int(((D@v)<0).sum()) for v in fit.values()])
    m.fee(record['all'])
    summary=dict(g=g,weights=m.sha(record['fit']),zero_descriptors=zeros,
        check={name:{k:sum(f[name][k] for f in fitness)/100 for k in ['squared','regret']}
                  for name in ('none',*NAMES)},predicted_changes=np.sum(signs,axis=0).tolist())
    return fit,summary


def run():
    results=[recover(p,r)[1] for p,r in zip(read('practice'),read('returns'),strict=True)]
    return dict(rows=results,candidates=8*1100*429,training=8000,validation_cases=800,
        validation={name:{k:float(np.mean([z['check'][name][k] for z in results]))
                          for k in ['squared','regret']} for name in ('none',*NAMES)})


if __name__=='__main__':
    print(m.canonical(run()).decode())
