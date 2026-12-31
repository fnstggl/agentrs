"""Independent numerical reconstruction of feedback and determinant acquisitions."""
from itertools import combinations,permutations
import numpy as np
if __package__:
    from . import intensity_math as m
else:
    import intensity_math as m

check=m.check
STRUCTURES=[(0,0,0)]+[(1,i,j) for i,j in combinations(range(1,5),2)]+[
    (2,i,j) for i,j in permutations(range(1,5),2)]
FAMILY=[[[k,i],[k+(k==2),j]] for k,i,j in STRUCTURES]
BREAKS=(8,12,16,24,32)
REG=np.diag([.04]*24+[1.])


def near(actual,ref):
    check(np.shape(actual)==np.shape(ref) and np.allclose(actual,ref,rtol=2e-9,atol=1e-8),'numerical path')


def components(x,models):
    # Effective regressors for the two squared terms of each projection.
    now=m.CHARS[x].astype(float)
    prev=np.zeros((5,*now.shape))
    for lag in range(1,5):
        prev[lag,:,lag:]=now[:,:-lag]
    design=[]
    for k,i,j in models:
        terms=[]
        for delay,sign in [(i,-1),(j,1)]:
            old=prev[delay]
            terms.append([(now+sign*old if k==2 else now),old if k==1 else prev[0]])
        design.append(terms)
    return np.asarray(design).reshape(len(models),2,2,-1,12)


def evaluate(A,B,w,need_grad=True):
    q=A@w[...,None]
    r=B@w[...,None]
    total=(q*q+r*r)[...,0].sum(1)
    if not need_grad:
        return total
    v=(q*A+r*B)*2
    return total,v.transpose(0,2,1,3).reshape(len(v),-1,24)


def regression(x,y,log):
    # Three starts for each of 19 layouts. Eliminate the constant by centering.
    frame=components(x,STRUCTURES)
    A,B=frame[:,:,0],frame[:,:,1]
    y=np.ravel(y)
    sign=int(np.sign(y.mean())) or 1
    obs=y*sign
    centered=(obs-obs.mean())[None,None,:,None]/obs.size
    mat=A.swapaxes(2,3)@(A*centered)+B.swapaxes(2,3)@(B*centered)
    eig=np.linalg.eigh(mat)[1]
    leading=eig[...,-1].copy()
    for i,(a,b) in enumerate(leading):
        if abs((a*b).sum())>.8:
            leading[i,1]=eig[i,1,:,-2]
    other=m.generator(3492+len(x)).normal(0,4.5,(2*len(leading),2,12))
    w=np.concatenate([16*leading,other])
    A,B=(np.concatenate([v]*3) for v in [A,B])
    penalty=np.full(len(w),.06)
    path=[]
    for _ in range(13):
        pred,J=evaluate(A,B,w)
        J-=J.mean(1,keepdims=True)
        residual=pred-obs
        residual-=residual.mean(1,keepdims=True)
        H=J.swapaxes(1,2)@J
        lam=10+penalty*np.trace(H,axis1=1,axis2=2)/24
        i=np.arange(24)
        H[:,i,i]+=lam[:,None]
        right=J.swapaxes(1,2)@residual[...,None]
        proposal=np.clip(w-np.linalg.solve(H,right).reshape(w.shape),-10,10)
        alt=evaluate(A,B,proposal,False)-obs
        alt-=alt.mean(1,keepdims=True)
        before=(residual**2).sum(1)
        after=(alt**2).sum(1)
        accept=after<before
        w[accept]=proposal[accept]
        penalty=np.clip(penalty*np.where(accept,.4,5),.0001,10)
        path.append([int(accept.sum()),float(np.minimum(before,after).min())])
    response=evaluate(A,B,w,False)
    bias=(obs-response).mean(1)
    loss=np.square(response+bias[:,None]-obs).sum(1)
    top=np.argsort(loss,kind='stable')[:8]
    check(log['n']==len(x) and log['sign']==sign and log['layouts']==[
        FAMILY[i%19] for i in top],'feedback pool')
    near(log['loss'],loss)
    near(log['path'],path)
    near(log['w'],w[top])
    near(log['bias'],bias[top])
    return [STRUCTURES[i%19] for i in top],w[top],bias[top],sign


def feedback(rng,x,y,log):
    check(len(log)==4,'feedback intervals')
    for first,end,trace in zip(BREAKS[:-1],BREAKS[1:],log):
        pool,w,bias,direction=regression(x[:first],y[:first],trace)
        check(len(trace['offers'])==end-first,'feedback records')
        for i,item in enumerate(trace['offers'],first):
            menu=rng.integers(1,4097,(96,8))
            menu[48:,1::2]=4097-menu[48:,::2]
            terms=components(menu,pool)
            f=evaluate(terms[:,:,0],terms[:,:,1],w,False)
            responses=direction*(f.reshape(8,96,8)+bias[:,None,None])
            values=np.var(responses,axis=0).sum(1)
            winner=int(np.argmax(values))
            check(winner==item['i'] and np.array_equal(menu[winner],x[i]),'feedback action')
            near([item['best'],item['second']],np.sort(values)[-2:][::-1])
            near(item['forecast'],responses[:,winner])


def design_prediction(frame,theta,jacobian=True):
    h=theta[...,:24].reshape(len(frame),-1,2,1,12,1)
    z=(frame[:,None]@h)[...,0]
    pred=(z*z).sum((2,3))/160+theta[...,24,None]
    if not jacobian:
        return pred
    j=(frame[:,None]*z[...,None]).sum(axis=3)/80
    gradient=np.concatenate((j[:,:,0],j[:,:,1],np.ones((*pred.shape,1))),axis=-1)
    return pred,gradient


def estimate_design(rng,x,y,fit):
    frame=components(x,STRUCTURES)
    obs=np.ravel(y)/160.
    bias=obs[:15].mean()
    direction=1 if obs[15:].mean()>bias else -1
    target=obs*direction
    amp=(target[15:].mean()-bias*direction)*160
    size=np.sqrt(np.clip(amp/np.array([2]+[3.5]*18),12,550))
    residual=target-target[15:].mean()
    moments=(frame.swapaxes(-1,-2)@(frame*residual[:,None])).sum(axis=2)
    basis=np.linalg.eigh(moments)[1]
    seed=rng.standard_normal((19,6,2,12))
    for j in range(2):
        seed[:,j,0]=basis[:,0,:,-1-j]
        seed[:,j,1]=basis[:,1,:,-2+j]
    seed/=np.linalg.norm(seed,axis=-1,keepdims=True)
    theta=np.empty((19,6,25))
    theta[...,:24]=(seed*size[:,None,None,None]).reshape(19,6,24)
    theta[...,24]=bias*direction
    weights=np.full((19,6),.2)
    for _ in range(14):
        pred,J=design_prediction(frame,theta)
        err=target-pred
        gram=J.swapaxes(-2,-1)@J+.1*REG
        grad=(J.swapaxes(-2,-1)@err[...,None])[...,0]-.1*(theta@REG)
        trial=theta+np.linalg.solve(gram+weights[...,None,None]*np.eye(25),grad[...,None])[...,0]
        trial=np.clip(trial,-9.4,9.4)
        trial[...,24]=trial[...,24].clip(-1.5,1.5)
        alt=target-design_prediction(frame,trial,False)
        penalty=((trial-theta)@REG*(trial+theta)).sum(-1)
        better=(alt**2-err**2).sum(-1)+.1*penalty<0
        theta[better]=trial[better]
        weights=np.clip(weights*np.where(better,.4,4),.002,50)
    loss=np.square(target-design_prediction(frame,theta,False)).sum(-1)
    lowest=loss.min(1)
    subset=np.argsort(lowest,kind='stable')[:4]
    selected=theta[subset,loss.argmin(1)[subset]]
    p=np.exp(-np.minimum(100,(lowest[subset]-lowest.min())/10))
    p=.9*p/p.sum()+.025
    modes=np.asarray(STRUCTURES)[subset]
    near(p,fit['weight'])
    check(fit['prefix']==len(x) and modes.tolist()==fit['modes'],'design pool')
    J=design_prediction(frame[subset],selected[:,None])[1][:,0]
    return modes,selected[:,None],p,J.swapaxes(-2,-1)@J+REG


def menu_words(r,models,theta,p):
    menu=r.integers(0,2,(224,8,12))*2-1
    sel=r.choice(4,size=168,p=p)
    side=r.integers(0,2,168)
    target=theta[sel,0,:24].reshape(-1,2,12)[np.arange(168),side]
    change=r.uniform(.07,.39,size=(168,1,1))
    noise=np.where(r.random((168,8,12))<change,-1,1)
    flip=r.integers(0,2,(168,8))*2-1
    chain=r.random(168)<.5
    length=models[sel,side+1]
    for j in range(1,8):
        link=chain&(length>0)&(length<=j)
        flip[link,j]=flip[link,j-length[link]]*(2*side[link]-1)
    menu[:168]=np.where(target>0,1,-1)[:,None]*noise*flip[...,None]
    return 1+(menu>0)@(2**np.arange(12))


def design(x,y,log):
    r=m.generator(5692317)
    # The first six discretionary words are three scrambled Walsh designs.
    walsh=np.array([[1-2*((j&i).bit_count()%2) for j in range(1,16)] for i in range(16)])
    for n in range(2,8,2):
        rows=r.permutation(16)
        cols=r.permutation(15)[:12]
        v=walsh[rows][:,cols]*(2*r.integers(0,2,12)-1)
        check(np.array_equal(v,m.CHARS[x[n:n+2]].reshape(16,12)),'Walsh opening')
    check(log['steps']==14*456 and log['starts']==456 and log['menu_count']==224*24 and
          len(log['objective'])==24 and len(log['fits'])==4,'design charges')
    for first,end,fit in zip(BREAKS[:-1],BREAKS[1:],log['fits']):
        modes,theta,p,gram=estimate_design(r,x[:first],y[:first],fit)
        for i in range(first,end):
            words=menu_words(r,modes,theta,p)
            pred,J=design_prediction(components(words,modes),theta)
            V=pred.reshape(4,224,8)
            D=V-(p[:,None,None]*V).sum(0)
            J=J.reshape(4,224,8,25)
            within=J@np.linalg.inv(gram)[:,None]@J.transpose(0,1,3,2)
            spread=within+D[...,None]*D[...,None,:]
            M=np.eye(8)+(spread*p[:,None,None,None]).sum(0)
            score=np.linalg.slogdet(M)[1]
            selected=int(np.argmax(score))
            check(np.array_equal(x[i],words[selected]),('design decision',i))
            near(score[selected],log['objective'][i-8])
            gram+=J[:,selected].transpose(0,2,1)@J[:,selected]


def orders(name,x,y,log):
    check(np.array_equal(x[:2],m.OPEN),'openings')
    if name=='design':
        design(x,y,log)
        return
    r=m.generator(10535)
    if name=='pulse':
        expected=np.zeros((30,8),int)
        expected[:,0]=r.integers(1,4097,30)
    else:
        expected=r.integers(1,4097,(30 if name=='uniform' else 6,8))
    check(np.array_equal(x[2:2+len(expected)],expected),'fixed schedule')
    if name=='feedback':
        feedback(r,x,y,log)
    else:
        check(name in ('uniform','pulse') and log==[],'schedule')


def paid(name,t,replay):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==32 and all(len(w)==8 and all(type(i) is int and 0<=i<=4096
          for i in w) for w in x),'purchase')
    check(t['bill']==m.price(32) and t['ok']==m.fee(t['cost']),'order price')
    check(t['sha']==m.sha([x,y])==replay['sha'] and replay['actions']==0 and
          replay['seal']==m.sha({k:t[k] for k in ('x','y','sha','seals','log')}),'playback')
    m.fee(replay['cost'])
    check(t['seals']==[m.sha([x[:j+1],y[:j]]) for j in range(32)],'pre-reply commitments')
    g=t['g']
    truth=m.expected(*m.device(g,t['k']),x)
    observed=truth+160*m.generator(g+1000000).standard_normal((32,8))
    check(np.array_equal(observed,y),'response')
    orders(name,np.asarray(x),np.asarray(y),t['log'])


def run(root):
    result={}
    for b in m.BUYERS:
        tapes=m.load(root,'buy-'+b)
        for t,r in zip(tapes,m.load(root,'play-'+b),strict=True):
            try:
                paid(b,t,r)
            except Exception as exc:
                raise ValueError((b,t['g'],t['k'])) from exc
        for i in range(0,len(tapes),5):
            a,c=tapes[i+3:i+5]
            length=32 if b=='pulse' else 2
            check(a['x'][:length]==c['x'][:length] and a['y'][:length]==c['y'][:length],'twins')
        result[b]=dict(rows=len(tapes),moves=sum(t['bill']['moves'] for t in tapes),
                       readings=sum(t['bill']['readings'] for t in tapes),
                       missed=sum(not t['ok'] for t in tapes),
                       max_cpu=max(t['cost']['cpu'] for t in tapes),
                       max_kib=max(t['cost']['kib'] for t in tapes),sha=m.sha(tapes))
    return result


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(run(parser.parse_args().root),sort_keys=True,indent=2))
