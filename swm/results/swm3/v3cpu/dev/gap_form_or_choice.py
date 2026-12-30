# where is the loss of learned sums lost: form or choice? same problems as su.py (practice4 asked, varied cuts), true number told to the same reader
import numpy as np,torch
from swm2.v3cpu import formulas as FM,book as BK,sums as SU,readers as RE,revise as RV
torch.set_num_threads(1); S='/tmp/claude-0/s/586355047453/scratchpad/'; z=dict(np.load(S+'su.npz')); one=[n for n in FM.F if n.startswith('I.')]; R=[]; told=[]; say=lambda d:'%+.3f [%.3f, %.3f]'%tuple(RV.interval(d))
def reader(v,a,y,k,m,yq):
    s=[]
    for q in m:
        H=RE.Heard(y[:q],k); p=H.tell(torch.tensor(v[:q],dtype=torch.float32),torch.tensor(a,dtype=torch.float32))[0].numpy(); s.append(-np.log(np.maximum(p[np.arange(len(yq)),yq],1e-4)).mean())
    return s
for i,n in enumerate(one):
    X,y,k,t,at=FM.problem(n,('practice4','asked'),cuts='varied'); R.append(reader(t,t[512:1536],y,k,(16,32,64),y[512:1536]))
    m=FM.F[n][0]; f=lambda x,n=n:torch.tensor(FM.norm.ppf(np.clip((np.argsort(np.argsort(FM.standard(n,x.numpy())))+.5)/len(x),.001,.999)),dtype=torch.float32)
    told.append(SU.split(f,m)[0])
R,told=np.array(R),np.array(told); own=np.stack([z[f'{m}|own'] for m in (16,32,64)],1); pl=np.stack([z[f'{m}|id'] for m in (16,32,64)],1)
print('true formulas told by a sum on free scales:',[(n,round(float(t),2)) for n,t in zip(one,told) if t<.97])
for nm,w in (('a sum (told > .97)',told>.97),('.9 to .97',(told<=.97)&(told>.9)),('no sum (< .9)',told<=.9)):
    print(nm,int(w.sum()),'true number',R[w].mean(0).round(3),'own scales',own[w].mean(0).round(3),'plain',pl[w].mean(0).round(3),'gap',(own-R)[w].mean(0).round(3),'own over plain',[say((pl-own)[w][:,j]) for j in range(3)])
np.savez(S+'gap.npz',true=R,told=told)
