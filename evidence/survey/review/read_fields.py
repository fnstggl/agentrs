"""Check submitted program descriptions against paid costs and recorded orientations."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
if __package__:
    from . import survey_math as a
    from . import read_survey as u
else:
    import survey_math as a
    import read_survey as u


def pattern_pool():
    styles=[]
    for width in (1,2,3,4,6,8,12):
        for phase in range(width):
            stripe=[int((q+phase)%(2*width)>=width) for q in range(24)]
            rows=[stripe[j//24] for j in range(576)]
            cols=stripe*24
            styles.extend([rows,cols,[int(a!=b) for a,b in zip(rows,cols)]])
    return np.array(styles,np.int8)


PATTERNS=pattern_pool()


def library(x,d,report,chosen):
    trivial=[dict(kind='flat')]+[dict(kind='key',direction=q) for q in range(4)]
    errors=[int((a.predict(m,x)!=d).sum()) for m in trivial]
    positions=a.locations(x)
    labels=PATTERNS[:,positions]
    start=np.zeros(d.shape,dtype=int)
    for j in range(1,d.shape[1]):
        start[:,j]=np.where(np.asarray(x)[:,j+1]==np.asarray(x)[:,j],start[:,j-1],j)
    for past in (labels[:,:,np.maximum(0,np.arange(d.shape[1])-1)],
                 np.take_along_axis(labels,start[None,:,:],axis=2)):
        bad=(labels[:,:,1:]!=past)!=(d==2)
        errors.extend(bad.sum(axis=(1,2)).tolist())
    ix=errors.index(min(errors))
    a.check(report==dict(loss=errors,pick=ix),'library risks')
    if ix<5:
        a.check(chosen==trivial[ix],'fixed choice')
    else:
        i,r=divmod(ix-5,len(PATTERNS))
        a.check(chosen==dict(kind=['lag','run'][i],field=PATTERNS[r].tolist()),'library field')
    return len(errors)


def covariance():
    # Spectral autocorrelation of the wrapped Gaussian kernel, then the exact
    # identity for correlations of thresholded, centered Gaussian signs.
    dist=np.minimum(np.arange(24),24-np.arange(24))
    kernel=np.exp(-np.square(dist)/(2*1.5**2))*(dist<=6)
    filt=kernel[:,None]*kernel
    corr=np.fft.ifft2(abs(np.fft.fft2(filt))**2).real
    corr/=corr[0,0]
    signed=1-2*np.arccos(np.clip(corr,-1.,1.))/np.pi
    i,j=np.divmod(np.arange(576),24)
    return signed[i[:,None]-i,j[:,None]-j]


PRIOR=covariance()
STARTS=dict(nearest=32,linear=1,multiple=32,deep=512,known=512)


def verify_steps(states,entry,method,truth,chosen,stats):
    keys={truth} if method=='known' else set(states)
    notes=entry['steps']
    a.check(set(notes)==keys and entry['laws']=={i:v[0] for i,v in states.items()},'considered laws')
    pick=min(keys,key=lambda i:(notes[i]['evidence'],i))
    a.check(chosen['kind']==entry['pick']==pick,'nominated law')
    for k in keys:
        z=notes[k]
        h,phase,index=states[k]
        seen=np.flatnonzero(phase)
        o=np.asarray(z['orient'])
        a.check(len(o)==len(h['sizes']) and np.all(abs(o)==1),'orientations')
        actual=phase[seen]*o[index[seen]]
        if method=='random':
            a.check(z['evidence']==0,'random')
            p=None
        else:
            weights=np.linalg.solve(PRIOR[np.ix_(seen,seen)],actual)
            energy=float(actual@weights)
            a.check(np.isclose(energy,z['evidence'],rtol=1e-10,atol=1e-9)
                    and z['evidence']==min(z['energies']),'quadratic')
            a.check(z['starts']==len(z['energies'])==STARTS[method] and o[0]==1,'count')
            stats['orientation_energies']+=1
            if method=='nearest':
                distances=u.DIST[:,seen]
                p=actual[np.argmin(distances,axis=1)]
            else:
                p=PRIOR[:,seen]@weights
        if k==pick:
            field=np.asarray(chosen['field'])
            a.check(np.array_equal(2*field[seen]-1,actual),'observed sites')
            stats['orientation_maps']+=1
            if method in ('random','nearest'):
                a.check(a.sha((2.*field-1.).tobytes())==z['estimate'],'integer field hash')
            if p is not None:
                low=abs(p)<1e-10
                wrong=field!=(p>0)
                a.check(not (wrong&~low).any(),'projected sites')
                stats['low_margin']+=int(low.sum())
                stats['low_margin_disagreements']+=int(wrong.sum())
                stats['checked_sites']+=576


def check_fits(tape,row,stats):
    x0,y0=tape['x'],tape['y']
    truth=tape['k'].lower().replace('flip','flat')
    for n,suffix in [(16,''),(32,'-cold')]:
        x,d=x0[:n],np.abs(y0[:n])
        modes=u.laws(x,d)
        compact=u.compact(x,d)
        log=row['log'][str(n)]
        for m in ('library','random','nearest','linear','multiple','deep','known'):
            spec=row['arms'][m+suffix]['spec']
            info=log[m]
            if m=='library':
                stats['library_risks']+=library(x,d,info,spec)
                continue
            a.check(np.array_equal(a.predict(spec,x),d),'paid answer')
            if m=='known' and truth=='flat':
                a.check(info=={'control':'flat'} and spec=={'kind':'flat'},'known flat')
            elif m=='known' and truth=='key':
                allowed=[v['direction'] for v in compact if v['kind']=='key']
                a.check(info['allowed']==allowed and spec==dict(kind='key',direction=allowed[0]),'key fit')
            elif m!='known' and compact:
                a.check(compact[0]==spec==info['control'],'compact priority')
            else:
                verify_steps(modes,info,m,truth,spec,stats)
            stats['paid_consistent']+=1


def review(root,b):
    tapes=u.archive(root,'tapes-'+b)
    rows=u.archive(root,'plain-'+b)
    stats=Counter()
    for t,f in zip(tapes,rows,strict=True):
        check_fits(t,f,stats)
    return dict(tapes=a.sha(tapes),fits=a.sha(rows),counts=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',choices=u.BUYERS,nargs='+',default=u.BUYERS)
    args=p.parse_args()
    print(a.canonical({b:review(args.root,b) for b in args.buyers}).decode())
