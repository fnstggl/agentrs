"""Independently price the chosen words. The policy's rejected candidates are hashed."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m,read_rings as r
else:
    import read_math as m,read_rings as r
check=m.check
BIT=np.zeros((14,4096),dtype='i2')
BIT[:12]=2*((np.arange(4096)>>np.arange(12)[:,None])&1)-1
BIT[12]=1  # Reserved constant. Index 13 returns zero on unseen history.
ACTION=np.r_[np.arange(90).reshape(2,45).T.ravel(),np.arange(90,100)]


def stratified(n):
    s=817208509+37*n
    mask=2**64-1
    rows=[]
    for _ in range(160):
        s^=s>>12
        s^=(s<<25)&mask
        s^=s>>27
        top=((s*0x2545F4914F6CDD1D)&mask)>>32
        rows.append((top+.5)/2**32)
    return ((np.arange(128)+rows[:128])/128,(np.arange(32)+rows[128:])/32)


def bank(p,table,indices):
    old,rings,_=p
    mass=np.r_[rings.transpose(2,0,1).ravel(),np.roll(old,-1,axis=0).ravel()]
    # Uniform stratification over the supplied order of atoms with duplicate coalescing.
    ids,counts=np.unique(np.searchsorted(np.cumsum(mass),indices,side='right'),return_counts=True)
    control=ids>=4*r.N
    sign=1-2*(ids%2)
    layout=table[:,np.minimum(ids//4,r.N-1)].T
    law=np.where(control,0,1+(ids//2)%2)
    key=np.where(control,(ids-4*r.N)//2,-1)
    return law,layout,key,sign,counts/128


def distribution(w,atoms):
    law,layout,key,sign,weights=atoms
    matrix=np.ones((len(law),4096),dtype=np.int32)
    pref=np.full(10,-1)
    active=np.zeros_like(law)
    for t,token in enumerate(w):
        i=token//2
        a,b=pref[r.L[layout[:,i]]],pref[r.R[layout[:,i]]]
        j=np.select((law==1,law==2),(np.maximum(a,b),a),default=12)
        k=np.where(law==2,b,12)
        active+=(j>=0)&(k>=0)
        dir0=sign*(2*(token%2)-1)*np.where(i==key,-1,1)
        u=1<<t
        delta=dir0[:,None]*BIT[j,:u]*BIT[k,:u]
        matrix[:,u:2*u]=matrix[:,:u]*(2+delta)
        matrix[:,:u]*=2-delta
        pref[i]=t
    check(np.all(matrix.sum(1)==4**12) and matrix.min()>0,'response support')
    mixture=weights@matrix
    p=mixture/(4**12)
    info=float(-np.sum(p*np.log2(p))-12+(active@weights)*(.75*np.log2(3)-1))
    return info,matrix,mixture


def gains(atoms,prob):
    """Compute conditional projections against a fresh 24-poll law."""
    law,layout,key,sign,weights=atoms
    coding=np.zeros((len(weights),10,91))
    for i,(mode,slots,j,s) in enumerate(zip(law,layout,key,sign)):
        if mode==0:
            coding[i,:,90]=s*np.where(np.arange(10)==j,-1,1)
        else:
            coding[i,np.arange(10),slots+45*(mode-1)]=s
    mean=np.einsum('sa,aij->sij',np.vstack([weights,prob]),coding)
    # Volume-weighted quadratic move under the uniform future query policy.
    change=mean[1:]-mean[0]
    rdiff=change[:,:,:45]
    movement=((change[:,:,90]**2).sum(1)+
              (rdiff*(rdiff@r.COV)).sum((1,2))+
              r.B*(change[:,:,45:90]**2).sum((1,2)))
    rows=np.concatenate([mean[:,:,:45]@r.COV,
                         r.B*mean[:,:,45:90],
                         r.U*(mean[:,:,:45]@r.INC)],axis=2)
    positive=np.where(r.ALLOWED,2*np.abs(rows)-r.NORM,-1e10)
    best_local=np.maximum(0,positive.max(2)).sum(1)
    base_index=ACTION[positive[0][:,ACTION].argmax(1)]
    pairs=(np.arange(10),base_index)
    signed=np.where(positive[0][pairs]>0,np.sign(rows[0][pairs]),0)
    fixed=(2*rows[:,np.arange(10),base_index]*signed-abs(signed)*r.NORM[base_index]).sum(1)
    simple=mean[:,:,90].sum(1,keepdims=True)-2*np.c_[mean[:,:,90],np.zeros(len(mean))]
    control=2*abs(simple)-10
    if best_local[0]<control[0].max():
        best=control[0].argmax()
        fixed=2*np.sign(simple[0,best])*simple[:,best]-10
    gain=np.maximum(best_local,control.max(1))-fixed
    check(abs(gain[0])<1e-10 and gain.min()>-1e-10,'relaxed projection')
    return movement,gain[1:]


def audit(w,n,p,table,ev,cnt):
    indices,cuts=stratified(n)
    atoms=bank(p,table,indices)
    check(len(atoms[-1])==ev['work']['bank_states'],'bank size')
    info,matrix,mixture=distribution(w,atoms)
    ids,reps=np.unique(np.searchsorted(mixture.cumsum()/(4**12),cuts,side='right'),
                       return_counts=True)
    posterior=(matrix[:,ids].T*atoms[-1])/mixture[ids,None]
    check(r.close(posterior.sum(1),1.),'normalization')
    move,benefit=gains(atoms,posterior)
    spread=float(reps@move/32)
    change=float(reps@benefit/32)
    score=info+.7*(spread+change)
    check(r.close([info,spread,change,score],
                  [ev['information'],ev['movement'],ev['switch'],ev['utility']]),
          ('decision value',info,spread,change,score,ev['switch']))
    cnt.update(orders=1,bank_atoms=len(matrix),joint_distributions=len(matrix),
               outcomes=4096,scenario_cells=len(reps))


def run(root):
    table,_=r.catalog()
    cnt=Counter()
    for t in m.read(root,'buy-active'):
        entries=r.contributions(t['x'],t['y'])
        for n in range(2,32):
            p=r.posterior(r.data(entries,n),table)
            ev=t['events'][n]
            try:
                audit(t['x'][n],n,p,table,ev,cnt)
            except Exception as error:
                raise ValueError((t['g'],t['k'],n)) from error
    return dict(selected=cnt)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.pack(run(ap.parse_args().root)).decode())
