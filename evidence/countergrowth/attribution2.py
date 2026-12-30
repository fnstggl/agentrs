"""Post-hoc attribution on previously collected paths. No new purchases or training."""
from collections import Counter
from recount import *
from camera import table

def wiring(g,target):
    # Map learned group handles to true neighborhood numbers, scorer only.
    keys={tuple(sorted(c)):k for k,c in enumerate(target)}
    if any(tuple(sorted(c)) not in keys for c in g):return None
    return [keys[tuple(sorted(c))] for c in g]

def right(p,perm):
    if not p or perm is None:return False
    if any(len(a)!=3 or a[2]!=2 for a in p):return False
    return all(perm[a[0]]//2==perm[a[1]]//2 for a in p)

def trace(row,im):
    x,y,g,f=table(im,row['seed'],1)
    group=row['groups']
    perm=wiring(group,g)
    pats=patterns()
    ans=[i for i,p in enumerate(pats) if right(p,perm)]
    assert len(ans)==int(perm is not None)
    t=row['tape']
    out=Counter(recoverable=int(bool(ans)))
    pair=decode(group,x)
    live=row['programs']['live']
    old=row['path'][0][0]
    for j,k in [(live,'true'),(old,'early'),(row['programs'].get('pool'),'pool'),
                (row['cold']['32'],'restart'),(row['programs'].get('wrong'),'wrong')]:
        if j is not None:out[k]=int(j in ans)
    for n in [16,32]:
        snap=t[:n]
        if ans:
            j=ans[0]
            annual=refit(pair,j,y,snap)
            out['wired'+str(n)]=int((annual[72:]==y[72:]).sum())
            out['winner'+str(n)]=row['report'][str(n)][0]['live']
            errs=[int(np.sum(refit(pair,i,y,snap)[snap]!=y[snap])) for i in range(len(pats))]
            out['tied_or_better'+str(n)]=sum(z<=errs[j] for z in errs)
            out['strictly_better'+str(n)]=sum(z<errs[j] for z in errs)
        cuts=pair(old)
        bins=cuts[0][72:]>cuts[1][72:]
        winner=refit(pair,live,y,snap)[72:]
        for z in [False,True]:
            mask=bins==z
            if len(set(winner[mask]))>1:
                out['new_partition'+str(n)]=1
        if 'old_ceiling' in row['report'][str(n)][0]:out['beat_bound'+str(n)]=int(row['report'][str(n)][0]['live']>row['report'][str(n)][0]['old_ceiling'])
    for i,v in enumerate(row['path']):
        before,a,p,opts,adv,bv,guess,ba,ans0,after=v
        out['sensitive']+=int(opts[0]!=opts[1])
        out['sensitive_right']+=int(opts[0]!=opts[1] and opts[ans0]==after)
        out['buyer_change']+=int(ba!=a)
        pre=refit(pair,before,y,t[:i+8])
        post=refit(pair,after,y,t[:i+9])
        gain=int(np.sum(post[72:]==y[72:]))-int(np.sum(pre[72:]==y[72:]))
        out['pred_sign']+=int((adv>0)==(gain>0))
        out['constant']+=int(gain<=0)
        out['gain']+=gain
        out['loss_steps']+=int(gain<0)
        out['gain_steps']+=int(gain>0)
        out['brier_micro']+=round((p-ans0)**2*1000000)
    return out

images=load_sample_images().images
rows=[json.loads(t) for t in open('study.jsonl')][3:]
assert len(rows)==192
for mode in ('active','blind','passive','disagree'):
    total=Counter()
    for row in rows:
        if row['policy']==mode and row['law']=='hard':
            total.update(trace(row,images[row['site']]))
    print(mode,dict(total))
