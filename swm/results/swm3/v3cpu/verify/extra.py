import io,contextlib,collections,itertools
with contextlib.redirect_stdout(io.StringIO()):
    import stream as ST, precision as PR, bodies as BO
from common import *
from scipy import stats
print('--- STREAM')
D=ST.D
print('all 16 origins: stream over recent',ST.contrast('stream','recent',gs=range(16))); print('first half',ST.contrast('stream','recent',gs=range(8)))
print('last quarter over recent',ST.contrast('stream','recent',gs=range(12,16)))
print('first-half stream over pooled',ST.contrast('stream','pooled',gs=range(8)))
opm=[np.mean([ST.val(w,s_,g,'within')-ST.val(w,s_,g,'stream') for w in range(16) for s_ in (0,1) for g in range(8,16) if D[w,s_,g,'stream']['operation']==o]) for o in ('length','angle','wave','nearer')]
print('origin-weighted per op',np.round(opm,4),'operations as random',s(t(opm)))
for o in ('length','angle','wave','nearer'):
    late=[(w,s_,g) for w in range(16) for s_ in (0,1) for g in range(8,16) if D[w,s_,g,'stream']['operation']==o]
    f=lambda a,pre:np.mean([any(pre in k for k in D[(*x,a)]['kept']) for x in late])
    print(f"  {o:7} n{len(late)} kept uses: word in stream {f('stream','new'):.2f} grouped {f('grouped','new'):.2f} any invention in stream {np.mean([any(('new' in k or 'here' in k) for k in D[(*x,'stream')]['kept']) for x in late]):.2f} swap word {f('swap','new'):.2f} within here {f('within','here'):.2f} told true {f('told','true'):.2f} | told over within",round(np.mean([ST.val(*x,'within')-ST.val(*x,'told') for x in late]),3),'told over given',round(np.mean([ST.val(*x,'given')-ST.val(*x,'told') for x in late]),3))
# chance share of the commonest operation for kin of these sizes
r=np.random.default_rng(0); sizes=[[len(k) for k in l['kin'].values()] for l in ST.logs]; q=[]
for _ in range(400):
    a=b=0
    for sz in sizes:
        for n in sz:
            c=min(n,16); k=r.permutation(16)[:c]<8; m=k.sum(); a+=max(m,c-m); b+=c
    q.append(a/b)
print('chance majority share given word sizes',np.mean(q).round(3),'sizes',collections.Counter(n for x in sizes for n in x))
pur=collections.defaultdict(lambda:[0,0])
for l in ST.logs:
    for k in l['kin'].values():
        o,c=collections.Counter(k).most_common(1)[0]; pur[o][0]+=c; pur[o][1]+=len(k)
print('purity per op',{o:(v[0]/v[1],v[1]) for o,v in pur.items()})
print('--- PRECISION')
c=PR.con
for g in ('true pairs','found'):
    print(g)
    for N,a in ((2,'again'),(4,'again'),(4,'climbed'),(4,'network'),(8,'again'),(16,'again'),(16,'climbed'),(16,'network')): print('  reference body (one search, 4 other origins, 340 starts) over',a,N,c(0,'unchanged',N,a,g))
print('again 16 over again 4',c(16,'again',4,'again')); print('again 16 over 1',c(16,'again',1,'again'))
print('network vs again: ',*['\n  '+str(N)+' '+c(N,'again',N,'network') for N in (2,4,8,16)])
print('gap closed again vs climbed @16 per op',{o:round((np.mean([PR.cell(o,k,16,'true pairs','climbed')-PR.cell(o,k,16,'true pairs','again') for k in (1,2,3,4)]))/(np.mean([PR.cell(o,k,16,'true pairs','climbed')-PR.cell(o,k,0,'true pairs','true') for k in (1,2,3,4)])),2) for o in PR.OPS})
print('--- BODIES')
c=BO.con
for g in ('true pairs','found'):
    print(g); print('  A/A: unchanged (random, 340 starts, 4 origins) over random (the same)',c('unchanged','random',g)); print('     restart metric',c('unchanged','random',g,'restart'))
    for a in ('learned','blind','random, long','random, again','learned, again'): print('  unchanged over',a,c('unchanged',a,g))
    print('  learned over random without wave',c('learned','random',g,ops=('length','angle','nearer'))); print('  learned over blind without wave',c('learned','blind',g,ops=('length','angle','nearer')))
    print('  learned over wrong, without length and wave',c('learned','wrong operation',g,ops=('angle','nearer')))
    print('  wrong over empty',c('wrong operation','empty',g))
# only problems with a slot
print('--- slope of loss in log seconds, random -> long, and the seconds handicap of again')
for g in ('true pairs','found'):
    d=np.mean([BO.cell(o,k,g,'random')-BO.cell(o,k,g,'random, long') for o in BO.OPS for k in BO.K]); sl=d/np.log(85.3/33.2); print(g,'gain',d.round(4),'per e-fold',sl.round(4),'handicap of again',(sl*np.log(85.3/74.6)).round(4))
# single history to history spread of the loss of random bodies
sp=[np.std([BO.cell(o,k,'true pairs','random',hs=(h,)) for h in range(3)],ddof=1) for o in BO.OPS for k in BO.K]; print('sd between histories of a cell, random',np.sqrt(np.mean(np.square(sp))).round(4))
