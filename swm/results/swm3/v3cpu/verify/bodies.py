from common import *
import collections,itertools
rows=load('bodies-dev'); S=[r for r in rows if 'new' in r]; L=[r for r in rows if r.get('search')]
OPS=('length','angle','wave','nearer'); A=('learned','blind','random','random, long','learned, again','random, again'); ONCE=('unchanged','unchanged, other name','empty','true','wrong operation'); K=(1,2,3,4)
D={(r['operation'],r['seed'],r['history'],r['graph'],r['arm'],r['recipient'],r['problem']):r for r in S}
H=lambda a:(-1,) if a in ONCE else (0,1,2)
def cell(o,k,g,a,m='new',slot=None,hs=None):
    v=[D[o,k,h,g,a,b,p][m] for h in (hs or H(a)) for b in range(6) for p in range(4,9) if slot is None or (D[o,k,h,g,a,b,p]['slots']>0)==slot]
    return np.mean(v) if v else np.nan
def hb(o,k,g,a,m='new'):
    M=np.array([[np.mean([D[o,k,h,g,a,b,p][m] for p in range(4,9)]) for b in range(6)] for h in H(a)]); return M if len(M)==3 else np.repeat(M,3,0)
def con(a1,a2,g='true pairs',m='new',m2=None,ops=OPS):
    X=np.array([[cell(o,k,g,a2,m2 or m)-cell(o,k,g,a1,m) for o in ops] for k in K]); tr=X.mean(1)
    # crossed bootstrap: histories and recipients resampled within the 16 fixed cells
    r=np.random.default_rng(1); E=[hb(o,k,g,a2,m2 or m)-hb(o,k,g,a1,m) for o in ops for k in K]
    b=[np.mean([e[np.ix_(r.integers(0,3,3),r.integers(0,6,6))].mean() for e in E]) for _ in range(2000)]
    # cells with operations as fixed: remove operation means, 12 df
    res=X-X.mean(0); n=X.size; df=n-len(ops); h=stats.t.ppf(.975,df)*np.sqrt((res**2).sum()/df/n); f=(X.mean(),X.mean()-h,X.mean()+h)
    return s(t(tr))+' tr:'+' '.join(f'{v:+.3f}' for v in tr)+' op:'+' '.join(f'{o[:2]}{v:+.3f}' for o,v in zip(ops,X.mean(0)))+' | 16cells '+s(t(X.ravel()))+' | ops fixed '+s(f)+' | crossed boot '+s((X.mean(),*np.percentile(b,[2.5,97.5])))
print('same body two names, max diff',max(abs(D[o,k,-1,g,'unchanged',b,p][m]-D[o,k,-1,g,'unchanged, other name',b,p][m]) for o in OPS for k in K for g in ('true pairs','found') for b in range(6) for p in range(4,9) for m in ('8','new','replay','restart')))
z={(o,k,b,p):D[o,k,-1,'found','unchanged',b,p]['slots'] for o in OPS for k in K for b in range(6) for p in range(4,9)}
print('found: problems with slot',np.mean([v>0 for v in z.values()]),'recipients',np.mean([z[o,k,b,4]>0 for o in OPS for k in K for b in range(6)]),{o:np.mean([z[o,k,b,4]>0 for k in K for b in range(6)]) for o in OPS})
print('unequal without slot',sum(len({D[o,k,h,'found',a,b,p]['new'] for a in A+ONCE for h in H(a)})>1 for (o,k,b,p),v in z.items() if v==0))
P=[('learned','blind'),('learned','random'),('random, again','random, long'),('learned, again','random, again'),('learned','wrong operation'),('true','learned'),('learned, again','learned'),('random, again','random'),('random, long','random'),('learned, again','random, long'),('learned','random, long'),('blind','random'),('true','learned, again'),('true','random, again'),('unchanged','empty'),('learned','empty'),('true','empty'),('true','unchanged'),('random, long','wrong operation'),('empty','wrong operation'),('unchanged','wrong operation')]
for g in ('true pairs','found'):
    print('==',g); print('  means',{a:tuple(round(np.mean([cell(o,k,g,a,m) for o in OPS for k in K]),4) for m in ('8','new','replay','restart')) for a in A+ONCE})
    for a,b in P: print(f'  {a} saves over {b}:',con(a,b,g))
    print('  new over replay:'); [print('    ',a,con(a,a,g,'new','replay')) for a in A+('true','unchanged','empty')]
    print('  new over restart (state worth)'); [print('    ',a,con(a,a,g,'new','restart')) for a in A+('true','unchanged','empty')]
    print('  new over 8'); [print('    ',a,con(a,a,g,'new','8')) for a in ('learned','random','random, again','true','empty')]
    print('  8-row loss: learned over blind',con('learned','blind',g,'8'),'\n     learned over random',con('learned','random',g,'8'),'\n    random again over long',con('random, again','random, long',g,'8'))
print('restart metric (true pairs)',*['\n  '+a+' over '+b+' '+con(a,b,m='restart') for a,b in P[:4]])
print('SECONDS',*[f"\n {a:15} mean {np.mean([l['seconds'] for l in L if l['arm']==a]):.1f} median {np.median([l['seconds'] for l in L if l['arm']==a]):.1f} range {min(l['seconds'] for l in L if l['arm']==a):.0f}-{max(l['seconds'] for l in L if l['arm']==a):.0f} nats {np.mean([l['nats'] for l in L if l['arm']==a]):.1f}" for a in A])
c={(l['operation'],l['seed'],l['history'],l['arm']):l for l in L}; u=[(o,k,h) for o in OPS for k in K for h in range(3)]
for a,b in (('learned','blind'),('learned','random'),('random, again','random, long'),('learned, again','random, again')):
    q=np.array([c[(*x,a)]['seconds']/c[(*x,b)]['seconds'] for x in u]); d=np.array([[np.mean([c[o,k,h,a]['nats']-c[o,k,h,b]['nats'] for h in range(3)]) for o in OPS] for k in K])
    print('sec ratio',a,'/',b,'mean',q.mean().round(3),'share a longer',np.mean(q>1),'| nats diff',s(t(d.mean(1))),'per op',d.mean(0).round(1),'share a higher',np.mean([c[(*x,a)]['nats']>c[(*x,b)]['nats'] for x in u]))
# does nats predict loss, histories within cells
x=[];y=[]
for o in OPS:
    for k in K:
        for h in range(3):
            n=np.array([c[o,k,h,a]['nats'] for a in A]); l=np.array([cell(o,k,'true pairs',a,hs=(h,)) for a in A]); x+=list(n-n.mean()); y+=list(l-l.mean())
print('within history: corr nats, loss',stats.pearsonr(x,y), 'slope per nat',np.polyfit(x,y,1)[0])
print('identical bodies: again==first', {a:np.mean([c[(*q,a+', again')]['z']==c[(*q,a)]['z'] for q in u]) for a in ('learned','random')}, 'learned again==random again',np.mean([c[(*q,'learned, again')]['z']==c[(*q,'random, again')]['z'] for q in u]))
print('lower loss on training-level needed? min detectable: sd of training contrasts', {f'{a}|{b}':round(np.std([np.mean([cell(o,k,"true pairs",b)-cell(o,k,"true pairs",a) for o in OPS]) for k in K],ddof=1),4) for a,b in P[:4]})
