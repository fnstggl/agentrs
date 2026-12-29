from common import *
import collections,itertools
rows=load('precision-dev'); S=[r for r in rows if 'new' in r]; L=[r for r in rows if r.get('search')]
OPS=('length','angle','wave','nearer'); A=('climbed','again','loosened','network'); AT=(1,2,4,8,16)
D={(r['operation'],r['seed'],r.get('origins',0),r['graph'],r['arm'],r['recipient'],r['problem']):r for r in S}
def cell(o,s_,N,g,a,m='new',cond=None):
    return np.mean([D[o,s_,N,g,a,b,p][m] for b in range(6) for p in range(4,9)])
def con(N1,a1,N2,a2,g='true pairs',m='new',ops=OPS,m2=None):
    """second minus first: positive = first saves"""
    X=np.array([[cell(o,k,N2,g,a2,m2 or m)-cell(o,k,N1,g,a1,m) for o in ops] for k in (1,2,3,4)])
    tr=X.mean(1); r=s(t(tr))+' tr:'+' '.join(f'{v:+.3f}' for v in tr)+' op:'+' '.join(f'{o[:2]}{v:+.3f}' for o,v in zip(ops,X.mean(0)))
    return r+' | 16cells '+s(t(X.ravel()))+(' | ops '+s(t(X.mean(0))) if len(ops)>1 else '')
g0=('true pairs','found')
print('identical names', max(abs(D[o,k,0,g,'unchanged',b,p][m]-D[o,k,0,g,'unchanged, other name',b,p][m]) for o in OPS for k in (1,2,3,4) for g in g0 for b in range(6) for p in range(4,9) for m in ('8','new','replay','restart')))
# rows without slot must be equal in all arms
bad=0;n0=0;n=0
for o,k,b,p in itertools.product(OPS,(1,2,3,4),range(6),range(4,9)):
    n+=1
    if D[o,k,0,'found','unchanged',b,p]['slots']==0:
        n0+=1; v={D[o,k,N,'found',a,b,p]['new'] for N in AT for a in A}|{D[o,k,0,'found',a,b,p]['new'] for a in ('unchanged','empty','true')}; bad+=len(v)>1
print('found graphs without slot',n0,n,n0/n,'unequal there',bad)
print('per op slot share', {o:np.mean([D[o,k,0,'found','unchanged',b,p]['slots']>0 for k in (1,2,3,4) for b in range(6) for p in range(4,9)]) for o in OPS},'recipients with slot',np.mean([D[o,k,0,'found','unchanged',b,4]['slots']>0 for o in OPS for k in (1,2,3,4) for b in range(6)]))
for g in g0:
    print('==',g,'mean loss new 32 by origins')
    for a in A: print(f'  {a:9}',*[f"{np.mean([cell(o,k,N,g,a) for o in OPS for k in (1,2,3,4)]):.4f}" for N in AT])
    print('  once',{a:round(np.mean([cell(o,k,0,g,a) for o in OPS for k in (1,2,3,4)]),4) for a in ('unchanged','empty','true')})
    for o in OPS:
        print('  ',o,'true',f"{np.mean([cell(o,k,0,g,'true') for k in (1,2,3,4)]):.3f}",*[f"{a}: "+' '.join(f"{np.mean([cell(o,k,N,g,a) for k in (1,2,3,4)]):.3f}" for N in AT) for a in A])
    print('D1 growth loosened 16 over 1',con(16,'loosened',1,'loosened',g))
    for a in ('climbed','again','network'): print('   growth',a,con(16,a,1,a,g))
    for u,v in ((1,2),(2,4),(4,8),(8,16),(1,4),(4,16)): print('   loosened',u,'->',v,con(v,'loosened',u,'loosened',g))
    print('D2 loosened over climbed at 16',con(16,'loosened',16,'climbed',g))
    print('   again over climbed at 16',con(16,'again',16,'climbed',g))
    print('   loosened over again 8',con(8,'loosened',8,'again',g)); print('   loosened over again 16',con(16,'loosened',16,'again',g))
    for N in AT: print('D3 loosened over network at',N,con(N,'loosened',N,'network',g))
    for N in AT: print('   climbed over network at',N,con(N,'climbed',N,'network',g))
    print('   network over climbed @16',con(16,'network',16,'climbed',g))
    print('   true over loosened 16',con(0,'true',16,'loosened',g))
    print('   leave one op out, D1',*['\n     -'+o+' '+con(16,'loosened',1,'loosened',g,ops=[q for q in OPS if q!=o]) for o in OPS])
    print('   leave one op out, D2',*['\n     -'+o+' '+con(16,'loosened',16,'climbed',g,ops=[q for q in OPS if q!=o]) for o in OPS])
print('restart metric D1',con(16,'loosened',1,'loosened',m='restart'),'\nreplay',con(16,'loosened',1,'loosened',m='replay'),'\nat 8',con(16,'loosened',1,'loosened',m='8'))
print('D1 net of... state new vs restart (true pairs, all arms)', s(t([np.mean([cell(o,k,N,'true pairs',a,'restart')-cell(o,k,N,'true pairs',a,'new') for o in OPS for N in AT for a in A]) for k in (1,2,3,4)])))
print('SECONDS stage mean', *[f"\n  {a:9}"+' '.join(f"{np.mean([l['seconds'] for l in L if l['arm']==a and l['origins']==N]):.1f}" for N in AT) for a in A])
c={(l['operation'],l['seed'],l['origins'],l['arm']):l['seconds'] for l in L}
cum=lambda o,k,N,a: sum(c[o,k,n,a] for n in AT if n<=N)
print('cumulative loosened at N vs network at N (stage)', *[f"\n  N={N}: loosened stage {np.mean([c[o,k,N,'loosened'] for o in OPS for k in (1,2,3,4)]):.0f} cum {np.mean([cum(o,k,N,'loosened') for o in OPS for k in (1,2,3,4)]):.0f} network {np.mean([c[o,k,N,'network'] for o in OPS for k in (1,2,3,4)]):.0f} climbed cum {np.mean([cum(o,k,N,'climbed') for o in OPS for k in (1,2,3,4)]):.0f}; network>=loosened stage in {np.mean([c[o,k,N,'network']>=c[o,k,N,'loosened'] for o in OPS for k in (1,2,3,4)]):.2f}" for N in AT])
