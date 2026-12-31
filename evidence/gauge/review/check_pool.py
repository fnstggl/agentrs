"""Outer-product summation of finite graph hypotheses for Gauge."""
import math
import numpy as np
if __package__:
    from . import monitor_math as a
else:
    import monitor_math as a

N=4**8


def match(x,y,why):
    if isinstance(x,dict):
        a.check(x.keys()==y.keys(),('keys',why))
        for key in x:
            match(x[key],y[key],key)
    elif isinstance(x,(tuple,list)) and any(isinstance(v,dict) for v in x):
        for u,v in zip(x,y,strict=True):
            match(u,v,why)
    elif isinstance(x,(tuple,list,np.ndarray)):
        a.check(np.allclose(x,y,rtol=3e-12,atol=1e-14),why)
    elif isinstance(x,float):
        a.check(math.isclose(float(y),x,rel_tol=3e-12,abs_tol=(2.e-12 if why=='entropy' else 1.e-14)),(why,x,y))
    else:
        a.check(x==y,(why,x,y))


def factors(x,y,i,integer=False):
    # Each conditional likelihood component depends on only one gain. In
    # memoryless this remains true per individual reading on arbitrary words.
    words=np.asarray(x)
    col=words//4
    if i:
        lo=col.min(1)
        a.check(np.all((col==8)|(col==lo[:,None])),'multiple connectors')
        col=np.broadcast_to(lo[:,None],col.shape)
    vals=[]
    for g in a.G:
        matrix=a.specification(a.design(i,[g]*8))
        vals.append(a.trace(matrix,x))
    z=np.array(vals)[...,None]
    A,B=np.array(a.H).T
    p=A+B*z
    lr=np.where(np.asarray(y)[...,None],p,1600-p)
    lr=lr.astype(object) if integer else lr/800
    # Include all-anchor tokens once with connector zero.
    col=np.where(col==8,0,col)
    return np.stack([np.prod(lr[:,col==j,:],axis=1) for j in range(8)])


def products(f):
    r=np.ones((1,6))
    for u in f:
        r=(r[:,None,:]*u[None,:,:]).reshape(-1,6)
    return r


def code(v):
    return sum(a.G.index(g)*4**(7-i) for i,g in enumerate(v['gains']))


def as_spec(i,c):
    return a.design(i,[a.G[j] for j in np.unravel_index(c,(4,)*8)])


def accepted_top(i,v,probs,counts):
    point=code(v)
    a.check(as_spec(i,point)==v,'declared maximum')
    best=probs.max()
    a.check(abs(probs[point]/best-1)<1.e-12,'maximum mass')
    if int(probs.argmax())!=point:
        counts['top_order_near_tie']+=1
    return v



def tie_check(x,y,i,row,prob,gm,counts):
    # Reconsider close maxima with integer likelihood products.
    indices=np.flatnonzero(prob>prob.max()*(1-1.e-12))
    top=gm>gm.max(1)[:,None]*(1-1.e-12)
    if len(indices)==1 and int(top.sum())==8:
        return
    f=factors(x,y,i,integer=True)
    def rank(codepoint):
        p=np.ones(6,dtype=object)
        for h,c in enumerate(np.unravel_index(codepoint,(4,)*8)):
            p*=f[h,c]
        return sum(p)*(1+int(i==0 and codepoint==N-1)*2*N)
    if len(indices)>1:
        values=[rank(int(c)) for c in indices]
        counts['graph_multiple_exact_maxima']+=int(values.count(max(values))>1)
        a.check(rank(code(row['best']))==max(values),'graph order under exact likelihood')
        if code(row['best'])!=indices[values.index(max(values))]:
            counts['nonfirst_exact_graph_tie']+=1
    # The memoryless merger adds 2N times the all-positive graph
    # relative to the unit mass of the random-wiring prior.
    for j,mask in enumerate(top):
        if mask.sum()<=1:
            continue
        core=np.prod(f.sum(axis=1)[np.arange(8)!=j],axis=0)
        points=f[j]@core
        if i==0:
            points[3]+=2*N*sum(f[:,3].prod(axis=0))
        counts['gain_multiple_exact_maxima']+=int(list(points).count(max(points))>1)
        a.check(points[a.G.index(row['modal'][j])]==max(points),'coordinate order under exact likelihood')
        if a.G.index(row['modal'][j])!=list(points).index(max(points)):
            counts['nonfirst_exact_gain_tie']+=1


def sector(x,y,i,row,counts):
    table=products(factors(x,y,i))
    weight=np.ones(N)
    if i==0:
        weight*=2
        weight[-1]+=4*N
    raw=table.sum(axis=1)
    m=raw*weight
    total=float(m.sum())
    prob=m/total
    g=prob.reshape((4,)*8)
    gm=np.stack([g.sum(axis=tuple(j for j in range(8) if j!=h)) for h in range(8)])
    mean=gm@np.asarray(a.G)
    rounded=np.copysign(np.floor(.5+abs(mean)),mean).astype(int)
    modes=gm.argmax(1)
    for j,c in enumerate(row['modal']):
        a.check(gm[j,a.G.index(c)]>=gm[j,modes[j]]-1e-13,'modal')
        if a.G[modes[j]]!=c:
            counts['modal_order_near_tie']+=1
    tie_check(x,y,i,row,prob,gm,counts)
    point=accepted_top(i,row['best'],prob,counts)
    detail=dict(mode=a.S[i][0],r=a.S[i][1],mean=mean,rounded=rounded,modal=row['modal'],
                gain_probability=gm,calibration=weight@table/total,
                best=point,best_given_sector=float(prob.max()))
    match(detail,{k:v for k,v in row.items() if k!='probability'},'conditional')
    joint=('Rewire','Filter','Filter','Flux','Flux')[i]
    options=[(float(raw.max()*(2 if i==0 else 1)),joint,i,int(raw.argmax()))]
    if not i:
        for j in (0,1):
            options.append((4*N*float(table[-1,j::2].sum()),a.L[j],i,N-1))
    return dict(summary=detail,total=total,peak=m.max(),options=options,raw=raw,
                rewire=float(2*raw.sum()),logsum=float(m@np.log(m)),second=float(m@m))


def raw_numerators(v,x,y):
    z=a.trace(a.specification(v),x)
    out=[]
    for A,B in a.H:
        prob=A+B*z
        out.append(math.prod(np.where(y,prob,1600-prob).ravel().tolist()))
    return out


def winner_checks(x,y,p):
    # Validate claimed probabilities of every sector maximum, also where
    # full enumeration is outside the independent reader's scope.
    norm=p['log_evidence']+math.log(60*N)+len(x)*8*math.log(1600)
    for i,row in enumerate(p['conditional']):
        v=row['best']
        a.check(a.S[i]==(v['mode'],v['r']) and set(v['gains'])<=set(a.G),'sector')
        factor=1 if i else 2+int(v['gains']==[4]*8)*4*N
        val=math.log(sum(raw_numerators(v,x,y))*factor)
        a.check(abs(val-norm-math.log(row['probability'])-math.log(row['best_given_sector']))<3e-12,
                'conditional mass by raw numerator')
        gm=np.asarray(row['gain_probability'])
        a.check(np.allclose(gm.sum(axis=1),1,rtol=0,atol=3e-13),'coordinate sum')
        a.check(np.allclose(gm@np.asarray(a.G),row['mean'],rtol=0,atol=3e-13),'projection')
        vmean=np.array(row['mean'])
        rounded=np.copysign(np.floor(.5+abs(vmean)),vmean).astype(int)
        a.check(rounded.tolist()==row['rounded'] and
                [a.G[u] for u in gm.argmax(axis=1)]==row['modal'],'coordinate summaries')
    j=p['joint']
    chosen=j['spec']
    terms=raw_numerators(chosen,x,y)
    if j['family'] in a.L[:2]:
        a.check(chosen==a.design(0,[4]*8),'joint alias')
        numerator=4*N*sum(terms[a.L.index(j['family'])::2])
    else:
        family=('Rewire','Filter','Filter','Flux','Flux')[a.S.index((chosen['mode'],chosen['r']))]
        a.check(j['family']==family,'winning sector')
        numerator=sum(terms)*(2 if family=='Rewire' else 1)
    a.check(abs(math.log(numerator)-norm-math.log(j['probability']))<3e-12,'joint raw numerator')


def verify(x,y,p,counts,all_sectors=True):
    n=len(x)
    a.check(p['work']==dict(words=n,states=65,gains=N,graphs=N*5,family_points=N*5+2,
        calibration_products=N*30,latent_ticks=N*40*n,factor_products=N*240*n,
        transition_entries=5200,calibration_entries=3900,truncated=False),'pool counts')
    rows=p['conditional']
    a.check(len(rows)==5,'sector count')
    winner_checks(x,y,p)
    s=int(np.argmax([r['probability'] for r in rows]))
    best=int(np.argmax([r['probability']*r['best_given_sector'] for r in rows]))
    a.check(p['sector']==s and p['best']==rows[best]['best'] and
            p['marginal']==a.design(s,rows[s]['rounded']) and
            p['modal']==a.design(s,rows[s]['modal']) and
            p['memoryless']==rows[0]['best'],'reported policy')
    got=[sector(x,y,i,row,counts) for i,row in enumerate(rows) if i==0 or all_sectors]
    counts['graph_sectors']+=len(got)
    counts['graphs']+=len(got)*N
    counts['factorized_prefixes' if all_sectors else 'memoryless_prefixes']+=1
    if not all_sectors:
        return
    full=math.fsum(d['total'] for d in got)
    probs=np.array([d['total']/full for d in got])
    match(probs,[r['probability'] for r in rows],'sector probabilities')
    cals=np.array([d['summary']['calibration'] for d in got])
    match(probs@cals,p['calibration'],'calibration marginal')
    f=got[0]['options']
    match(dict(Keep=float(f[1][0]/full),Invert=float(f[2][0]/full),
          Rewire=float(got[0]['rewire']/full),Filter=float(probs[1]+probs[2]),
          Flux=float(probs[3]+probs[4])),p['family_mass'],'family masses')
    match(dict(memoryless=float(probs[0]),current=float(probs[1]+probs[2]),
               flux=float(probs[3]+probs[4])),p['mass'],'mode weights')
    match(float(max(d['peak'] for d in got)/full),p['map_probability'],'MAP probability')
    match(math.log(full/(60*N))-8*n*math.log(2),p['log_evidence'],'evidence')
    match(float(full**2/sum(d['second'] for d in got)),p['effective_graphs'],'ESS')
    match(math.log(full)-sum(d['logsum'] for d in got)/full,p['entropy_nats'],'entropy')
    # Joint family/graph maximum splits off Keep and Invert before ranking.
    j=p['joint']
    spec=j['spec']
    idx=a.S.index((spec['mode'],spec['r']))
    bestval=max(m for d in got for m,_,_,_ in d['options'])
    key=next(q for q in got[idx]['options'] if q[1]==j['family'])
    if j['family'] in a.L[:2]:
        a.check(spec==a.design(0,[4]*8),'fixed family')
    else:
        accepted_top(idx,spec,got[idx]['raw'],counts)
    a.check(abs(key[0]/bestval-1)<1.e-12,'joint maximum')
    match(float(bestval/full),j['probability'],'joint mass')
