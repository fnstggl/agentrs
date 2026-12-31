"""Independent retained choices, history at lock and scored outputs."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import calendar_read as m
else:
    import calendar_read as m
check=m.check
CAPS=('16','frozen','cold')
BUYERS=(*m.FIXED,'committee','challenge')
PAIRS=tuple('search-'+b for b in m.FIXED)
DRAWS=('random','short','long','local')


def folded(v):
    flat=[j for edge in v for j in edge]
    first=sorted(set(flat),key=flat.index)
    return [[first.index(i) for i in edge] for edge in v]


def loss(z,y):
    a,b,d=m.rational(z,y)
    diff=sum(((a+b*u)/d-v)**2 for u,v in zip(z,y,strict=True))
    return diff+(b/d-(1 if y[0]>=0 else -1))**2


def controls(x,y):
    return [loss([m.total(w,'Lane' if i>=0 else 'Serial',m.NORMAL,max(0,i)) for w in x],y)
            for i in range(-1,5)]


def bill(c,n,batch=32,steps=8192,passes=3):
    check(c['starts']==batch and c['seed']==911239+n and
          c['proposals']==batch*steps,'random budget')
    check(0<=c['moves']<=c['proposals']-c['inert'] and c['inert']>=0,'exchanges')
    check(c['local']%1320==0 and batch<=c['local']//1320<=batch*passes and
          0<=c['improvements']<=c['local']//1320<=batch+c['improvements'],'sweep')
    check(c['fits']==batch+c['proposals']-c['inert']+c['local'] and
          batch*n<=c['blocks']<=n*c['fits'],'trial costs')


def choices(x,y,f):
    s=f['bill']
    costs=controls(x,y)
    check(max(abs(a-b) for a,b in zip(costs,s['controls'],strict=True))<1e-7,'static loss')
    orig='Serial' if y[0]>=0 else 'Invert'
    j=int(np.argmin(costs))
    out=dict(base=(orig,m.NORMAL,0,costs[0]),
             static=('Lane' if j else orig,m.NORMAL,max(0,j-1),costs[j]))
    for kind in m.LAWS[3:]:
        u=s[kind]
        bill(u,len(x))
        prev=float('inf')
        for tag,offer in zip(DRAWS,u['retain'],strict=True):
            v=offer['v']
            value=offer['loss']
            check(m.valid(v) and v==folded(v) and 1<=offer['unique']<=32 and
                  0<=offer['index']<32 and value<=prev+1e-7,'offer')
            raw=[m.total(w,kind,v) for w in x]
            check(abs(loss(raw,y)-value)<1e-7,'measured ranking')
            if tag not in out or value<out[tag][-1]:
                out[tag]=(kind,v,0,value)
            prev=value
    out['protected']=out['static'] if costs[j]<=.03*len(x) else out['local']
    check(set(out)==set(f['models']),'arms')
    for name,(k,v,h,c) in out.items():
        p=f['models'][name]
        check((p['kind'],p['v'],p['bit'])==(k,v,h) and abs(c-p['loss'])<1e-7,'choice')


def conflicts(v):
    return {(i,j) for i in range(24) for j in range(i) if set(v[i])&set(v[j])}


def distance(a,b):
    return len(conflicts(a)^conflicts(b))


def case(row,f,g,buyer,arm):
    x,y=m.evidence(row,buyer)
    s=m.world(row['g'],row['k'])
    w=m.goals(row['g'])
    target=m.price(s,m.counts(s,w))
    allowed=m.allowed(row['cost'])
    m.allowed(g['cost'],float('inf'))
    names=tuple(f['caps']['16']['models'])
    check(set(f['caps'])=={'16','32'} and set(g['caps'])==set(CAPS) and
          all(set(d)==set(names) for d in g['caps'].values()) and
          set(f['caps']['32']['models'])==set(names),'membership')
    out={name:{} for name in names}
    sizes=[]
    errors=[]
    for n in (16,32):
        part=f['caps'][str(n)]
        ok=m.allowed(part['cost']) and allowed
        check(part['sha']==m.sha([x[:n],y[:n]]),'paid digest')
        if arm=='search':
            choices(x[:n],y[:n],part)
        if arm=='challenge':
            check(names==('challenge',),'challenge arm')
        for name in names:
            spec=part['models'][name]
            raw,c=m.terminal(spec,x+w)
            sizes.append(c)
            for label in CAPS[:2] if n==16 else CAPS[2:]:
                rec=g['caps'][label][name]
                prefix=16 if label=='16' else 32
                errors.append(m.assess(rec,spec['sha'],raw,y[:prefix],target))
                check(rec['eligible'] is ok and rec['credit']==(rec['hits'] if ok else 0),
                      'resource credit')
                truth=s['kind']==spec['kind']
                pairs=distance(s['v'],spec['v']) if s['kind'] in m.LAWS[3:] else 0
                same=folded(spec['v'])==folded(s['v']) and truth and s['kind'] in m.LAWS[3:]
                out[name][label]=(rec['credit'],rec['absolute'],int(ok),int(truth),pairs,int(same))
    return out,sizes,errors


def summary(group):
    a=np.array([[line[z] for z in CAPS] for line in group])
    h,e,ok,law,distance,directed=[a[:,:,j] for j in range(6)]
    first=np.where(h[:,0,None]>=104,16,np.where(h[:,1:]>=104,32,0))
    return dict(hits=h.sum(0).astype(int).tolist(),minimum=h.min(0).astype(int).tolist(),
            mean_error=(e.sum(0)/1024).tolist(),over=int(np.sum(1-ok)),
            solved=(h>=104).sum(0).tolist(),censored=(first==0).sum(0).tolist(),
            capped=np.where(first,first,32).mean(0).tolist(),first=m.sha(first.tolist()),
            right=law.sum(0).astype(int).tolist(),incidence=directed.sum(0).astype(int).tolist(),conflict_errors=distance.sum(0).astype(int).tolist(),
            right_and_conflict_equal=((law==1)&(distance==0)).sum(0).tolist(),
            groups=m.sha(h.astype(int).tolist()))


def read(folder,pair):
    arm,buyer=pair.split('-',1)
    rows,fits,grades=[m.archive(folder,b,buyer) for b in ('tapes',arm,'grade-'+arm)]
    names=tuple(fits[0]['caps']['16']['models'])
    groups={name:{k:[] for k in m.LAWS} for name in names}
    prices=Counter()
    graph=Counter()
    errors=[]
    for row,f,g in zip(rows,fits,grades,strict=True):
        a,sizes,e=case(row,f,g,buyer,arm)
        check(set(a)==set(names),'methods')
        errors.extend(e)
        for name,output in a.items():
            groups[name][row['k']].append(output)
        for c in sizes:
            for key,val in c.items():
                graph[key]=max(graph[key],val)
        if arm=='search':
            for z in f['caps'].values():
                for k in m.LAWS[3:]:
                    prices.update({a:b for a,b in z['bill'][k].items() if type(b) is int and a!='seed'})
    a=np.array(errors)
    return dict(archives=list(map(m.sha,(rows,fits,grades))),caps=CAPS,suites=len(fits)*2,
          exports=len(fits)*len(names)*2,forecasts=len(a)*128,max_head=float(a[:,0].max()),
          max_pred=float(a[:,1].max()),boundary=float(a[:,2].min()),graph=graph,
          fit=m.timing([p for f in fits for p in f['caps'].values()]),grade=m.timing(grades),
          measured=prices,summary={name:{k:summary(v) for k,v in d.items()} for name,d in groups.items()})


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('makespan')
    print(m.canonical({p:read(root,p) for p in sys.argv[2:] or PAIRS}).decode())
