"""Exact shared offers, their fresh calibrated profiles, and attainable receiver grades."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations_with_replacement
import gzip
import json
import numpy as np
from intensity.review import intensity_math as m, intensity_grade_read as grade
from intensity.review import secondary_read as sec, secondary_editor_read as edit

check=m.check
NAMES=('transfer','wrong','mislead','oracle','restore','reverse')
RULES=('true','shift','sse')
SLOTS=[tuple(map(tuple,z)) for z in grade.buy.FAMILY]
SLOTS+= [pair for pair in combinations_with_replacement(edit.ATOMS,2) if pair not in SLOTS]


def initialize(x,y,packet):
    """Fit two axes at once. Include the fixed 19 layouts first when unrestricted."""
    check(not packet or (len(packet)==2 and all(type(k) is int and 0<=k<=12 for k in packet)),
          'packet')
    slots=[tuple(edit.ATOMS[k] for k in packet)] if packet else SLOTS
    axes=sum(slots,())
    a,b=(q.reshape(len(slots),2,-1,12) for q in edit.regressors(np.asarray(x),axes))
    target=np.ravel(y)
    if target.mean()<0:
        target=-target
    v=(target-target.mean())[None,None,:,None]/len(target)
    gram=a.swapaxes(-1,-2)@(a*v)+b.swapaxes(-1,-2)@(b*v)
    _,vectors=np.linalg.eigh(gram)
    start=vectors[...,-1].copy()
    for i,(first,second) in enumerate(start):
        if abs(np.sum(first*second))>.8:
            start[i,1]=vectors[i,1,:,-2]
    rng=m.generator(3492+len(x))
    w=np.concatenate((16*start, rng.normal(0,4.5,(2*len(slots),2,12))))
    A,B=(np.concatenate((q,q,q)) for q in (a,b))
    damping=np.full(len(w),.06)
    path=[]
    for _ in range(16):
        pred,jac=grade.buy.evaluate(A,B,w)
        jac-=jac.mean(1,keepdims=True)
        r=edit.centered(pred-target)
        jt=jac.transpose(0,2,1)
        gram=jt@jac
        diag=np.arange(24)
        gram[:,diag,diag]+=10+damping[:,None]*np.trace(gram,axis1=1,axis2=2)[:,None]/24
        delta=np.linalg.solve(gram,jt@r[...,None]).reshape(w.shape)
        step=(w-delta).clip(-10,10)
        new=edit.centered(grade.buy.evaluate(A,B,step,False)-target)
        before=np.square(r).sum(1)
        after=np.square(new).sum(1)
        use=after<before
        w[use]=step[use]
        damping=np.clip(damping*np.where(use,.4,5),.0001,10)
        path.append([int(use.sum()),float(np.minimum(before,after).min())])
    pred=grade.buy.evaluate(A,B,w,False)
    fitted=pred+(target-pred).mean(1,keepdims=True)
    loss=np.square(fitted-target).sum(1)
    index=int(loss.argmin())
    sp=[]
    for op,axis in zip(slots[index%len(slots)],w[index]):
        v=axis*np.linspace(.75,1.25,101)[:,None]
        grids=np.rint(v).clip(-8,8)
        row=int(np.square(grids-v).sum(1).argmin())
        sp.append([*op,grids[row].astype(int).tolist()])
    return dict(index=index,path=path,loss=loss.tolist(),sp=sp)


def descriptor(a,target,b,g):
    err=(a*g+b-target)/160
    rms_by_order=np.square(err).reshape(-1,8).mean(1)
    loss=rms_by_order.mean()
    z=np.array([np.log1p(loss),abs(g),np.sqrt(np.square(a).mean())/640,a.mean()/640,
                abs(b)/240,abs(err).mean(),(abs(err)<=1.).mean(),
                np.std(np.log1p(rms_by_order)),np.log1p(max(rms_by_order)),np.sqrt(loss)])
    z=z.clip(0,8)
    return np.concatenate((z,z*z,z.clip(max=1.)))


def profile(x,y,sp,stats):
    f=m.emissions(sp,x)
    head,other=grade.refit(f,y,stats)
    cols=f.astype(float).reshape(-1,2).T
    v=np.ravel(y)
    def compute(h):
        b,r,s=h
        desc=descriptor(cols[0],v-s*cols[1],b,r)+descriptor(cols[1],v-r*cols[0],b,s)
        err=np.asfortranarray(grade.matrix(f))@h-v
        return desc,float(err@err)
    return compute(head['h']), compute(other)


def scores(left,right,params,n):
    diff=right[0]-left[0]
    scaled=(right[1]-left[1])/(n*160**2)
    return diff,dict(true=float(diff@params['true']),shift=float(diff@params['shift']),sse=scaled)


def compare(log,base,right,params,p1,p2,n,stats):
    leftsp=base['sp']
    rightsp=right['sp']
    expected,alternate=[scores(u,v,params,n) for u,v in zip(p1,p2)]
    diff,vals=expected
    check(log['left']==leftsp and log['right']==rightsp,'programs')
    check(np.array_equal(diff,log['delta']) and p1[0][1]==log['before']
          and p2[0][1]==log['after'] and vals==log['scores'],'acceptance differences')
    equiv=grade.identity(leftsp)==grade.identity(rightsp)
    stats['comparisons']+=1
    stats['equivalent']+=int(equiv)
    stats['identical']+=int(base['raw']==right['raw'])
    for key,number in vals.items():
        b=alternate[1][key]
        gap=abs(number-b)
        stats['max_svd_difference']=max(stats['max_svd_difference'],gap)
        check(gap<1.e-8,'svd scores')
        if 0<abs(number)<1.e-8:
            stats['tiny_nonzero']+=1
            check(equiv,'near tie on different functions')
        if (b<0)!=(number<0):
            stats['svd_flip']+=1
            check(equiv,'unstable comparison')
    return {k:val<0 for k,val in vals.items()}


def verify_initializer(observed,expected):
    check(observed['sp']==expected['sp'] and observed['index']==expected['index'],'initial choice')
    check(np.array_equal(observed['path'],expected['path'])
          and np.array_equal(observed['loss'],expected['loss']),'initial losses')


def setup(root,store):
    def data(label):
        return json.loads(gzip.decompress((root/(label+'.json.gz')).read_bytes()))
    params={}
    for p,v in zip(data('practice'),data('returns'),strict=True):
        g=p['g']
        w=edit.checkpoint(store,g)
        check(v['g']==g and v['orders']==0 and p['snapshots']['1000']['true']==edit.digest(*w),'weights')
        z={k:np.asarray(v['fit'][k],float) for k in ('true','shift')}
        check(all(u.shape==(30,) and np.isfinite(u).all() for u in z.values()),'veto')
        params[g]=(w,z)
    check(list(params)==list(range(sec.BASE,sec.BASE+8)),'groups')
    return params


def packets(t,source):
    g,k=t['g']-100,t['k']
    other='Window' if k=='Motion' else 'Motion'
    donor=source[g,k]
    opposite=source[g,other]
    msg=sec.encode(donor['sp'])
    return dict(transfer=msg,delete=[],restore=msg,reverse=msg[::-1],
                wrong=sec.twist(msg),mislead=sec.encode(opposite['sp']),
                oracle=sec.encode(sec.device(t['g'],k)[0])),donor,opposite


def binding(t,old,z,source,theta,stats):
    channels,donor,opposite=packets(t,source)
    check(z['donor']==old['donor']==donor['sha'] and
          z['discovery']==old['discovery']==donor['cost'] and
          z['opposite']==old['opposite']==opposite['sha'] and
          z['encoding']==old['encoding'],'same sender')
    check(set(channels)==set(z['arms'])==set(z['logs']),'binding roster')
    check(set(channels)-{'reverse'}==set(old['logs']),'shared channels')
    profiles={}
    seen={}
    for label,packet in channels.items():
        v=z['logs'][label]
        arm=z['arms'][label]
        if label!='reverse':
            check(old['logs'][label]['message']==packet,'original payload')
        check(v['message']==packet,'payload')
        check(arm['fit']==m.bill(z['load'],z['encoding'],v['fit']),'initial charge')
        stats['offers']+=1
        check(arm['cost']==m.bill(arm['fit'],arm['compile']),'bind fee')
        stats['initial_directions']+=3 if packet else 273
        key=tuple(packet)
        if key in seen:
            before=seen[key]
            check(v['trace']==z['logs'][before]['trace'] and
                  arm['raw']==z['arms'][before]['raw'] and arm['sp']==z['arms'][before]['sp'],
                  'identical packet')
            profiles[label]=profiles[before]
            continue
        seen[key]=label
        ini=initialize(t['x'],t['y'],packet)
        verify_initializer(v['trace']['ini'],ini)
        stats['independent_initial_directions']+=len(ini['loss'])
        sec.solve(t['x'],t['y'],theta,v['trace']['solve'],arm,packet,ini['sp'],stats)
        profiles[label]=profile(t['x'],t['y'],arm['sp'],stats)
    return profiles


def replay_exposure(b,gb,stats):
    # A retrospective three-outcome bound. Price all three recorded
    # releases plus calibration, even when two choices coincide.
    charges=[m.bill(b['arms'][n]['cost'],gb['arms'][n]['12']['fee'])
             for n in ('delete','transfer','reverse')]
    bill=m.bill(*charges)
    stats['three_exceeds']+=int(not m.fee(bill))
    for k in ('cpu','kib'):
        stats['three_max_'+k]=max(stats['three_max_'+k],bill[k])
    local=b['arms']['delete']
    for label in NAMES:
        if grade.identity(local['sp'])==grade.identity(b['arms'][label]['sp']):
            check(gb['arms']['delete']['12']['mask']==gb['arms'][label]['12']['mask'],
                  'equivalent pair mask')


def acceptance(t,b,a,profiles,params,stats):
    check(a['discovery']==b['discovery'] and a['donor']==b['donor'],'payer')
    check(set(a['arms'])=={k+'-'+r for k in NAMES for r in RULES} and
          set(a['logs'])==set(NAMES),'acceptance roster')
    local=b['arms']['delete']
    picked={}
    for k in NAMES:
        log=a['logs'][k]
        right=b['arms'][k]
        check(log['prefix']==t['sha'] and log['load']==a['logs']['transfer']['load'],'evidence')
        choices=compare(log['details'],local,right,params,profiles['delete'],profiles[k],
                        np.size(t['y']),stats)
        charge=m.bill(local['cost'],right['cost'],log['choice'],log['load'])
        for method,take in choices.items():
            name=k+'-'+method
            release=a['arms'][name]
            src=k if take else 'delete'
            check(release['fit']==charge,'selection fee')
            check(all(b['arms'][src][q]==release[q] for q in
                      ('sp','sha','raw','cells','nodes','work')),'reuse')
            picked[name]=src
    check(a['logs']['transfer']['details']==a['logs']['restore']['details'],'restore choice')
    return picked


def grade_all(t,sets,stats):
    goal=m.goals(t['g'])
    truth=m.expected(*sec.device(t['g'],t['k']),goal)
    memo={}
    out=[]
    for fit,batch,subset in sets:
        check(batch['sha']==fit['sha']==t['sha'] and batch['goal']==m.sha(goal.astype('<i4').tobytes())
              and batch['gold']==m.sha(truth.astype('<f8').tobytes()),'grade join')
        check(set(batch['arms'])==set(fit['arms']),'coverage')
        m.fee(batch['cost'])
        scores={}
        for k,v in fit['arms'].items():
            if subset and k not in subset:
                continue
            check(v['cost']==m.bill(v['fit'],v['compile']),'compile')
            check(set(batch['arms'][k])=={'12'},'twelve orders')
            m.validate(v)
            if v['raw'] not in memo:
                memo[v['raw']]=m.replay(v,t['x'],goal)
                stats['machines']+=1
            row=batch['arms'][k]['12']
            gain=grade.quality(t,v,row,12,*memo[v['raw']],truth,stats)
            scores[k]=int(gain*2048)
        out.append(scores)
    return out


def results(rows):
    out={}
    for k in m.LAW:
        entries=rows[k]
        fixed={key:np.array([z[0][key] for z in entries]) for key in entries[0][0]}
        base=fixed['delete']
        transfer=fixed['transfer']
        check(all(t.shape==(8,) for t in fixed.values()),'case totals')
        for n in NAMES:
            fixed['best-'+n]=np.maximum(base,fixed[n])
        fixed['best-two-orders']=np.maximum(fixed['best-transfer'],fixed['reverse'])
        def wins(h):
            d=h-base
            return [int(h.sum()),int((h>=.9*2048).sum()),int((d>0).sum()),
                    int((d==0).sum()),int((d<0).sum()),int((d<-.02*2048).sum())]
        methods={n:wins(v) for n,v in sorted(fixed.items()) if 'restore' not in n}
        decisions={}
        for n in NAMES:
            if n=='restore':
                continue
            diff=fixed[n]-base
            decisions[n]={}
            for method in RULES:
                key=n+'-'+method
                pick=np.array([labels[key]!='delete' for _,labels in entries])
                check(np.array_equal(fixed[key],np.where(pick,fixed[n],base)),'downstream')
                decisions[n][method]=[int(pick.sum()),int((pick&(diff>0)).sum()),
                                      int((pick&(diff<0)).sum()),int((~pick&(diff>0)).sum()),
                                      int((fixed['best-'+n]-fixed[key]).sum())]
        out[k]=dict(total=methods,actions=decisions)
        if k in m.LAW[-2:]:
            out[k]['pairs']=[[int(fixed[n][i]) for n in
                ('delete','transfer','transfer-true','transfer-shift','transfer-sse','reverse','refined')]
                for i in range(len(entries))]
    return out


def run(root,store):
    weights=setup(root,store)
    source={(q['g'],q['k']):q['arms']['live'] for q in m.load(root,'learn-design')}
    for donor in source.values():
        m.validate(donor)
    rows=[m.load(root,name,sec.REMOTE) for name in
          ('buy-recipient','recipient','bind','accept','grade-recipient','grade-bind','grade-accept')]
    stats=Counter()
    validation=Counter()
    cases=defaultdict(list)
    for t,old,b,a,go,gb,ga in zip(*rows,strict=True):
        try:
            sec.tape('recipient',t)
            check(old['sha']==b['sha']==a['sha']==t['sha'],'prefix')
            w,z=weights[t['g']-100]
            profiles=binding(t,old,b,source,w,stats)
            choice=acceptance(t,b,a,profiles,z,stats)
            seq,forced,selected=grade_all(t,[(old,go,{'transfer','delete','refined','consensus'}),
                                             (b,gb,None),(a,ga,None)],validation)
            replay_exposure(b,gb,validation)
            for key,src in choice.items():
                left=ga['arms'][key]['12']
                right=gb['arms'][src]['12']
                check(all(left[f]==right[f] for f in left if f not in ('execution','fee','ok','q')),
                      'same result')
            joined=dict(forced,**selected,previous=seq['transfer'],previous_delete=seq['delete'],
                        refined=seq['refined'],consensus=seq['consensus'])
            cases[t['k']].append((joined,choice))
            stats['orders']+=len(t['x'])
            stats['moves']+=t['bill']['moves']
        except Exception as exc:
            raise ValueError((t['g'],t['k'])) from exc
    return dict(search=stats,quality=validation,outcomes=results(cases))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--store',type=Path)
    args=parser.parse_args()
    path=args.store or args.root.parent/'work/.cache/intensity/practice'
    print(m.canonical(run(args.root,path)).decode())
