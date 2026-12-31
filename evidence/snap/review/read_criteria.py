"""Check score, starts, endpoint choice and memory on Snap revisions."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_active import decode,predictions
    from .read_advantage import snapshots,forecast
    from .read_focus import automaton
    from .read_proposals import BUYERS
    from .read_trajectory import paths
    from .read_world import HERE,FIRST,archive,fields,fit,goals,require,sha,signal,world
else:
    from read_active import decode,predictions
    from read_advantage import snapshots,forecast
    from read_focus import automaton
    from read_proposals import BUYERS
    from read_trajectory import paths
    from read_world import HERE,FIRST,archive,fields,fit,goals,require,sha,signal,world

TRAIN={'untrained':0,'paired-100':100,'paired-1000':1000,
       'paired':10000,'value':10000,'shuffle':10000}
PROJECT=('protected','free','value','vote','shuffle','identity')


def stateful(s):
    if not s[1]:
        return False
    edges,labels=automaton(s)
    layer={0}
    while True:
        add=set()
        for j in layer:
            if not np.array_equal(labels[j],labels[0]):
                return True
            add.update(edges[j].tolist())
        if add<=layer:
            return False
        layer|=add


def unpack(row):
    if row[0]:
        return decode(row)
    s=[0,row[1],list(map(list,zip(row[2:10],row[10:],strict=True)))]
    fields(s)
    return s


def nominee(bank,anchor,rank,free):
    eligible=[i for i,v in enumerate(bank)if free or np.array_equal(v[:2],bank[anchor,:2])]
    order=sorted(eligible,key=lambda i:-rank[i])
    return order[0],[i for i in order if not bank[i,0]][:4]


def winner(w,bank,z,score):
    utility=(2.*z-1.)@score/768
    require(utility.tolist()==w['utilities'])
    i=int(np.argmax(utility))
    require(w['winner']==i)
    return i


def geometry(x,y,bank,indices,free,trace,score,stats):
    a=np.asarray(trace['rows'],dtype='i4')
    trials=trace['payoff']
    count=len(a)
    require(0<count<=68 and a.shape==(count,21) and len(trials)==count)
    positions=np.random.default_rng(93811).integers(256,size=(4,2,7,16),dtype='i4')
    require(trace['menu']==sha(positions.tobytes()))
    models=a[:,3:]
    require(np.all(models[:,0]==0)and np.all(models[:,1]>=0)and np.all(models[:,1]<=16))
    require(np.all((models[:,10:]==1)|(models[:,10:]==0)))
    require(np.all(np.diff(models[:,2:10],axis=1)>0)and np.all(models[:,2]==0))
    require(np.all(models[:,9]<256)and np.all(models[:,10]==0))
    flips=(np.count_nonzero(predictions(models,x)!=y,axis=(1,2))>2*len(x)).astype('u1')
    f=predictions(models,paths()).reshape(count,768)^flips[:,None]
    realized=(2.*f-1.)@score
    require(np.max(np.abs(realized-trials))<1.e-8,'trace utilities')
    u=trace['attempts']
    rounds=u//287
    require(u==287*rounds and len(indices)<=rounds<=2*len(indices))
    require(0<=trace['rejected']<=u and trace['credit']==17*rounds*free)
    p=u-trace['rejected']+len(indices)+16*rounds*free
    require(trace['profiles']==p and trace['colors']==128*p)
    require(trace['ticks']==(p+count)*(768+4*len(x)))
    require(np.all(np.diff(a[:,0])>=0))
    terminal=None
    peak=-1.e100
    for j,start in enumerate(indices):
        which=np.flatnonzero(a[:,0]==j)
        require(len(which)>0)
        first=which[0]
        require(a[first,1:3].tolist()==[-1,0])
        require(np.array_equal(models[first,:10],bank[start,:10]))
        require(all(trials[k]>trials[k-1]+1.e-10 for k in which[1:]))
        if not free:
            require(np.all(models[which,1]==bank[start,1]))
        if trials[which[-1]]>peak+1.e-10:
            peak=trials[which[-1]]
            terminal=models[which[-1]]
    require(np.max(a[:,0])==len(indices)-1)
    stats['traces']+=1
    stats['trace_rows']+=count
    stats['logged_profiles']+=p
    return unpack(terminal.tolist()),max(trials)/768


def project(x,y,w,bank,z,anchor,score,name,stats):
    free=name=='free'
    require(w['method']==name and w['estimate']==sha(score.tobytes()))
    rank=(2.*z-1.)@score/768
    first,indices=nominee(bank,anchor,rank,free)
    s=decode(bank[first].tolist())
    require(w['rank']==rank.tolist()and w['starts']==indices)
    require(w['base']==s and w['anchor']==decode(bank[anchor].tolist()))
    before=float(rank[first])
    require(before==w['before'])
    trace=w['trace']
    require(bool(indices)==bool(trace))
    opt=before
    if indices:
        r,v=geometry(x,y,bank,indices,free,trace,score,stats)
        if v>before+1.e-10:
            opt,s=v,r
    require(opt==w['after'])
    require(free or s[:2]==w['anchor'][:2])
    require(w['novel']==(s not in [unpack(v)for v in bank.tolist()]))
    return s


def impacts(group,s,ref,paid,score,anchor_hits,field,truth):
    group['cases']+=1
    group['hits']+=score['hits']
    group['better']+=int(score['hits']>anchor_hits)
    group['worse']+=int(score['hits']<anchor_hits)
    group['anchor_credit']+=int(ref[1]>0)
    group['positive_credit']+=int(s[1]>0)
    group['lost_credit']+=int(s[1]==0 and ref[1]>0)
    group['added_credit']+=int(s[1]>0 and ref[1]==0)
    group['stateful']+=int(stateful(s))
    if s[1]:
        q=[s[0],0,s[2]]
        head=fit(signal(q,paid[0])[0],paid[1])
        raw=signal(q,field)[0].ravel()
        group['cut_refit_changed_head']+=int(head!=score['head'])
        group['cut_fixed_hit_delta']+=int(np.count_nonzero((raw^score['head'])==truth))-score['hits']
        group['cut_refit_hit_delta']+=int(np.count_nonzero((raw^head)==truth))-score['hits']


def check(root,folder,cache,original):
    rows=json.loads(gzip.decompress(cache.read_bytes()))
    require(sha(rows)==json.loads(original.read_bytes())['sha']and len(rows)==400)
    stats=Counter()
    digests=[]
    report=defaultdict(Counter)
    for b in BUYERS:
        files=[archive(root,z+'-'+b)for z in
            ('buy','base','reach','choose','grade-choose','project','grade-project')]
        for t,base,reach,c,v,p,r in zip(*files,strict=True):
            require(all(t['sha']==obj['sha']for obj in (c,v,p,r,base,reach)))
            g,k=t['g'],t['k']
            h=g-FIRST
            weights=snapshots(root,folder,h)
            field=np.vstack(goals(g))
            truth=None
            for n,suffix in ((16,''),(32,'-cold')):
                x,y=t['x'][:n],t['y'][:n]
                row=rows[stats['fits']]
                require(row[:5]==[b,g,k,n,sha([x,y])])
                bank=np.asarray(row[-1],dtype='<i4')
                arm=base['arms']['consensus'+suffix]
                q=arm['work']
                cert=reach['checks']['consensus'+suffix]
                anchor=cert['selected']
                require(decode(bank[anchor].tolist())==arm['s'])
                hits=int(cert['actual']*3072)
                z,scores,common=forecast(x,y,bank,cert,weights)
                common.update(ix=q['candidates'],flip=cert['direction'],h=h,ticks=q['ticks']+q['forecasts'])
                for key in ('sites','accepted','chains','count','dividers','style','seed','stop',
                            'force','cases','errors','proposals'):
                    common[key]=q[key]
                stats['fits']+=1
                stats['utilities']+=len(z)*(len(TRAIN)+1+len(PROJECT))
                for stage,obs,judged,roles,audit in (
                        ('choose',c,v,(*TRAIN,'identity'),'paired'),
                        ('project',p,r,PROJECT,'protected')):
                    require(obs['audit']==audit)
                    require(set(obs['arms'])=={m+e for m in roles for e in ('','-cold')})
                    for method in roles:
                        label=method+suffix
                        name=audit if method=='identity'else method
                        model='paired' if name in ('protected','free')else name
                        candidate=obs['arms'][label]
                        w=candidate['work']
                        require(all(w[q]==v for q,v in common.items()),'common data')
                        require(w['model']==('ordinary' if model=='vote' else sha(weights[model].tobytes())))
                        score=scores[model]
                        if stage=='choose':
                            require(w['suggestions']==sha(score.tobytes())and w['score']==name and w['n']==TRAIN[name])
                            selected=winner(w,bank,z,score)
                            spec=decode(bank[selected].tolist())
                            if name=='untrained':
                                require(spec==q['minimum'])
                            grade=judged['arms'][label][str(n)]
                            require(grade['hits']/3072==cert['held'][selected])
                            require(grade['head']==cert['direction'][selected])
                        else:
                            spec=project(x,y,w,bank,z,anchor,score,name,stats)
                            stats['novel']+=int(w['novel'])
                            if method=='free':
                                require(w['base']==c['arms']['paired'+suffix]['s'])
                        require(candidate['s']==spec and candidate['prefix']==row[4])
                        stats[stage]+=1
                        digests.append([row[:5],stage,label,sha(w),spec,candidate['sha']])
                        if k in ('Nearest','Capture') and method!='identity':
                            gr=judged['arms'][label][str(n)]
                            if truth is None:
                                s0,r0=world(g,k)
                                truth=(signal(s0,field)[0]^r0).ravel()
                            impacts(report[f'{k} {stage} {method} {n}'],spec,arm['s'],(x,y),
                                    gr,hits,field,truth)
                            if stage=='project':
                                report[f'{k} {stage} {method} {n}']['novel']+=int(w['novel'])
    require(stats['fits']==400 and stats['choose']==2800 and stats['project']==2400)
    return dict(stats=stats,digest=sha(digests),changed=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--receipt',type=Path,default=Path(__file__).with_name('read_proposals.json'))
    parser.add_argument('--snapshots',type=Path,default=Path('work/.cache/snap/practice'))
    args=parser.parse_args()
    print(json.dumps(check(args.root,args.snapshots,args.cache,args.receipt),sort_keys=True,separators=(',',':')))
