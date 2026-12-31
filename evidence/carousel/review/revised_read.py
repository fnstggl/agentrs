"""Check conditioned-credit paths and paired changes at fixed upstream rows."""
from collections import Counter
from pathlib import Path
import json
import sys
import time
import numpy as np
if __package__:
    from . import sequence_read as s
else:
    import sequence_read as s

ensure,digest=s.ensure,s.digest
ORDER=('learned','identity','marginal','exchange')


def prior(root,folder,h):
    receipt=s.unpack(root,f'matched-{h}')
    data=(folder/str(h)/'100.json').read_bytes()
    check=json.loads(data)
    ensure((check['h'],check['b'])==(h,100) and digest(data)==receipt['end'],'credit identity')
    raw=check['state']
    ensure(digest(raw)==receipt['events'][-1]['stat'],'sufficient statistics')
    theta=s.solve({k:np.frombuffer(bytes.fromhex(v),'<f8').reshape(39,41) for k,v in raw.items()})
    ensure(digest(s.ashex(theta))==receipt['events'][-1]['parameter']==check['parameter'],'ridge prior')
    return theta


def verify_path(kernel,theta,kind,rows,x,y,protected,record,original):
    for key in ('programs','agreements','cumulative'):
        ensure(len(record[key])==(1 if protected else 9),'trajectory length')
    ensure(len(record['events'])==(0 if protected else 8),'events')
    ensure(record['parameter']==(None if protected else digest(s.ashex(theta))),'parameters')
    ensure(not record['programs'][0] and record['cumulative'][0]==0,'empty baseline')
    y=np.asarray(y)
    if protected:
        ensure(rows==s.BASE and record['agreements']==[len(x)],'protected baseline')
    used=np.zeros(15,dtype=np.int8)
    total=0.
    for j,event in enumerate(record['events']):
        heads,p,f,fit=s.slate(kernel,rows,x,y,used)
        # Verify identical forecasts whenever the same precursor occurs.
        if original['programs'][j]==record['programs'][j]:
            ensure(all(original['events'][j][q]==event[q] for q in ('forecasts','feature','candidates')),'matched slate')
        available=np.flatnonzero((np.count_nonzero(s.MOTION,axis=-1)==(1 if j==7 else 2))
                                 &((s.MOTION@used)==0))
        ensure(len(available)==[420,312,220,144,84,40,12,2][j],'eligibility')
        scores=s.score(kind,theta,f,j==7)[available]
        first=int(available[np.argmax(scores.round(12))])
        delta=float(scores[np.flatnonzero(available==first)[0]])
        want=dict(step=delta,index=first,attempts=451,candidates=len(available),
                  score=digest(scores.tobytes()),head=int(heads[first]),
                  forecasts=digest(p.tobytes()),feature=digest(f.tobytes()))
        ensure(event==want,'event')
        total+=delta
        ensure(total==record['cumulative'][j+1] and
               record['agreements'][j:j+2]==[fit[0],fit[first]],'path arithmetic')
        used+=s.MOTION[first]
        want_links=[int(2*k+value) for k,value in enumerate(used) if value>0]
        ensure(want_links==record['programs'][j+1],'successor')
    ensure(record['best']==int(np.round(record['cumulative'],12).argmax()) and
           record['paid']==int(np.argmax(record['agreements'])),'stop')


def edit_arm(pristine,mode):
    if mode=='restore':
        return s.graph(*pristine['spec'])
    nodes=json.loads(pristine['raw'])
    ops=nodes['nodes']
    wrapped=[k for k,t in enumerate(ops) if t[0]=='gather' and t[2]==[12,*range(13),0]]
    ensure(len(wrapped)==6,'positions')
    expected=[]
    for edge in pristine['spec'][0]:
        i,j=s.LINKS[edge]
        expected.append(ops.index(['compare',wrapped[i],wrapped[j]]))
    touched=[]
    for ix,t in enumerate(ops):
        if t[0]=='select' and t[1] in expected:
            touched.append(ix)
            if mode=='cut':
                t[2]=t[3]
    ensure({ops[i][1] for i in touched}==set(expected),'gate users')
    if mode=='sham':
        for i in expected:
            ops[i][1:]=ops[i][1:][::-1]
    raw=json.dumps(nodes,sort_keys=True,separators=(',',':'))
    return dict(pristine,sites=expected,selectors=touched,raw=raw,sha=digest(nodes),bytes=len(raw))


def unit(kernel,theta,t,anchor,old,new,n,stats):
    suffix='-cold' if n==32 else ''
    x=t['x'][:n]
    y=t['y'][:n]
    parent=anchor['arms']['medoid'+suffix]
    prefix=digest([x,y])
    ensure(prefix==parent['prefix'],'parent')
    rows=parent['spec'][1]
    protected=(y[0]-2)%7<=1 and np.all((kernel(s.BASE,np.zeros((1,15),int),x)[0]+y[0]-2)%7==y)
    changed=t['k'] in s.NAMES[2:]
    paths=new['paths'][str(n)]
    ensure(set(paths)==set(ORDER),'generators')
    for name in ORDER:
        prev=old['paths'][str(n)][name]
        path=paths[name]
        kind='learned' if name=='identity' else name
        verify_path(kernel,theta,kind,rows,x,y,protected,path,prev)
        if name=='identity':
            ensure(all(v==paths['learned'][k] for k,v in path.items() if k!='cost'),'repeat')
        stats['paths']+=1
        stats['bypassed']+=int(protected)
        stats['steps']+=len(path['events'])
        picks={name:path['best']}
        if name!='identity':
            picks[name+'-paid']=path['paid']
        for label,stop in picks.items():
            arm=new['arms'][label+suffix]
            earlier=old['arms'][label+suffix]
            ensure(arm['upstream']==earlier['upstream']==parent['sha'] and
                   arm['prefix']==earlier['prefix']==prefix and earlier['spec'][1]==rows,'fixed table')
            artifact=s.graph(path['programs'][stop],rows)
            ensure(all(arm[k]==val for k,val in artifact.items()) and
                   arm['work']==dict(method=name,index=stop),'choice')
            ensure(arm['cost']==s.add(parent['cost'],path['cost'],arm['emit']),'fit bill')
            stats['emissions']+=1
        if changed and name=='learned':
            i,j=prev['best'],path['best']
            stats['learned']+=1
            stats['first_changed']+=int(prev['programs'][:2]!=path['programs'][:2])
            stats['path_changed']+=int(prev['programs']!=path['programs'])
            stats['selection_changed']+=int(prev['programs'][i]!=path['programs'][j])
            stats['selected_paid_delta']+=path['agreements'][j]-prev['agreements'][i]
            stats['best_paid_delta']+=max(path['agreements'])-max(prev['agreements'])
            stats['prior_selected_full']+=int(i==8)
            stats['revised_selected_full']+=int(j==8)
            if t['k']=='Dwell':
                stats['prior_full_holds']+=sum(k%2==0 for k in prev['programs'][-1])
                stats['revised_full_holds']+=sum(k%2==0 for k in path['programs'][-1])
            stats['revised_all_holds']+=int(bool(path['events']) and all(k%2==0 for k in path['programs'][-1]))
    active=new['arms']['learned'+suffix]
    pristine=s.graph(*active['spec'])
    for mode in ('restore','cut','sham'):
        variant=new['arms'][mode+suffix]
        expected=edit_arm(pristine,mode)
        ensure(all(variant[k]==v for k,v in expected.items()) and variant['prefix']==prefix and
               variant['work']==active['work'],'intervention')
        ensure(all(variant['cost'][k]>=active['cost'][k] for k in ('cpu','wall','kib')),'intervention costs')
        stats['interventions']+=1
        if mode=='cut':
            stats['gates']+=len(variant['sites'])
            stats['changed_selectors']+=len(variant['selectors'])


def run(root,folder,kernel):
    theta=[prior(root,folder,i) for i in range(8)]
    per={}
    totals=Counter()
    scopes={16:Counter(),32:Counter()}
    for buyer in s.BUYERS:
        start=time.process_time()
        stages=[s.unpack(root,f'{stage}-{buyer}') for stage in ('buy','challenge','assembly','revised')]
        expected=[(g,k) for g in range(1046400,1046408) for k in s.NAMES]
        ensure(all([(r['g'],r['k']) for r in records]==expected for records in stages),'roster')
        per[buyer]={}
        for n in (16,32):
            stats=Counter()
            for i,group in enumerate(zip(*stages)):
                t=group[0]
                ensure(all(r['sha']==digest([t['x'],t['y']])for r in group),'shared tape')
                unit(kernel,theta[i//5],*group,n,stats)
            totals.update(stats)
            scopes[n].update(stats)
            per[buyer][n]=stats
        print(buyer,'CPU seconds',time.process_time()-start,file=sys.stderr)
    return dict(per=per,caps=scopes,totals=totals)


if __name__=='__main__':
    root=Path(sys.argv[2] if len(sys.argv)>2 else 'carousel')
    folder=Path(sys.argv[3] if len(sys.argv)>3 else 'work/.cache/carousel/matched')
    print(json.dumps(run(root,folder,s.engine(sys.argv[1])),sort_keys=True,separators=(',',':')))
