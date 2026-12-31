"""Read back the second revision using archived offers and independently computed ranks."""
import argparse
from collections import Counter, defaultdict
import gzip
import itertools
import json
from pathlib import Path
import numpy as np
from conduit.review import certificates as cert, practice_read as pre
from conduit.review import conduit_math as c, conduit_pilot_read as pilot

check=c.check
KINDS=('free','block','long')
RULES=('guided','center','first','blank','rotated','rehearsal','marginal','permute','product')
EDITS=('cut','sham','restore','replay')
I,J=np.array(list(itertools.combinations(range(60),2))).T
PATHS=np.array([[6*k+2*((h+sum(steps[:k]))%3)+off for k,off in enumerate(steps)]
                for h in range(3) for steps in itertools.product(range(2),repeat=5)])


def load(root,store):
    out={}
    for archive,folder,labels in [('deletion','deletion',dict(guided='true',rotated='shift',rehearsal='repeat')),
                                  ('practice','practice',dict(marginal='true'))]:
        rows=json.loads(gzip.decompress((root/(archive+'.json.gz')).read_bytes()))
        check([r['g'] for r in rows]==list(range(c.START,c.START+8)),'prior groups')
        for r in rows:
            g=r['g']
            z=json.loads((store/folder/str(g)/'1000.json').read_bytes())
            check((z['g'],z['n'])==(g,1000),'checkpoint')
            values=out.setdefault(g,dict(blank=pre.initial(g)[0]))
            check(pre.seal(*values['blank'])==r['snapshots']['0']['true'],'initial')
            for key,name in labels.items():
                par=[np.array(t,dtype=float) for t in z['src'][name][0]]
                check(pre.seal(*par)==r['snapshots']['1000'][name],'trained')
                values[key]=par
    return out


def standard(u):
    return np.clip((u-u.mean())/max(u.std(),1.e-6),-3.,3.)


def affinities(x,y,params,mode):
    if mode==0:
        return {}
    signal=pre.features(np.array([x]),np.array([y]),30,I[None],J[None])
    out={}
    for method in RULES:
        if method in ('first','center'):
            continue
        weights=params.get(method,params['guided'])
        (_,main,pair),_=pre.forward(signal,weights)
        v,h=main[0],pair[0]
        if method=='permute':
            perm=np.random.Generator(np.random.PCG64(80875)).permutation(30)
            key=np.r_[perm,perm+30]
            lookup=np.empty((60,60))
            lookup[I,J]=lookup[J,I]=h
            h=lookup[key[I],key[J]]
            v=v[key]
        elif method=='product':
            h=v[I]*v[J]
        s=standard(v) if mode==2 else np.zeros(60)
        a=np.zeros((60,60))
        a[J,I]=a[I,J]=standard(h)
        out[method]=(s,a,pre.seal(*weights))
    return out


def ranks(rows,mode,s,a):
    """Two incoming and two outgoing contacts at each of 12 internal junctions."""
    q=np.asarray(rows).T.copy()
    if mode==2:
        q[:12]+=30
    u=sum(s[v] for v in q)
    dst=np.empty((6,len(rows)))
    for level in range(4):
        for lane in range(3):
            j=6*level+2*lane
            before=q[6*level+(2*lane-1)%6]
            here=q[j]
            straight,advance=q[j+6:j+8]
            u+=.5*(a[here,straight]+a[here,advance]+a[before,straight]+a[before,advance])
            if level==1:
                dst[2*lane]=a[here,straight]+a[before,straight]
                dst[2*lane+1]=a[here,advance]+a[before,advance]
    return u,dst


def decision(bank,method,table):
    mode=bank['mode']
    rows=bank['offers']
    losses=bank['errors']
    best=min(losses)
    winners=[i for i,v in enumerate(losses) if v==best]
    if not mode or method in ('first','center'):
        i=bank['center'] if method=='center' else winners[0]
        check(i in winners,'minimum error')
        return [mode,rows[i]],dict(index=i,error=losses[i])
    s,a,prior=table[method]
    u,dst=ranks(rows,mode,s,a)
    i=max(winners,key=u.__getitem__)
    order=sorted(range(6),key=lambda k:-dst[k,i])
    first=order[0]
    second=next(v for v in order if first//2!=v//2)
    return [mode,rows[i]],dict(index=i,error=losses[i],prior=prior,value=float(u[i]),
                 target=[first+12,second+12],weights=pre.seal(s,a),ranking=pre.seal(u))


def words_as_sets(w):
    return np.packbits(w,axis=-1,bitorder='little').view('<u8')


def simulate(rows,mode,x,y):
    """Score every candidate on the same packed frames by propagation, separate from the VM."""
    w=np.array(x)
    wires=((w.ravel()[None,:]>>np.arange(30)[:,None])&1)
    now=words_as_sets(wires)
    before=now if mode==1 else words_as_sets(((c.delayed(w).ravel()[None,:]>>np.arange(30)[:,None])&1))
    q=np.array(rows)
    pred=None
    for level in range(5):
        bits=(before if level<2 else now)[q[:,6*level:6*level+6]]
        if pred is not None:
            bits&=pred.repeat(2,axis=1)
        pred=bits[:,::2]|bits[:,[5,1,3]]
    outputs=np.bitwise_or.reduce(pred,axis=1)
    truth=words_as_sets(np.array(y).ravel())
    return np.bitwise_count(outputs^truth).sum(1).astype(int),outputs


def paths(rows,mode):
    indices=np.array(rows)[:,PATHS]
    if mode==2:
        indices[:,:,:2]+=30
    return np.sort((1<<indices).sum(2),axis=1)


def certificates(x,y,mode,active):
    """Reuse the rectangle filter, modifying timing to use all initial ticks."""
    delayed=mode==2
    pos,neg=[],[]
    for order,answers in zip(x,y):
        for j,(z,reply) in enumerate(zip(cert.windows(order,delayed),answers)):
            if delayed and not j:
                continue
            if reply!=y[0][0]:
                pos.append(z)
            elif cert.size(z,delayed)>0 and cert.union(z).bit_count()>=5:
                neg.append(z)
    counts=Counter(queries=len(x),mode=mode,negatives=len(neg),singles=30)
    free=c.FULL if active else 0
    fixed=[]
    residual=[]
    present=cert.BOTH
    while free:
        shortlist=[]
        extra=cert.pack(free if delayed else 0,free)
        for z in [*pos,extra]:
            z&=present
            m=cert.size(z,delayed)
            if 0<m<=32768 and cert.union(z)&~free==0:
                shortlist.append((m,z))
        counts['groups']+=len(shortlist)
        residual=[]
        for m,z in sorted(shortlist,key=lambda e:e[0]):
            if len(residual)>1 and m>max(800,8*len(residual)):
                break
            v=cert.screened(z,delayed,neg,counts)
            if not len(v):
                counts['empty_filters']+=1
            elif not len(residual) or len(v)<len(residual):
                residual=v
                if len(v)==1:
                    break
        if len(residual)!=1:
            break
        route=int(residual[0])
        fixed.append(list(cert.parts(route)))
        free^=cert.union(route)
        present&=~cert.pack(*reversed(cert.parts(route)))
        residual=[]
    union=cert.union(int(np.bitwise_or.reduce(residual))) if len(residual) else free
    counts.update(nroutes=len(fixed),unresolved=len(residual),candidate_bits=union.bit_count())
    return fixed,residual,counts


def timing(x,y):
    raw=np.array(y)^y[0][0]
    bit=(np.array(x)[:,:,None]>>np.arange(30))&1
    exact=np.flatnonzero((bit==raw[:,:,None]).all(axis=(0,1)))
    return (0,int(exact[0])) if len(exact) else (1 if raw[:,0].any() else 2,None)


def verify_bank(b,label,x,y,timing_info,extraction,truth,goal,gold,stats):
    n=len(x)
    mode,single=timing_info
    check(c.sha({k:v for k,v in b.items() if k not in ('sha','cost')})==b['sha'],'bank seal')
    check(set(b)=={'mode','errors','center','offers','work','cost','sha'} and
          b['mode']==mode and type(b['center']) is int,'bank fields')
    c.eligible(b['cost'])
    stats['banks']+=1
    stats['recorded_bank_cpu']+=b['cost']['cpu']
    w=b['work']
    rows=b['offers']
    if not mode:
        check(rows==[[single]] and w==dict(singles=30,error=0) and b['center']==0
              and b['errors']==[0],'single')
        stats['single_banks']+=1
        return {}
    proof,residual,count=extraction
    check(set(w)==set(('mode nroutes queries groups decoded negatives filterchecks probe_options '
                       'probe_rows probes scouts unresolved evals steps improved accepted restarts '
                       'errors candidate_bits picks proved singles synthetic_votes').split()),'bank counters')
    for k in ('mode','nroutes','queries','groups','decoded','negatives','filterchecks','probe_options',
              'probe_rows','probes','scouts','unresolved','candidate_bits','singles'):
        check(w[k]==count[k],(k,w[k],count[k]))
    check(proof==w['proved'] and not count['empty_filters'],'known routes')
    length=len(rows)
    check(w['restarts']==length==((544 if min(b['errors'][:384]) else 384) if label=='long' else 64),
          'extension')
    check(all(sorted(v)==list(range(30)) and all(type(t) is int for t in v)
              for v in rows),'permutations')
    check(all(type(v) is int for v in b['errors']),'loss types')
    costs,out=simulate(rows,mode,x,np.array(y)^y[0][0])
    check(costs.tolist()==b['errors'],'all paid losses')
    best=int(costs.min())
    winners=np.flatnonzero(costs==best)
    center=b['center']
    check(center in winners and w['errors']==best and
          w['picks']==len(winners)*length and w['synthetic_votes']==1024*length,'voting')
    ceilings=np.full(length,8192)
    if label=='long':
        ceilings[:384]=24000
        ceilings[384:]=64000
    check(int(ceilings[costs>0].sum())<=w['steps']<=int(ceilings.sum())
          and 0<=w['improved']<=w['accepted']<=w['steps']
          and w['evals']==length+w['steps'],'search accounts')
    routes=paths(rows,mode)
    exact=paths([truth[1]],truth[0])[0]
    check(np.all(np.diff(routes,axis=1)>0),'distinct paths')
    for z in proof:
        point=cert.pack(*z)
        check(point in exact and np.all(np.any(routes==point,axis=1)),'all known paths retained')
    if len(residual):
        check(np.isin(exact,residual).any() and np.isin(routes,residual).any(1).all(),
              'one residual anchor per finalist')
    aliases=(routes==exact).all(1)&(mode==truth[0])
    check(np.all(~aliases|(costs==0)),'exact losses')
    check(not np.any(np.all(routes[winners[winners<center]]==routes[center],axis=1)),
          'center cannot bypass earlier exact functional tie')
    if np.all(routes[winners]==routes[winners[0]]):
        check(center==winners[0],'forced center tie')
        stats['center_forced']+=1
    else:
        stats['center_conditional']+=1
    fresh,pred=simulate(rows,mode,goal,gold)
    display=words_as_sets(np.array(y).ravel())
    err=np.bitwise_count(out^display).sum(1)
    fresh=np.where(err>4*n,fresh,4096-fresh)
    check(np.all(~aliases|(fresh==4096)),'alias performance')
    stats['structural_offers']+=length
    stats['paid_bits_checked']+=8*n*length
    stats['held_bits_recomputed']+=4096*length
    stats['known_routes']+=len(proof)
    stats['proof_checks']+=length*len(proof)
    stats['cluster_checks']+=length*int(bool(len(residual)))
    stats['recorded_evals']+=w['evals']
    stats['recorded_accepted']+=w['accepted']
    stats['known_candidates_tested']+=count['decoded']
    return dict(errors=best,minimum=len(winners),unique_min=len(np.unique(routes[winners],axis=0)),
                exact=int(aliases.sum()),known=len(proof),unproved_anchor=int(bool(len(residual))),
                offers=length,incidental=int(np.count_nonzero((fresh==4096)&~aliases)),
                paid_exact=int(np.count_nonzero(costs==0)),all_routes=routes,
                min_mean=float(fresh[winners].mean()),mean=float(fresh.mean()),
                best=int(fresh.max()),best_at_min=int(fresh[winners].max()),
                guided_hits=fresh,aliases=aliases)


def same(obj,expected,key):
    check(c.dump(obj)==c.dump(expected),key)


def verify_selector(arm,bank,method,features,n,t,stats):
    spec,detail=decision(bank,method,features)
    check(arm['spec']==spec and arm['bank']==bank['sha'] and
          arm['prefix']==c.sha([t['x'][:n],t['y'][:n]]),'selection binding')
    same(detail,arm['work'],('decision',method))
    if spec[0]:
        if method not in ('center','first'):
            stats['affinity_orders_replayed']+=1
            stats['ranked_values']+=len(bank['offers'])
        elif method=='first':
            stats['first_min_checks']+=1
    rep='regenerate' in arm
    fees=[arm['regenerate'] if rep else bank['cost'],arm['build']]
    if method in ('center','first'):
        check(arm['load'] is None,'no prior')
    else:
        fees.append(arm['load'])
    same(arm['cost'],c.total(*fees),'selector cost sum')


def verify_edit(arms,edit):
    base=arms['block-guided']
    z=arms['block-'+edit]
    for field in ('prefix','bank','nodes','charge','cells','bytes'):
        check(base[field]==z[field],('matched release',field))
    if edit=='replay':
        for field in ('spec','sha','raw','work','load'):
            check(base[field]==z[field],'replay')
        return
    m,v=base['spec']
    w=list(v)
    if m and edit in ('cut','sham'):
        i,j=base['work']['target'] if edit=='cut' else (0,5)
        w[i],w[j]=w[j],w[i]
    check(z['spec']==[m,w] and z['work']=={'parent':base['sha']},'edit')
    if not m or edit=='restore':
        check(z['raw']==base['raw'],'restore bytes')
    elif edit=='sham':
        check(z['raw']!=base['raw'] and np.array_equal(paths([w],m),paths([v],m)),'same incoming lane')
    else:
        check(not np.array_equal(paths([w],m),paths([v],m)),'effective edit')
    same(z['cost'],c.total(base['cost'],z['reissue']),'reissue sum')


def compare_original(z,prior,n,stats):
    suffix='-cold' if n==32 else ''
    arm=z['arms']['long-center'+suffix]
    original=prior['arms']['routes'+suffix]
    for key in ('spec','raw','sha','bytes','cells','nodes','charge','prefix'):
        check(arm[key]==original[key],('Design reference',key))
    bank=z['banks']['long-'+str(n)]
    w=bank['work'].copy()
    if bank['mode']:
        check(w.pop('singles')==30 and original['work']==dict(singles=30,route=dict(w,synthetic_frames=1024)),
              'original counters')
    else:
        check(w==original['work'],'single counters')
    stats['original_bytes_checked']+=1


def judgment(t,z,grade,prior,oldgrade,stats,goal,gold):
    check(grade['goal']==c.sha(goal.astype('<i4').tobytes()) and grade['gold']==c.sha(gold.tobytes())
          and set(grade['arms'])==set(z['arms']) and not grade['extras'],'grade join')
    c.eligible(grade['cost'])
    floor=c.instant_floor(goal,gold)
    memo={}
    scores={}
    for method,arm in z['arms'].items():
        cold=method.endswith('-cold')
        records=grade['arms'][method]
        check(set(records)==({'32'} if cold else {'16','32'}),'endpoints')
        key=arm['sha']
        if key not in memo:
            memo[key]=(arm,pilot.execute(arm,t['x'],goal,stats))
        else:
            peer=memo[key][0]
            check(all(peer[field]==arm[field] for field in ('spec','raw','nodes','charge','cells','bytes')),
                  'identical bytes')
        paid,held=memo[key][1]
        stats['releases']+=1
        stats['recorded_release_cpu']+=arm['cost']['cpu']
        for stamp,row in records.items():
            n=int(stamp)
            pilot.score(t,arm,n,row,paid,held,gold,floor,stats)
            stats['recorded_refit_cpu']+=row['fee']['cpu']
            stats['recorded_execution_cpu']+=row['execution']['cpu']
            if prior and method.removesuffix('-cold')=='long-center':
                other=oldgrade['arms']['routes'+('-cold' if cold else '')][stamp]
                check(all(other[k]==v for k,v in row.items() if k not in ('fee','execution','ok','q')),
                      'original endpoints')
                stats['original_grade_checks']+=1
            scores[method.removesuffix('-cold'),'fresh' if cold else 'frozen' if n==32 else 'initial']=row['hits']
    for m in ('replay','sham','restore'):
        for n in ('16','32'):
            main=grade['arms']['block-guided'][n]
            comp=grade['arms']['block-'+m][n]
            check(all(main[k]==v for k,v in comp.items() if k not in ('fee','execution','ok','q','artifact')),
                  ('matched grades',m,n))
    return scores


def unit(t,z,g,prior,oldgrade,params,stats):
    pilot.tape(t)
    stats['tapes']+=1
    check(t['sha']==z['sha']==g['sha'] and
          (not prior or t['sha']==prior['sha']==oldgrade['sha']),'join')
    truth,_=c.draw(t['g'],t['k'])
    goal=c.goals(t['g'])
    gold=c.actual(t['g'],t['k'],goal)
    expected=set('block-'+op for op in EDITS)
    check(set(z['banks'])=={label+'-'+str(n) for label in KINDS for n in (16,32)},'six banks')
    arms=z['arms']
    values={}
    for n in (16,32):
        x=t['x'][:n]
        y=t['y'][:n]
        scope=timing(x,y)
        check(scope[0]==truth[0],'mode diagnosis')
        table=affinities(x,y,params,scope[0])
        filters={active:certificates(x,y,scope[0],active) for active in (True,False)} if scope[0] else {}
        for label in KINDS:
            key=label+'-'+str(n)
            bank=z['banks'][key]
            result=verify_bank(bank,label,x,y,scope,filters.get(label!='free'),truth,goal,gold,stats)
            if result:
                values[key]=result
            for rule in RULES[:2] if label=='long' else RULES:
                method=label+'-'+rule+('-cold' if n==32 else '')
                expected.add(method)
                verify_selector(arms[method],bank,rule,table,n,t,stats)
                if rule not in ('center','first'):
                    origin=rule if rule in ('blank','marginal') else 'guided'
                    check(arms[method]['load']==arms['block-'+origin]['load'],'same load')
            if n==16 and label=='block':
                verify_selector(arms['block-replay'],bank,'guided',table,n,t,stats)
                for action in EDITS:
                    verify_edit(arms,action)
        if prior:
            compare_original(z,prior,n,stats)
    check(set(arms)==expected,'roster')
    scores=judgment(t,z,g,prior,oldgrade,stats,goal,gold)
    for key,row in values.items():
        label,n=key.split('-')
        fresh=row.pop('guided_hits')
        aliases=row.pop('aliases')
        cap='fresh' if n=='32' else 'initial'
        fw=row.pop('all_routes')
        u,v=(arms[label+'-'+method+('-cold' if n=='32' else '')]['work']['index']
             for method in ('guided','center'))
        row.update(index_change=int(u!=v),behavior_change=int(not np.array_equal(fw[u],fw[v])),
                   guided_won=int(fresh[u]>fresh[v]),center_won=int(fresh[u]<fresh[v]))
        for method in RULES[:2] if label=='long' else RULES:
            name=label+'-'+method
            arm=arms[name+('-cold' if n=='32' else '')]
            i=arm['work']['index']
            check(fresh[i]==scores[name,cap],'independent packed hits')
            if method in ('guided','center','first'):
                row[method+'_alias']=int(aliases[i])
    for name,n in scores:
        if n=='initial':
            stats['head_changes']+=int(g['arms'][name]['16']['head']!=g['arms'][name]['32']['head'])
    if not truth[0]:
        check(all(h==4096 for h in scores.values()),'control preservation')
    return values,scores


def summarize(group):
    res={}
    for name in sorted(group[0][0]):
        banks=[case[name] for case,_ in group]
        res[name]={k:sum(v[k] for v in banks) for k in banks[0]}
        res[name]['alias_counts']=[v['exact'] for v in banks]
        res[name]['coverage']=sum(v['exact']>0 for v in banks)
        res[name]['fit_count']=sum(v['errors']==0 for v in banks)
        res[name]['paid_mistakes']=[v['errors'] for v in banks]
        res[name]['incidental_without_alias']=sum(v['best']==4096 and not v['exact'] for v in banks)
    for cap in ('initial','frozen','fresh'):
        releases={name:[row[name,cap] for _,row in group]
                  for name,tag in sorted(group[0][1]) if tag==cap}
        res[cap]={k:sum(v) for k,v in releases.items()}
        differences={}
        for a,b in (('block-guided','free-guided'),('block-guided','block-center'),
                    ('block-center','free-center'),('block-guided','block-first'),
                    ('long-guided','long-center'),('block-guided','block-cut')):
            if b in releases:
                differences[a+' minus '+b]=[u-v for u,v in zip(releases[a],releases[b])]
        res[cap+'_by_group']=differences
    return res


def run(root,store):
    params=load(root,store)
    report={}
    stats=Counter()
    for buyer in ('design','uniform'):
        batches=[c.read(root,name+'-'+buyer) for name in ('buy','conditional','grade-conditional')]
        if buyer=='design':
            batches.extend(c.read(root,name+'-design') for name in ('fit','grade-fit'))
        else:
            batches.extend([[None]*40,[None]*40])
        summaries=defaultdict(list)
        for t,z,g,prior,old in zip(*batches,strict=True):
            try:
                entry=unit(t,z,g,prior,old,params[t['g']],stats)
                if entry[0]:
                    summaries[t['k']].append(entry)
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        report[buyer]={k:summarize(v) for k,v in summaries.items()}
    return dict(stats=stats,comparison=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--store',type=Path)
    args=parser.parse_args()
    print(c.dump(run(args.root,args.store or args.root.parent/'work/.cache/conduit')).decode())
