"""Internal scalar replay of the learned panel. See search_review.md for scope."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import base64
import json
import lzma
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import editor_review as e
    from . import reader as oracle
else:
    from morphism.review import editor_review as e
    from morphism.review import reader as oracle

ROOT=Path('morphism')
KINDS=('compound','nested','keep','relabel')
COLD=('cold','wide','reverse','edges','greedy','random','immediate','shuffle','zero','hundred','thousand')
MIX=('reopen','repeat','suppress')


def check(b,reason):
    if not b:
        raise ValueError(reason)


def digest(x):
    return sha256(x).hexdigest()


def tag(x):
    return digest(json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode())


def archived(stem):
    return lzma.decompress(base64.b64decode((ROOT/(stem+'.xz.b64')).read_bytes()))


def weights(h,teacher):
    result={}
    for name,mode,size in [('delayed','delayed',10000),('immediate','immediate',10000),
            ('shuffle','shuffle',10000),('zero','delayed',0),('hundred','delayed',100),
            ('thousand','delayed',1000)]:
        entry=torch.load(ROOT/'.cache'/f'editor-{h}-{mode}-{size}.pt',weights_only=True,map_location='cpu')
        hh=sha256()
        for key,value in entry['model'].items():
            hh.update(key.encode())
            hh.update(value.numpy().tobytes())
        check(hh.hexdigest()==teacher[h,mode,size]==entry['metrics']['model'],'checkpoint')
        result[name]=entry['model']
    return result


@torch.no_grad()
def score(m,x,parents):
    def layer(z,k):
        return F.linear(z,m[k+'.weight'],m[k+'.bias'])
    a=layer(torch.as_tensor(x),'encode.0').tanh()
    b=F.silu(layer(a,'encode.2'))
    # Rebuild sibling partition from active parents in first appearance-independent order.
    ids={p:i for i,p in enumerate(sorted(set(parents)))}
    rid=torch.tensor([ids[p] for p in parents],dtype=torch.long)
    sums=torch.zeros((len(ids),b.shape[1]),dtype=b.dtype)
    sums.index_add_(0,rid,b)
    avg=sums/torch.bincount(rid).view(-1,1)
    joined=torch.cat((b,avg.index_select(0,rid)),dim=1)
    return layer(layer(joined,'predict.0').tanh(),'predict.2').view(-1).numpy()


def table(g):
    return tuple(map(tuple,g))


def key(v):
    return table(v.model['graph']),tuple(v.model['labels'])


def restore(v,ops,rows):
    for op in ops:
        v=e.apply(v,tuple(op),rows)
    return v


def matched(v):
    return all(max(x)==sum(x) for x in v.counts)


def request(base,rows,net,prior=(),arm='live'):
    """Pure decision. No task id, future labels, held graph or oracle."""
    root=e.describe(base,rows)
    limit=len(base['graph'])+1
    width=40 if arm=='wide' else 8
    n=sum(len(y) for w,y in rows)
    pad=len(rows)*max(len(w) for w,y in rows)
    report=dict(compatible=matched(root),rows=tag(rows),previous=tag(prior),levels=[],
                tested=0,rejected=0,solved=0,duplicate=0,steps=n-len(rows))
    if report['compatible']:
        report.update(memory=[],selected=[],best=0)
        return root,report,({key(root):tuple(root.head)},[key(root)])
    rng=np.random.default_rng(873281)
    frontier=[([],root)]+[(ops,restore(root,ops,rows)) for ops in prior]
    report['steps']+=pad*len(frontier)
    pool={}
    generated={}
    for script,v in frontier:
        loss=len(v.errors)
        k=key(v)
        generated[k]=tuple(v.head)
        pool[k]=((loss,loss/n-1,len(script)),script,v)
    for depth in range(3):
        actions=[(i,tok,lag) for i,(_,v) in enumerate(frontier)
                 for tok,(_,lag) in e.commands(v,rows,limit).items()]
        if not actions:
            break
        actions.sort(key=lambda p:p[1][0]=='state')
        parents=[]
        features=[]
        children=[]
        losses=[]
        allowed=[]
        for i,tok,lag in actions:
            old=frontier[i][1]
            v=e.apply(old,tok,rows)
            parents.append(i)
            features.append(e.column_features(old,v,tok,lag,rows,limit))
            losses.append(len(v.errors))
            valid=len(v.touched)<=3 and not (arm=='edges' and tok[0]=='state')
            allowed.append(valid)
            if valid:
                generated[key(v)]=tuple(v.head)
            children.append(v)
        x=np.asarray(features,dtype=np.float32)
        if arm=='random':
            value=rng.random(len(actions))
        elif arm=='greedy':
            value=1-np.asarray(losses)/n
        else:
            parent_values=np.array([1-len(frontier[i][1].errors)/n for i in parents])
            value=parent_values+score(net,x,parents)
        report['tested']+=len(actions)
        report['steps']+=len(actions)*pad
        report['solved']+=sum(valid and not loss for valid,loss in zip(allowed,losses))
        kept=[]
        summary=[]
        seen=set()
        for j in sorted(range(len(actions)),key=lambda j:(losses[j]!=0,-value[j],j)):
            if not allowed[j]:
                continue
            ident=key(children[j])
            if ident in seen:
                report['duplicate']+=1
                continue
            seen.add(ident)
            i,tok,_=actions[j]
            script=frontier[i][0]+[list(tok)]
            rank=losses[j],-float(value[j]),len(script)
            if ident not in pool or rank<pool[ident][0]:
                pool[ident]=(rank,script,children[j])
            summary.append([j,i,list(tok),losses[j],float(value[j])])
            kept.append((script,children[j]))
            if len(kept)>=width:
                break
        report['levels'].append(dict(n=len(actions),features=digest(x.tobytes()),
            logits=digest(value.astype('<f8').tobytes()),selected=summary))
        report['rejected']+=len(actions)-len(kept)
        frontier=kept
        if not kept:
            break
    choices=sorted(pool,key=lambda k:pool[k][0])
    rank,selection,winner=pool[choices[0]]
    archive=[pool[k][1] for k in choices if pool[k][1]][:width-1]
    report.update(memory=archive,selected=selection,best=rank[0])
    return winner,report,(generated,choices)


def match(a,b,reason):
    if a!=b:
        for k in sorted(set(a)|set(b)):
            if a.get(k)!=b.get(k):
                raise ValueError((reason,k,str(a.get(k))[:400],str(b.get(k))[:400]))
        raise ValueError(reason)


def primary(base,paid,net):
    memory=[]
    path=[]
    details=[]
    for n in range(8,17,2):
        v,r,banks=request(base,paid[:n],net,memory)
        r['graph']=v.model['graph']
        if n<16:
            predictor=dict(graph=r['graph'],labels=v.head)
            r['forecasts']=[e.truth(predictor,w) for w,_ in paid[n:n+2]]
        path.append(r)
        details.append(banks)
        memory=r['memory']
    return path,details


def replay(row,nets):
    ident=row['group'],row['case'],row['kind']
    base,paid=row['base'],row['paid']
    root=base['graph']
    path,details=primary(base,paid[:16],nets['delayed'])
    for j,r in enumerate(path):
        match(r,row['path'][j],(ident,j))
    check(row['audit']['digest']==tag(path),('audit',ident))
    check(row['bills']['live']['steps']==sum(r['steps'] for r in path),('steps',ident))
    check(path[-1]['graph']==row['graphs']['live'],('live',ident))
    sample=row['case']==0
    count=Counter(live_requests=len(path),live_candidates=sum(r['tested'] for r in path),
                  live_slates=sum(len(r['levels']) for r in path))
    requests=[(a+s,a,paid[:n][::-1] if a=='reverse' else paid[:n],())
              for n,s in ((16,''),(32,'32')) for a in COLD]
    requests.extend((a,a,qs,path[-1]['memory']) for a,qs in
                    zip(MIX,(paid,paid[:16]*2,paid[:24])))
    for name,arm,qs,memory in requests:
        info=row['bills'][name]
        graph=row['graphs'][name]
        check(info['rows']==tag(qs) and info['previous']==tag(memory),('inputs',ident,name))
        cost=sum(len(w) for w,_ in qs)
        if not info['compatible']:
            cost+=(len(memory)+1+info['tested'])*len(qs)*max(len(w) for w,_ in qs)
        check(cost==info['steps'],('accounting',ident,name))
        if sample or not info['tested']:
            v,r,_=request(base,qs,nets.get(arm,nets['delayed']),memory,arm)
            small={k:v for k,v in r.items() if k!='levels'}
            small['signature']=tag(r)
            match(small,{k:v for k,v in info.items() if k!='cpu'},(ident,name))
            check(graph==v.model['graph'],('challenger graph',ident,name))
            count.update(challenger_complete=1,challenger_candidates=r['tested'],
                         challenger_slates=len(r['levels']))
        else:
            v=e.describe(base,qs)
            check(matched(v)==info['compatible'],('shortcut',ident,name))
            winner=restore(v,info['selected'],qs)
            check(winner.model['graph']==graph and len(winner.errors)==info['best']
                  and len(winner.touched)<=3,('script',ident,name))
            check(len(info['memory'])<=(39 if arm=='wide' else 7),('memory',ident,name))
            for script in info['memory']:
                retained=restore(v,script,[])
                check(bool(script) and len(retained.touched)<=3 and len(retained.head)<=len(root)+1,
                      ('retention',ident,name))
            count.update(challenger_partial=1)
    return path,details,count


def iterate():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    teacher={(r['group'],r['mode'],r['end']):r['model']
             for r in map(json.loads,archived('teaching').splitlines())}
    check(len(teacher)==96,'training keys')
    for h in range(8):
        nets=weights(h,teacher)
        raw=archived(f'panel-{h}')
        lines=raw.splitlines()
        check(len(lines)==64,'group size')
        for j,row in enumerate(map(json.loads,lines)):
            check((h,j//4,KINDS[j%4])==(row['group'],row['case'],row['kind']),'case key')
            path,banks,counts=replay(row,nets)
            yield row,path,banks,counts,digest(raw)


def equal_behavior(candidate,target):
    g,y=candidate
    h,z=target
    seen={(0,0)}
    pending=[(0,0)]
    while pending:
        a,b=pending.pop()
        if y[a]!=z[b]:
            return False
        for pair in zip(g[a],h[b],strict=True):
            if pair not in seen:
                seen.add(pair)
                pending.append(pair)
    return True


def feasible(base,paid,memory,target):
    """Post-selection proof search for exact, named target table and inherited lamps.

    Prune when a write missed the target: revisiting that address is forbidden.
    Unwritten entries in a new row are free to differ until the final edit.
    This query has no bearing on the live pool or its rankings.
    """
    goal,lamps=target
    v=e.describe(base,paid)
    if matched(v):
        ok=key(v)==target
        return ok,ok
    seen=set()
    def reaches(a):
        g,y=key(a)
        if len(g)>len(goal) or y!=lamps[:len(y)]:
            return False
        if g==goal:
            return True
        if len(a.touched)==3:
            return False
        if any(g[u][c]!=goal[u][c] for u,c in a.touched):
            return False
        required=sum(x!=z for row,ref in zip(g,goal) for x,z in zip(row,ref))
        if required+len(a.touched)>3:
            return False
        ident=(g,y,frozenset(a.touched))
        if ident in seen:
            return False
        seen.add(ident)
        for token in e.commands(a,paid,len(base['graph'])+1):
            op,u,c,arg=token[:4]
            dest=arg if op=='edge' else len(g)
            if dest==goal[u][c] and reaches(e.apply(a,token,paid)):
                return True
        return False
    cold=reaches(v)
    return cold,cold or any(reaches(restore(v,ops,paid)) for ops in memory)



def diagnose(row,path,banks):
    # Only reached AFTER committing and checking every path and challenger decision.
    base,device=oracle.world(row['key'],row['kind'])
    check(base==row['base'] and device['graph']==row['graphs']['reference'],'target')
    target=table(device['graph']),tuple(device['labels'])
    events=Counter(cases=1)
    per_request={}
    previous=None
    earlier=False
    for j,(r,(created,pool)) in enumerate(zip(path,banks,strict=True)):
        n=8+2*j
        chosen=pool[0]
        check(chosen[0]==table(r['graph']),'winner')
        carry={key(restore(e.describe(base,[]),script,[])) for script in r['memory']}
        check(carry<=set(pool),'survivors')
        exact={k for k,y in created.items() if equal_behavior((k[0],y),target)}
        covered=bool(exact)
        admitted=bool(exact.intersection(pool))
        retained=bool(exact.intersection(carry))
        selected=chosen in exact
        if selected:
            status='selected'
        elif r['compatible']:
            status='base_bypass'
        elif retained:
            status='exact_in_memory'
        elif admitted:
            status='exact_elsewhere_in_pool'
        elif covered:
            status='exact_pruned'
        elif any(k[0]==target[0] for k in created):
            status='target_geometry_without_exact_head'
        else:
            status='absent'
        step=Counter({status:1})
        step.update(valid_distinct=len(created),pool_distinct=len(pool),memory=len(carry),
                    tested=r['tested'],rejected=r['rejected'],duplicates=r['duplicate'],
                    exact_created=covered,exact_admitted=admitted,exact_retained=retained,
                    no_edit=r['compatible'],zero_stored_loss=r['best']==0,
                    distinct_exact=len(exact),stored_loss=r['best'],
                    inherited_exact=equal_behavior(chosen,target),
                    target_geometry_created=any(k[0]==target[0] for k in created),
                    exact_alternatives=sum(k!=chosen for k in exact))
        if previous is not None:
            step.update(switched=previous!=chosen)
        previous=chosen
        if n<16:
            earlier|=selected
            step.update(forecast_traces=sum(p==a for p,(_,a) in
                        zip(r['forecasts'],row['paid'][n:n+2],strict=True)))
        else:
            result=row['results']['16']['live']
            check(tuple(result['labels'])==created[chosen] and result['exact']==selected,
                  'final D06')
            fitted=oracle.matches(chosen[0],created[chosen],row['paid'][:16])
            events.update({status:1})
            if row['kind'] in KINDS[:2]:
                cold,warm=feasible(base,row['paid'][:16],path[-2]['memory'],target)
                actual=target in created
                check(not actual or warm,'target reachability')
                events.update(target_cold=cold,target_with_prior=warm,target_observed=actual,
                              target_only_from_prior=warm and not cold,
                              target_legal_but_unseen=warm and not actual,
                              target_impossible=not warm,
                              absent_despite_legal=status=='absent' and warm,
                              absent_and_impossible=status=='absent' and not warm,
                              wrong_target_legal=not selected and warm,
                              wrong_target_observed=not selected and actual,
                              wrong_target_admitted=not selected and target in pool,
                              wrong_target_retained=not selected and target in carry)
            events.update(selected_earlier=earlier,lost_after_selection=earlier and not selected,
                          final_change=bool(r['selected']),compatible_final=r['compatible'],
                          selected_inherits_exact=equal_behavior(chosen,target),
                          selected_refit_differs=created[chosen]!=chosen[1],
                          fit_observations=fitted,fit_but_wrong=fitted and not selected,
                          zero_stored_loss_but_wrong=not r['best'] and not selected,
                          first_is_copy=bool(r['selected'] and r['selected'][0][0]=='state'),
                          includes_copy=any(op[0]=='state' for op in r['selected']),
                          target_geometry_created=any(k[0]==target[0] for k in created),
                          target_geometry_selected=chosen[0]==target[0],
                          earlier_exact_available_final_absent=any(
                              s['exact_created'] for s in per_request.values()) and not covered)
            if not selected:
                consistent=[k for k in pool if oracle.matches(k[0],created[k],row['paid'][:16])]
                events.update(wrong_with_many_fits=len(consistent)>=2,
                              wrong_admitted_all_fit=bool(consistent) and len(consistent)==len(pool),
                              wrong_exact_at_32_frozen=row['results']['32']['live']['exact'],
                              wrong_cold16_exact=row['results']['16']['cold']['exact'],
                              wrong_wide16_exact=row['results']['16']['wide']['exact'],
                              wrong_reopen_exact=row['results']['32']['reopen']['exact'],
                              wrong_filtered16_exact=row['results']['16']['filtered']['exact'])
                if admitted:
                    pos=next(i for i,k in enumerate(pool,1) if k in exact)
                    events[f'first_exact_position_{pos}']+=1
        per_request[str(n)]=step
    return events,per_request


def compared(stream):
    coverage=iter(map(json.loads,archived('coverage').splitlines()))
    necessity=iter(map(json.loads,archived('necessity').splitlines()))
    for row,path,banks,done,raw in stream:
        events,traces=diagnose(row,path,banks)
        if row['kind'] in KINDS[:2]:
            observed,possible=next(coverage),next(necessity)
            for other in (observed,possible):
                check(all(other[k]==row[k] for k in ('group','case','kind')),'comparator key')
            stage=('exact' if events['selected'] else 'ranking'
                   if events['exact_elsewhere_in_pool']+events['exact_in_memory'] else
                   'pruning' if events['exact_pruned'] else 'absent')
            check(observed['stage']==stage,'coverage stage')
            check((possible['stop']=='reached')==bool(events['target_cold']),'named script')
            done.update(coverage_and_target=1)
        yield row,events,traces,done,raw
    check(next(coverage,None) is None and next(necessity,None) is None,'extra comparisons')



def summarize(stream):
    total=Counter()
    counts={k:Counter() for k in KINDS}
    groups={str(i):{} for i in range(8)}
    stages={k:{str(n):Counter() for n in range(8,17,2)} for k in KINDS}
    sources={}
    for row,events,traces,done,raw in compared(stream):
        h,k=str(row['group']),row['kind']
        total.update(done)
        sources[h]=raw
        groups[h].setdefault(k,Counter()).update(events)
        counts[k].update(events)
        for n,values in traces.items():
            stages[k][n].update(values)
    check(all(v['cases']==128 for v in counts.values()),'aggregate')
    check(total['live_requests']==2560 and
          total['challenger_complete']+total['challenger_partial']==12800,'request counts')
    return dict(raw=sources,training=digest(archived('teaching')),checks=total,
                final=counts,stages=stages,by_group=groups)


if __name__=='__main__':
    print(json.dumps(summarize(iterate()),sort_keys=True,separators=(',',':')))
