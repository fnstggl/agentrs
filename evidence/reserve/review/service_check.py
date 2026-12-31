"""Independent reservation service and price readback from the archived workloads."""
from collections import Counter,defaultdict
import math
from pathlib import Path

from reserve.review import bench_check as c,schedule_read as previous

r,h,check=c.r,c.h,c.check
WORKLOADS={'stream':(4,8,16,32),'once':(32,)}
METHODS=('fresh','retain','cache','incremental','replay')
RIVALS=('cache','fresh','incremental')
STEP=('reply','search','loss','hit','checked','stored','send')


def vote(z,y):
    bins=Counter(zip(z,y,strict=True))
    matrix=[[bins[a,b] for b in range(2)] for a in range(2)]
    return matrix,r.head(z,y)


def classification(raw,displayed,flip):
    return sum((a^flip)!=b for a,b in zip(raw,displayed,strict=True))


def transition(method,old,extension,labels,sign):
    """Diagnose all suffixes even if the recorded service could stop early."""
    check(len(extension)==len(labels),'suffix size')
    if method=='fresh':
        return 'deleted',False,0
    if old is None:
        return 'initial',False,0
    lost=classification(extension,labels,sign)
    reason=('prior_and_new' if lost else 'prior_only') if old else ('new' if lost else 'reuse')
    return reason,reason=='reuse',len(extension) if method=='retain' or not old else 0


def eligible(fee,total,slots,buyer):
    return r.eligible(buyer,10) and r.eligible(fee,5) and total<=5*slots


def raw(graph,x):
    m=c.vm.released(graph['kind'],graph['jobs'])
    d=c.vm.prove(graph['raw'],m)
    check(graph['edit']=='intact' and (graph['nodes'],graph['cells'],graph['units'])==
          (d['nodes'],d['cells'],d['charge']),'graph hardware')
    output=c.vm.execute(graph['raw'],tuple(map(tuple,x)))
    check(output==h.evaluate(x,m),'physical readback')
    return output


def recent(prefix,channel,previous,labels):
    counts,_=vote(channel,labels)
    if previous is None:
        return counts
    delta,_=vote(channel[prefix:],labels[prefix:])
    expected=[[u+v for u,v in zip(a,b)] for a,b in zip(previous,delta)]
    check(counts==expected,'carried confusion')
    return expected


def reference(refs,key,n,conventional):
    suffix='' if n==16 else '-cold'
    if conventional:
        choice=refs['fit'][key]['arms']['rival'+suffix]
        w=choice['work']
        bill={k:w['search'][k] for k in ('mutations','accepted')}
        bill.update(moves=w['search']['coordinates'],visited=w['fits'],retained=w['retained'])
    else:
        choice=refs['joint'][key]['arms']['joint'+suffix]
        root=refs['real'][key]['log'][str(n)]
        answer=refs['joint'][key]['log'][str(n)]
        bill=dict(moves=root['moves'],invalid=root['invalid'],visited=root['fits'],
                  offers=answer.get('offers',0),retained=len(answer['bank']),prior=root['prior'])
    return {k:choice[k] for k in ('kind','jobs','raw','nodes','cells','units','edit')},bill


def validate_selection(t,method,n,graph,search,refs,digest):
    key=t['g'],t['k']
    solo=method=='incremental'
    check(search['origin']==digest and 0<search['retained']<=72 and search['visited']>=1 and
          search['moves']%24==0 and 0<=search['moves']<=2*20*64*24,'fit charges')
    if solo:
        check(0<=search['accepted']<=search['mutations']<=5*search['moves']//24 and
              search['retained']==min(72,search['visited']),'ordinary work')
    else:
        check(search['prior']==refs['real'][key]['log']['16']['prior'] and
              0<=search['invalid']<=5*search['moves']//24 and
              0<=search['offers']<=127*810,'guided work')
    if n in (16,32):
        obj,bill=reference(refs,key,n,solo)
        r.same([graph,search],[obj,dict(bill,origin=digest)],'earlier audited selection')
    elif not solo:
        fresh=refs['fresh'][key]['records'][str(n)]
        r.same([graph,search],[fresh['program']['graph'],fresh['search']],'same prefix reconstruction')


def call(t,method,n,old,item,refs):
    """Validate the actual decision. Raw bit error always uses the fixed commissioning code."""
    x,y=t['x'][:n],t['y'][:n]
    flip=y[0][0]
    prefix=r.digest([x,y])
    labels=b''.join(map(bytes,y))
    before=old['n'] if old else 0
    if old:
        prior=raw(old['graph'],x[:before])
        check(classification(prior,labels[:14*before],flip)==old['loss'],'prior error state')
    channel=raw(old['graph'],x[before:]) if old else b''
    subset=labels[14*before:] if old else b''
    reason,hit,checked=transition(method,old['loss'] if old else None,channel,subset,flip)
    graph=item['program']['graph']
    if hit:
        r.same(graph,old['graph'],'incumbent retained byte for byte')
        check(not item['search'],'unexpected hit search')
    else:
        validate_selection(t,method,n,graph,item['search'],refs,prefix)
    prediction=raw(graph,x)
    loss=classification(prediction,labels,flip)
    bins,head=vote(prediction,labels)
    program=dict(graph=graph,head=head)
    state=dict(graph=graph,n=n,loss=loss)
    if method=='incremental':
        state['bins']=recent(14*before,prediction,old['bins'] if hit else None,labels)
        check(state['bins']==bins and loss==bins[0][1-flip]+bins[1][flip],'integrated head')
    if method=='fresh':
        state=None
    code=r.canonical(program)
    record=dict(reply=r.digest(code),search=item['search'],loss=loss,hit=hit,checked=checked,
                stored=len(r.canonical(state)) if state else 0,send=len(code))
    r.same(program,item['program'],'graph and head')
    return state,record,reason


def work(events):
    counts=Counter()
    for data in events:
        bill=data['search']
        counts.update(steps=1,validations=data['checked'],hits=int(data['hit']),searches=int(bool(bill)))
        counts.update({k:v for k,v in bill.items() if k in
                     ('moves','invalid','mutations','accepted','visited','offers','retained')})
    return counts


def loop(t,goal,key,method,cadence,row,answers,refs,verified):
    times=WORKLOADS[cadence]
    check(row['sha']==t['sha'] and (row['method'],row['mode'])==(method,cadence) and
          set(row['records'])==set(answers)==set(map(str,times)),'workload')
    total=0.
    old=None
    outputs=[]
    measured=[]
    for i,n in enumerate(times):
        item=row['records'][str(n)]
        fee=item['cost']
        total+=fee['cpu']
        ok=eligible(fee,total,len(times),t['cost'])
        prefix=r.digest([t['x'][:n],t['y'][:n]])
        prices=dict(actions=n*16,tokens=n*14,replies=n*14,resets=n,orders=n)
        r.same([item['observed'],item['prices'],item['ok'],item['cumulative']],
               [prefix,prices,ok,total],'arrival price or eligibility')
        if method=='replay':
            # The reply graph and each recomputed intermediate reply are committed
            # by digest and must match the independently verified Retain trajectory.
            steps=verified['retain'][:i+1]
            expected=[v['record'] for v in steps]
            r.same(item['steps'],expected,'recomputed path')
            r.same(item['program'],steps[-1]['program'],'reset response')
            decision=dict(expected[-1],stored=0)
            reason=steps[-1]['reason']
            charges=work(expected)
        else:
            old,decision,reason=call(t,method,n,old,item,refs)
            charges=work([decision])
        r.same({k:item[k] for k in STEP},decision,'response, state, reuse and checks')
        if method=='cache':
            r.same(item['program'],verified['retain'][i]['program'],'cache identity')
        graph=item['program']['graph']
        paid=raw(graph,t['x'][:n])
        unseen=raw(graph,goal['x'])
        labels=b''.join(map(bytes,t['y'][:n]))
        truth=b''.join(map(bytes,goal['y']))
        expected=c.grade(graph['raw'],paid,unseen,labels,truth,ok)
        grade=answers[str(n)]
        c.verify(grade,expected)
        check(expected['head']==item['program']['head'],'served head')
        outputs.append(dict(record=decision,program=item['program'],reason=reason))
        measured.append(dict(n=n,q=expected['q'],ok=ok,train=expected['train_wrong'],
                 reply=decision['reply'],loss=decision['loss'],hit=decision['hit'],reason=reason,
                 equivalent=h.witness(h.model(graph['kind'],graph['jobs']),h.world(*key)[0]) is None,
                 deployed=h.model(graph['kind'],graph['jobs']),head=expected['head'],
                 stored=decision['stored'],sent=decision['send'],charges=charges,fee=fee,
                 grade=grade['cost'],cumulative=total))
    verified[method]=outputs
    return measured


def collect(root):
    tapes,meta=previous.histories(root,'two')
    goals,goal_meta=r.cases(root)
    refs={tag:r.read(root,tag+'-two') for tag in ('fit','real','joint')}
    grades=r.read(root,'service-results')
    units={}
    archives=dict(judge=r.digest(list(grades.values())),goals=goal_meta['sha'],purchases=meta['data'])
    for cadence in WORKLOADS:
        stores={m:r.read(root,'service-'+m+'-'+cadence) for m in METHODS}
        archives.update({cadence+'-'+k:r.digest(list(v.values())) for k,v in stores.items()})
        if cadence=='stream':
            refs['fresh']=stores['fresh']
        units[cadence]={m:{} for m in METHODS}
        for key,t in tapes.items():
            check(grades[key]['sha']==t['sha']==refs['fit'][key]['sha']==refs['real'][key]['sha']==
                 refs['joint'][key]['sha'] and set(grades[key]['results'])==set(WORKLOADS),
                 'shared history')
            answers=grades[key]['results'][cadence]
            check(set(answers)==set(METHODS),'all service methods')
            verified={}
            for method in METHODS:
                result=loop(t,goals[key],key,method,cadence,stores[method][key],
                            answers[method],refs,verified)
                units[cadence][method][key]=result
    return tapes,archives,units


def summarize(requests,buyer):
    flat=[s for rows in requests.values() for s in rows]
    fee=r.timing(v['fee'] for v in flat)
    work=Counter()
    for row in flat:
        work.update(row['charges'])
    per_law={}
    for law in h.CASES:
        stages={}
        panel=[requests[g,law] for g in h.GROUPS]
        for column in zip(*panel):
            stages[str(column[0]['n'])]=dict(
                equivalent=sum(v['equivalent'] for v in column),
                q=math.fsum(v['q'] for v in column)/8,
                under=sum(v['q']<.97 for v in column),
                hit=sum(v['hit'] for v in column),
                loss=sum(v['loss'] for v in column),
                errors=sum(v['train'] for v in column))
        per_law[law]=stages
    return dict(decisions=len(flat),work=work,by_law=per_law,reasons=Counter(v['reason'] for v in flat),
          cpu=fee['cpu'],timers=fee,judge=r.timing(v['grade'] for v in flat),
          combined=fee['cpu']+buyer,peak_state=max(v['stored'] for v in flat),
          outbound=sum(v['sent'] for v in flat),failed=sum(not v['ok'] for v in flat),
          misses=sum(v['q']<.97 for v in flat),
          peak_total=max(v[-1]['cumulative'] for v in requests.values()),
          sha=r.digest(list(requests.values())))


def same_function(left,right):
    return left['head']==right['head'] and h.witness(left['deployed'],right['deployed']) is None


def match(a,b,tapes):
    # Histories are the eight paired units. Each contributes five law variants.
    margins=[]
    fit=[]
    for g in h.GROUPS:
        use=math.fsum(tapes[g,k]['cost']['cpu'] for k in h.CASES)
        u,v=(math.fsum(t[g,k][-1]['cumulative'] for k in h.CASES) for t in (a,b))
        fit.append([u,v])
        margins.append(.9*(v+use)-(u+use))
    by_law={}
    for law in h.CASES:
        per_time={}
        for step in range(len(a[h.GROUPS[0],law])):
            pairs=[(a[g,law][step],b[g,law][step]) for g in h.GROUPS]
            diff=[x['q']-y['q'] for x,y in pairs]
            per_time[str(pairs[0][0]['n'])]=dict(delta=math.fsum(diff)/8,
                same=sum(x['reply']==y['reply'] for x,y in pairs),
                functions=sum(same_function(x,y) for x,y in pairs),
                losses=sum(d<-.005 for d in diff),worst=min(diff))
        by_law[law]=per_time
    return dict(margins=margins,total=math.fsum(margins),positive=sum(v>0 for v in margins),
             paired_fit=fit,by_law=by_law)


def report(root):
    tapes,archives,units=collect(root)
    buyer=r.timing(t['cost'] for t in tapes.values())
    out={}
    for cadence,record in units.items():
        summaries={m:summarize(v,buyer['cpu']) for m,v in record.items()}
        best=min(RIVALS,key=lambda m:summaries[m]['combined'])
        rivals={m:match(record['retain'],record[m],tapes) for m in RIVALS}
        out[cadence]=dict(methods=summaries,best=best,comparisons=rivals,
                 savings=1-summaries['retain']['combined']/summaries[best]['combined'])
    last={}
    for method in METHODS:
        streamed,once=[units[c][method] for c in WORKLOADS]
        last[method]=dict(functions=sum(same_function(streamed[key][-1],once[key][-1]) for key in tapes),
              equal=sum(streamed[key][-1]['reply']==once[key][-1]['reply'] for key in tapes),
              delta=math.fsum(streamed[key][-1]['q']-once[key][-1]['q'] for key in tapes)/40)
    continuation=Counter()
    saved=units['stream']
    for key in tapes:
        base=saved['fresh'][key]
        for current,recreated in zip(saved['retain'][key],base):
            if current['hit']:
                continuation.update(skipped=1,avoided_moves=recreated['charges']['moves'],
                    avoided_offers=recreated['charges']['offers'],
                    same_function=int(same_function(current,recreated)),
                    same_bytes=int(current['reply']==recreated['reply']))
    return dict(archives=archives,acquisition=buyer,reuse=continuation,billed_actions=sum(t['prices']['32']['actions']
                for t in tapes.values()),workloads=out,stream_final_vs_once=last,
                paired_quality_radius=2*math.sqrt(math.log(2*100000/.05)/(2*len(h.GROUPS))))


if __name__=='__main__':
    print(r.canonical(report(Path('reserve'))).decode())
