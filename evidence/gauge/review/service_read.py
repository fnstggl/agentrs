"""Independent cumulative serving, D01 and fresh-draw grade readback."""
from collections import Counter,defaultdict
import sys
import numpy as np
from gauge.review import gauge_source as a, gauge_vm as vm, induct_state as state
from gauge.review import preserve_bank as bank, preserve_read as deploy
if __package__:
    from . import service_slots as slots
else:
    import service_slots as slots

METHODS = ('fresh','incremental','retained','erased','memo','whole')
STREAMS = dict(several=(4,8,16,32),final=(32,))
check = a.check


def add(previous,fee):
    a.cost(previous)
    a.cost(fee)
    return dict(cpu=previous['cpu']+fee['cpu'],wall=previous['wall']+fee['wall'],
                kib=max(previous['kib'],fee['kib']))


def eligible(earlier,fee,size):
    return earlier and a.cost(fee,5) and 0<=size<=2**20


def choose(terms,x,y,out,theta):
    offer,ids = bank.bank(terms)
    j = out['edit']
    check(isinstance(j,int) and j in ids and out['nominated']==len(ids),'candidate membership')
    z = bank.all_states(offer,x)
    if theta is not None:
        fields,_,_ = bank.columns(offer,ids,np.asarray(x),np.asarray(y),z)
        logits = bank.scores(fields,theta)
        check(a.sha(logits.tobytes())==out['scores'] and ids[logits[ids].argmax()]==j,'selected edit')
    v = out['program']
    table = deploy.transition(v,offer[j],1)
    _,_,p,c = deploy.first.functions()
    raw = v['raw'].replace('@product@',p).replace('@curve@',c)
    body = a.canonical([raw,out['head']])
    check((out['bytes'],out['delivery'])==(len(body),a.sha(body)),'delivery bytes')
    train = vm.execute(table,x)
    check(np.array_equal(train,z[j]),'arithmetic')
    return train,table


def evaluate(c,grading,goal,ref,tape,n,record,train,table,counts):
    eps = np.abs(np.subtract(c['continuous'],ref['continuous']))
    metadata = dict(maximum=float(eps.max()),differing=int(np.count_nonzero(eps)),sha=c['delivery'],
        cpu=c['cumulative']['cpu'],edit_match=c['edit']==ref['edit'],score_match=c['scores']==ref['scores'])
    check({k:grading[k] for k in metadata}==metadata,'discrepancy reporting')
    check(c['delivery']==ref['delivery'] and c['features']==ref['features'] and
          c['head']==grading['head'],'delivered result')
    fields = {k:v for k,v in grading.items() if k not in metadata}
    # Only the aggregate charge for the whole diagnostic grade is archived.
    vm.grade(dict(fields,cost=record['cost'],artifact=c['program']['sha']),train,
        vm.execute(table,goal['x']),np.asarray(tape['y'][:n]),goal,c['ok'],counts)
    counts.update(bytes=c['bytes'],failures=int(not c['ok']),below95=int(grading['q']<.95),
          changed_scalars=metadata['differing'],changed_rows=int(eps.max()>0),
          changed_edit=int(not metadata['edit_match']),changed_scores=int(not metadata['score_match']))
    counts['max_delta'] = max(counts['max_delta'],metadata['maximum'])
    counts['max_storage'] = max(counts['max_storage'],c['storage'])


def stream(t,group,name,m,run,grade,ref,locked,goal,fee,theta,counts):
    model,selector = theta
    priors = [state.fingerprint(group,'live'),bank.records()[group]['methods']['both']['net']]
    deadlines = STREAMS[name]
    check(run['priors']==priors and set(run['rows'])==set(grade)==set(map(str,deadlines)),'stream')
    cache = slots.Replay(m,model)
    cumulative = run['load']
    passed = a.cost(cumulative,5)
    counts['streams'] += 1
    for n in deadlines:
        x,y = t['x'][:n],t['y'][:n]
        row = run['rows'][str(n)]
        proposal = cache.step(x,y,row,counts)
        if m in slots.SLOTS:
            counts['saved_at_'+str(n)] += row['skipped']
        train,table = choose(proposal,x,y,row,selector)
        cumulative = add(cumulative,row['cost'])
        passed = eligible(passed,cumulative,row['storage'])
        check(cumulative==row['cumulative'] and row['ok']==(passed and a.cost(t['cost'],10)),'caps')
        if n>=16:
            arm = locked['arms']['both'+('-cold' if n==32 else '')]
            check((row['program']['sha'],row['edit'])==(arm['sha'],arm['chosen']),'prior commitment')
            counts['locked'] += 1
        evaluate(row,grade[str(n)],goal,ref[str(n)],t,n,fee,train,table,counts)
    for unit in cumulative:
        counts['max_'+unit] = max(counts['max_'+unit],cumulative[unit])
    return [run['load']['cpu'],cumulative['cpu'],sum(r['cost']['cpu'] for r in run['rows'].values())]


def compare(observations):
    # Values in input shape [history,method,(load,full CPU,request-only CPU)].
    d = np.array(observations)
    check(d.shape==(8,len(METHODS),3) and (d>0).all(),'paired histories')
    i = METHODS.index('retained')
    full = d[:,:,1]
    ratio = full[:,i,None]/full
    return dict(mean_cpu=full.mean(0).tolist(),mean_load=d[:,:,0].mean(0).tolist(),
                mean_answers=d[:,:,2].mean(0).tolist(),median_fraction=np.median(ratio,0).tolist(),
                pooled_fraction=(full[:,i].sum()/full.sum(0)).tolist(),
                faster=(ratio<1).sum(0).tolist(),saved20=(ratio<=.8).sum(0).tolist(),
                retained_vs_erased=ratio[:,METHODS.index('erased')].tolist())


def panel(b,goals,models):
    tapes,services,judged,locked = [a.read(k+'-'+b) for k in ('tapes','service','delivery','preserve')]
    counters = {s:defaultdict(Counter) for s in STREAMS}
    costs,quality,buyers = defaultdict(list),defaultdict(list),defaultdict(list)
    for t,z,q,o,g in zip(tapes,services,judged,locked,goals,strict=True):
        h,k = t['g']-478100,t['k']
        check(t['sha']==z['sha']==q['sha']==o['sha']==a.sha([t['x'],t['y']]),'tape binding')
        check(t['prices']=={str(n):a.bill(n) for n in (16,32)} and len(t['x'])==len(t['y'])==32,'prices')
        env = a.hidden(t['g'],k)
        seeds = a.stream(t['g']+100000).random((32,8))
        check(t['y']==[a.reply(env,w,u) for w,u in zip(t['x'],seeds,strict=True)],'recorded observations')
        a.cost(t['cost'])
        buyers[k].append(t['cost']['cpu'])
        a.cost(q['cost'])
        check(set(z['runs'])==set(q['marks'])==set(STREAMS),'request families')
        ref = z['runs']['several']['runs']['fresh']['rows']
        for name,deadlines in STREAMS.items():
            r = z['runs'][name]
            pos = (h+(3 if name=='final' else 0))%len(METHODS)
            check(r['order']==list(METHODS[pos:]+METHODS[:pos]) and
                  set(r['runs'])==set(q['marks'][name])==set(METHODS),'rotation')
            observed = []
            for m in METHODS:
                observed.append(stream(t,h,name,m,r['runs'][m],q['marks'][name][m],ref,o,g,
                                       q,models[h],counters[name][m]))
            costs[name,k].append(observed)
            quality[name,k].append([[q['marks'][name][m][str(n)]['q'] for n in deadlines] for m in METHODS])
    price,score = {},{}
    for key,values in costs.items():
        s,k = key
        price.setdefault(s,{})[k] = compare(values)
        u = np.array(quality[key])
        score.setdefault(s,{})[k] = dict(mean=u[:,2,:].mean(0).tolist(),
              same=bool(np.equal(u,u[:,2:3,:]).all()),minima=u[:,2,:].min(0).tolist(),
              passes=(u[:,2,:]>=.95).sum(0).tolist())
    return dict(service=a.sha(services),delivery=a.sha(judged),buyer=a.sha(tapes),counts=counters,
                buyer_cpu_mean={k:float(np.mean(x)) for k,x in buyers.items()},prices=price,quality=score)


if __name__=='__main__':
    bank.torch.set_num_threads(1)
    bank.torch.use_deterministic_algorithms(True)
    check(sys.argv[1:] in ([],['archive']),'optional archive')
    models = [(state.load(state.ROOT,h,'live')[0],bank.load(bank.ROOT,h)['both'])
              if len(sys.argv)==1 else (None,None) for h in range(8)]
    a.goals()
    held = a.read('goals')
    print(a.canonical(dict(methods=METHODS,deadlines=STREAMS,
                           panels={b:panel(b,held,models) for b in ('horizon','info')})).decode())
