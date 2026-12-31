"""Six decision histories, read-only from archives and frozen weights."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch
from torch.nn import functional as F
from gauge.review import gauge_source as src, gauge_read as prior, returns_review as r

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
check,sha = src.check,src.sha
POLICIES = ('horizon','myopic','blind','scrambled','joint','variance')
MENU = np.array([[prior.order(t,j) for t in prior.KEYS] for j in range(8)],np.int16)
D = Path('work/.cache/gauge')


@lru_cache(None)
def read(label):
    return json.loads(gzip.decompress((src.FOLDER/(label+'.json.gz')).read_bytes()))


@lru_cache(10)
def weights(g,m):
    path = 'ranking' if m=='both' else 'action'
    rec = read(path)[g]
    check(rec['group']==g, 'model group')
    ref = rec['methods'][m] if m=='both' else rec['arms'][m]
    with np.load(D/path/(str(g)+'-'+m+'.npz'),allow_pickle=False) as pack:
        ds = dict(pack)
    center,scale = ds.pop('mu'),ds.pop('sd')
    fingerprint = r.digest(ds)
    seal = sha(center.tobytes()+scale.tobytes())
    check(fingerprint==ref['net' if m=='both' else 'sha'] and
          seal==ref['scaling' if m=='both' else 'normalization'],'checkpoint')
    width = 67 if m=='both' else 16 if m=='blind' else 40
    check(center.shape==scale.shape==(width,) and np.all(scale>0),'normalization')
    return {k:torch.from_numpy(v) for k,v in ds.items()},center,scale,fingerprint


def models(g,m):
    if m=='joint':
        return {},None
    seal,base = r.load_prior(D,g,read('training-live'))
    selector = weights(g,'both')
    actor = None if m=='variance' else weights(g,m)
    return dict(prior=seal,selector=selector[3],policy=actor[3] if actor else None),(base,selector,actor)


def network(model,f,selector=False):
    d,mu,sd,_ = model
    bound = 8 if selector else 6
    a = np.clip((f[...,:len(mu)]-mu)/sd,-bound,bound)
    def layer(i,t):
        return F.linear(t,d[str(i)+'.weight'],d[str(i)+'.bias'])
    initial = layer(0,torch.from_numpy(a))
    if selector:
        pred = layer(4,F.silu(layer(2,F.silu(initial))))
    else:
        pred = layer(2,torch.tanh(initial))/100
    return pred.reshape(-1).numpy()


def geometry(x,offers):
    n = len(x)
    j = (n-2)%8
    selected = x//4==j
    # These are the only 16 features used for blind policy scores.
    common = np.array([n/32,selected.sum()/32,(selected & ((x&2)>0)).mean(),
                       (selected & ((x&1)>0)).mean()])
    s = 2.*(offers&1)-1
    alt = (offers&2)!=0
    ref = offers>=32
    repeated = np.diff(s,axis=-1)==0
    pattern = [s,alt,ref,s*alt,s*ref,repeated,alt[:,1:]!=alt[:,:-1],alt[:,1:]&repeated]
    columns = [v.mean(1) for v in pattern]+[s[:,0],s[:,7],alt[:,0],alt[:,7]]
    return np.column_stack([np.tile(common,(len(offers),1)),*columns])


def describe(x,y,offers,bank,valid,head,scores,live):
    z = r.simulate(bank,offers[None])
    p = r.estimate(head,z)[0]
    q = p[live]
    mask = valid[0]
    w = mask/mask.sum()
    def integrate(a,weight=w):
        return (a*weight[:,None,None]).sum(0)
    center = integrate(p)
    var = integrate(np.square(p-center))
    soft = np.exp(scores-scores.max())*mask
    ranked = integrate(p,soft/soft.sum())
    second = (offers&2)!=0
    sign = 2.*(offers&1)-1
    # Preserve precision until the final binary32 feature buffer.
    arrays = [var, None, var*second, var*(offers>=32), abs(q-center),
              abs(ranked-center), abs(ranked-q), q, abs(q-.5), abs(np.diff(q,axis=1)),
              (q-.5)*sign, abs(center-.5), (center-.5)*sign, abs(center-.5)*second]
    varied = [v.mean(1) if v is not None else var.max(1) for v in arrays]
    here = (x//4)==((len(x)-2)%8)
    f = (x&2)!=0
    votes = np.where((x&1)==y,1,-1)
    local = [(here*a).sum()/(here.sum()+1) for a in (votes,f*votes,(~f)*votes,y)]
    a,b = head[0,live]
    fixed = [scores.max(),scores.std(),a,abs(b),*local,y.mean(),mask.mean()]
    data = np.column_stack([geometry(x,offers), *varied, np.tile(fixed,(16,1))])
    return data.astype(np.float32),q,var.mean(1)


def propose(m,model,x,y,stats=None):
    # Accept only the observed prefix and public model bundle.
    params,selector,actor = model
    a,b = np.array([x],np.int16),np.array([y],np.int8)
    words = MENU[(len(x)-2)%8]
    raw = r.frozen(params,a,b)
    bank,first = r.variants(raw)
    valid = first==np.arange(72)
    z = r.simulate(bank,a)
    head,ll = r.byte_calibration(z,b)
    if stats is not None:
        alt,altll = r.calibrate(z,b)
        check(np.max(abs(alt-head))<5.e-13 and np.max(abs(altll-ll))<5.e-13,'calibration')
        stats['near_zero_slope'] += int((valid & (abs(head[:,:,1])<1.e-12)).sum())
        stats['sign_rounding'] += int((valid & ((head[:,:,1]<0)!=(alt[:,:,1]<0))).sum())
    descriptors = r.fields(bank,valid,a,b,z,head,ll)
    scores = network(selector,descriptors,True)
    permitted = np.flatnonzero(valid[0])
    live = int(permitted[np.argmax(scores[permitted])])
    values,q,var = describe(a[0],b[0],words,bank,valid,head,scores,live)
    score = var if m=='variance' else network(actor,values[None])
    info = dict(graph=bank[0,live].tolist(),edit=live,valid=len(permitted),
                bank=sha(bank.tobytes()),ranking=sha(scores.tobytes()),evidence=sha(values.tobytes()))
    if stats is not None:
        stats['eligible_edits'] += len(permitted)
        stats['masked_max'] += int(not valid[0,scores.argmax()])
    return score,q,info


@lru_cache(1)
def terms():
    bank,p,_,noise,_ = prior.menu()
    prob = p.reshape(16,144,8)
    # Lexicographic reply order for binary64 tie resolution.
    bits = (np.arange(256)[:,None] >> np.arange(7,-1,-1)) & 1
    likelihood = np.ones((16,144,256))
    for i in range(8):
        a = prob[:,:,i,None]
        likelihood *= np.where(bits[:,i],a,1-a)
    return bank,prob,noise.T.copy(),likelihood


def exact(state,j,stats=None):
    # Integer local factors yield the predictive 256-outcome law. Compare
    # it with the operational floating state used by both digest and ties.
    _,prob,noise,likelihood = terms()
    flat = (state.mass[:,:,None]*state.gains[j]).reshape(1,1,144)
    mixture = np.matmul(flat,likelihood)[:,0]
    values = np.sum(-mixture*np.log(mixture),1)-noise@flat.ravel()
    prediction = (flat@prob)[:,0]
    if stats is not None:
        pred,tick,joint = prior.lookup(state.check())
        check(abs(joint[j]-values).max()<1.e-12 and
              abs(pred[j]-prediction).max()<1.e-12, 'integer-conditioned utility')
        stats['joint_multiple_within_1e-12'] += int((values.max()-values<1.e-12).sum()>1)
        stats['integer_argmax_disagrees'] += int(joint[j].argmax()!=values.argmax())
        stats['tick_argmax_disagrees'] += int(tick[j].argmax()!=values.argmax())
    return values,prediction,dict(state=state.lock())


def observe(state,n,j,action,answer):
    num = prior.probabilities(str(n+4)*8) if n<2 else terms()[0][action]
    state.observe(j,num,answer)


def event(history, offer, words, point, details):
    x,y = history
    return dict(context=sha([x,y]),word=words,offer=offer,prediction=point,detail=details)


def verify_message(prior_message, computed):
    if prior_message != computed:
        left,right = prior_message['detail'],computed['detail']
        fields = [k for k,v in left.items() if right.get(k)!=v]
        discrepancy = max([abs(a-b) for a,b in zip(left.get('values',[]),right.get('values',[]))] or [0])
        raise ValueError(('pre-answer message',fields,discrepancy))
    check(src.canonical(prior_message)==src.canonical(computed),'typed message')


def replay(m,model,row,repeat,stats,prefixes):
    g,k = row['g'],row['k']
    y = []
    x = []
    main = prior.Weights() if m=='joint' else None
    zero = prior.Weights() if m=='joint' else None
    # The observer owns the seed and calibration. Only bits from completed
    # orders are appended to the policy input after verifying each commitment.
    env = src.hidden(g,k)
    noise = src.stream(g+100000).random((32,8))
    seals,actions = [],[]
    check(len(row['orders'])==len(row['x'])==len(row['y'])==32, 'coverage')
    for n,record in enumerate(row['orders']):
        j = (n-2)%8 if n>=2 else 0
        if n<6:
            action = None if n<2 else 10
            w = src.OPEN[n] if n<2 else MENU[j,action].tolist()
            point = [.5]*8
            detail = {}
        else:
            section = prefixes['early' if n<16 else 'late']
            if m=='joint':
                v,p,detail = exact(main,j,stats)
                alt,fake,_ = exact(zero,j)
            else:
                v,p,detail = propose(m,model,x,y,stats)
                alt,fake,_ = propose(m,model,x,[[0]*8 for _ in x])
                if m=='blind':
                    public = geometry(np.array(x),MENU[j]).astype('f4')
                    geometry_score = network(model[2],public[None])
                    check(np.array_equal(v,geometry_score) and np.array_equal(alt,v),'blind inputs')
            action = int(v.argmax())
            w = MENU[j,action].tolist()
            point = p[action].tolist()
            detail.update(values=v.tolist(),menu=sha(MENU[j].tolist()))
            section['choices'] += 1
            section['repeated_order'] += int(w in x)
            section['ties'] += int((v==v[action]).sum()>1)
            section['zero_bits_other_choice'] += int(action!=alt.argmax())
            section['zero_bits_other_scores'] += int(not np.array_equal(v,alt))
            section['zero_bits_other_forecast'] += int(not np.array_equal(p[action],fake[action]))
            section['scores'] += len(v)
        src.legal(w)
        check(all(0<=z<=1 for z in point) and len(point)==8,'predictions')
        msg = event((x,y),action,w,point,detail)
        try:
            verify_message(record['message'],msg)
        except ValueError as e:
            raise ValueError((m,g,k,n,str(e))) from e
        lock = sha(msg)
        check(record['seal']==lock and row['x'][n]==w,'commitment')
        resp = src.reply(env,w,noise[n])
        check(row['y'][n]==resp and record['reply']==sha(resp),'sensor')
        if m=='joint':
            observe(main,n,j,action,resp)
            observe(zero,n,j,action,[0]*8)
        y.append(resp)
        x.append(w)
        seals.append(lock)
        actions.append(action)
    if m=='joint':
        main.check()
    check(row['prices']=={str(a):src.bill(a) for a in (16,32)},'bill')
    check(sha([x,y])==row['sha']==repeat['sha'],'tape')
    payload = {name:row[name] for name in ('x','y','orders','models','prices','sha')}
    check(sha(payload)==repeat['seal'] and repeat['actions']==0,'recorded replay')
    stats['within'] += int(src.cost(row['cost'],10))
    src.cost(repeat['cost'])
    stats['orders'] += len(x)
    stats['action_units'] += src.bill(32)['actions']
    stats['observations'] += len(y)*8
    return actions,seals


def fees(records):
    return dict(cpu=sum(t['cost']['cpu'] for t in records),
                wall=sum(t['cost']['wall'] for t in records),
                peak_kib=max(t['cost']['kib'] for t in records),
                peak_cpu=max(t['cost']['cpu'] for t in records))


def audit(m):
    orders = src.read('tapes-'+m)
    checks = src.read('check-'+m)
    commitments,choices = [],[]
    stats = Counter()
    parts = dict(early=Counter(),late=Counter())
    for i,(record,again) in enumerate(zip(orders,checks,strict=True)):
        if i%5==0:
            stamps,model = models(i//5,m)
        check(stamps==record['models'],'frozen assignment')
        actions,seals = replay(m,model,record,again,stats,parts)
        commitments.append(seals)
        choices.append(actions)
    for i in range(0,len(orders),5):
        # The same group receives the same weights. Compare paired trajectories
        # only up to the first different order, when all design prefixes match.
        labels = list(zip(*choices[i:i+5]))
        split = next((j+1 for j,a in enumerate(labels) if len(set(a))>1),None)
        if m=='blind':
            check(split is None,'blind varies across paired histories')
        stats['groups_with_choice_difference'] += int(split is not None)
    return dict(counts=stats,by_position=parts,receipts=sha(commitments),choices=sha(choices),
                acquisition=fees(orders),replay=fees(checks))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('methods',nargs='*')
    parser.add_argument('--cache',default=str(D),type=Path)
    a = parser.parse_args()
    D = a.cache
    study = {}
    for m in a.methods or POLICIES:
        check(m in POLICIES,'policy')
        study[m] = audit(m)
    print(json.dumps(study,sort_keys=True,separators=(',',':')))
