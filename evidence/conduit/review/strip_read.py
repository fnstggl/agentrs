"""Reconstruct new orders and updates using exact finite paths on the shorter lines."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import math
import numpy as np
from conduit.review import practice_read as p

check=p.check
N=p.SIZE
MODES=p.MODES


def paths(install):
    """Pack current and previous contacts into the low and high halves of an integer."""
    mapping,delay,_=install
    width=mapping.shape[1]
    depth=width//6
    terms=[]
    for track in range(3):
        for steps in product((0,1),repeat=depth):
            mask=0
            for layer,step in enumerate(steps):
                j=(track+sum(steps[:layer]))%3
                index=mapping[:,layer*6+j*2+step]+width*(layer<delay)
                mask=mask|(1<<index)
            terms.append(mask)
    terms=np.array(terms).T
    check((np.bitwise_count(terms)==depth).all() and
          np.all(np.diff(np.sort(terms,axis=1),axis=1)>0),'paths')
    return terms


def response(terms,width,flip,x):
    previous=np.pad(x[:,:-1],((0,0),(1,0)))
    joined=x|(previous<<width)
    contains=(joined[...,None]&terms[:,None,:])==terms[:,None,:]
    return contains.any(2).astype('i8')^flip[:,None]


def rewards(witness,width,i,j):
    # Frequency of each contact and of joint survival among the four pairs.
    singles=(((witness[...,None]>>np.arange(2*width))&1).sum(1)*1.5)
    a=(witness[:,:,None]>>i[:,None,:])&1
    b=(witness[:,:,None]>>j[:,None,:])&1
    return np.zeros((len(i),1)),singles,(a&b).sum(1)*9.0


def certify(witness,terms,width):
    # Each minimal successful two-frame word equals one entire route.
    check(np.all(np.bitwise_count(witness)==width//6),'minimal size')
    check(np.all((witness[...,None]==terms[:,None,:]).sum(2)==1),'minimal matching path')
    # Separately remove every remaining bit in turn.
    v=witness[...,None]&~(1<<np.arange(2*width))
    survives=((v[...,None]&terms[:,None,None,:])==terms[:,None,None,:]).any(3)
    check(np.array_equal(survives,v==witness[...,None]),'deletion test')


def trajectory(g,start,d,terms,flip,silent,i,j,stats):
    draws=p.rng(312195,g,start).random((N,4,2*d))
    schedule=draws.argsort(axis=2,kind='stable')
    check(np.array_equal(np.sort(schedule,axis=2),np.broadcast_to(np.arange(2*d),draws.shape)),
          'permutation')
    mask=(1<<d)-1
    before=np.full((N,4),(1<<(2*d))-1)
    trace=[]
    for tick in range(1+2*d):
        if tick:
            bit=1<<schedule[...,tick-1]
            check(np.all(before&bit),'already tested')
            proposal=before&~bit
        else:
            proposal=before
        request=np.empty((N,8),dtype=np.int64)
        request[:,0::2]=proposal>>d
        request[:,1::2]=proposal&mask
        answers=response(terms,d,flip,request)
        trace.extend([request,answers])
        take=(answers[:,1::2]^silent[:,None]).astype(bool)
        if tick==0:
            check(take.all(),'all open')
        else:
            stats['restored_after_failure']+=int((~take).sum())
            stats['left_deleted']+=int(take.sum())
        before=np.where(take,proposal,before)
    certify(before,terms,d)
    terminal=np.stack((before>>d,before&mask),axis=-1)
    reward=rewards(before,d,i,j)
    check(np.all(reward[1].sum(1)==d),'single mass')
    stats['witnesses']+=before.size
    stats['unique_in_four']+=sum(len(set(row)) for row in before)
    stats['orders']+=N*len(trace)//2
    stats['prior_orders_replayed']+=16*N
    stats['pair_offers']+=i.size
    stats['unique_unordered_offers']+=sum(len(set(v)) for v in p.pair_id(i,j,d))
    stats['pair_counted_in_draws']+=int(reward[2].sum()/9)
    stats['pair_positive']+=int(np.count_nonzero(reward[2]))
    return reward,terminal,p.seal(*trace)


def snapshot(folder,g,n,previous,entries,states,saved):
    data=(folder/str(g)/f'{n}.json').read_bytes()
    record=json.loads(data)
    check(p.canon(record)==data and record['prev']==previous and
          (record['g'],record['n'])==(g,n) and record['logs']==entries,'checkpoint')
    check(set(record['src'])==set(MODES),'mode coverage')
    for name,state in states.items():
        for terms,known in zip(state,record['src'][name],strict=True):
            check(p.seal(*terms)==p.seal(*known),('full Adam state',g,n,name))
    if n==100:
        for pos,(features,t) in saved.items():
            x,y=record['memory'][str(pos)]
            check(p.seal(*features,*t)==p.seal(*x,*y),'rehearsal')
    return sha256(data).hexdigest()


def association_rows(labels,predictions,old,old_target,features,indices,d,terms):
    i,j=indices
    # These predictions are fixed before the new thinning replies.
    a=predictions['true'][1]
    pick=np.arange(len(i))[:,None]
    lhs=a[pick,i]
    rhs=a[pick,j]
    columns={'survival':predictions['true'][2],
             'product':lhs*rhs,
             'rehearsal':predictions['repeat'][2],
             'shift':predictions['shift'][2],
             'prior_forecast':old[2]/d,
             'prior_absolute':abs(old[2])/d,
             'support_parity':features[2][:,:,25]/4,
             'paid_parity':old_target[2]/d,
             'paid_absolute':abs(old_target[2])/d}
    # Hidden support is used only to stratify subsequent measurements.
    present=np.bitwise_or.reduce(terms,axis=1)[:,None]
    timed=((present>>i)&(present>>j)&1)!=0
    pair=(1<<i)|(1<<j)
    compatible=((terms[:,:,None]&pair[:,None,:])==pair[:,None,:]).any(1)
    check(np.all(compatible<=timed) and not np.any(labels[2][~compatible]),'role')
    keys=p.pair_id(i,j,d)
    fresh=np.zeros_like(keys,dtype=bool)
    for j,row in enumerate(keys):
        fresh[j,np.unique(row,return_index=True)[1]]=True
    return columns,labels[2]/36,timed,compatible,fresh


def history(record,old,folder):
    g=record['g']
    rows=record['log']
    check(g==old['g'] and [r['start'] for r in rows]==list(range(0,1000,N)),'roster')
    states={m:p.initial(g) for m in MODES}
    prev_state=p.initial(g)
    memory={}
    stats=Counter()
    prev=None
    diagnostic=[]
    def weights():
        return {m:p.seal(*state[0]) for m,state in states.items()}
    check(set(record['snapshots'])=={'0','100','1000'} and weights()==record['snapshots']['0'],'initial')
    for b,row in enumerate(rows):
        prior=old['log'][b]
        start=b*N
        install=p.source(g,start)
        d=install[0].shape[1]
        check(row['d']==d==prior['d'] and d in (18,24) and start==prior['start'],'layer')
        stats['devices_d'+str(d)]+=N
        x,y=p.support(g,start,install,stats)
        check(p.seal(x,y)==row['support'],'support')
        terms=paths(install)
        flip=install[2]
        silent=y[:,0,0]
        check(np.array_equal(flip,silent),'flip')
        # Every support observation checked by explicit route enumeration.
        check(all(np.array_equal(response(terms,d,flip,x[:,k]),y[:,k]) for k in range(16)),
              'support responses')
        ij=p.pair_draw(p.rng(70098,g,start),d,(N,64))
        f=p.features(x,y,d,*ij)
        check(p.seal(*ij,*f)==row['inputs'],'generator features')
        predicted={m:p.forward(f,state[0])[0] for m,state in states.items()}
        earlier=p.forward(f,prev_state[0])[0]
        check(p.seal(*predicted['true'])==row['forecast'] and
              p.seal(*earlier)==prior['forecast'],'pre-credit')
        stats['forecasts']+=sum(item.size for item in predicted['true'])
        # The current and earlier terminal procedures use the same support.
        t,terminal,tape=trajectory(g,start,d,terms,flip,silent,*ij,stats)
        check(tape==row['tape'] and terminal.tolist()==row['terminal'] and
              p.seal(terminal,*t)==row['binding'],'settled credit')
        u,v=p.payoff(g,start,install,ij,Counter())
        marginal=p.credit(u,v,d,*ij,y[:,:1,:1])
        check(p.seal(x,y,u,v)==prior['tape'] and p.seal(*ij,*f,*marginal)==prior['binding'],
              'earlier support and labels')
        if start<100:
            memory[start]=(f,t)
        check(set(row['mode'])==set(MODES),'updates')
        for name,state in [('earlier',prev_state),*states.items()]:
            data,target=f,t
            measured=row if name!='earlier' else prior
            action=name if name!='earlier' else 'true'
            if name=='earlier':
                target=marginal
            if name=='repeat':
                data,target=memory[start%100]
            if name=='shift':
                target=tuple(arg[np.arange(N)-1] for arg in t)
            metrics=measured['mode'][action]
            for j in (0,1):
                check(p.advance(data,target,state,b*2+j+1)==metrics['loss'][j],
                      ('loss',g,start,name,j))
            check(p.seal(*state[0])==metrics['weights'],('weights',g,start,name))
            stats['earlier_replayed_steps' if name=='earlier' else 'new_steps']+=2
        if start>=100:
            diagnostic.append(association_rows(t,predicted,earlier,marginal,f,ij,d,terms))
        n=start+N
        if str(n) in record['snapshots']:
            check(record['snapshots'][str(n)]==weights(),'model release')
        if folder and n%100==0:
            prev=snapshot(folder,g,n,prev,rows[b-4:b+1],states,memory)
            stats['checkpoints']+=1
    check(stats['restored_after_failure']==stats['devices_d18']*12+stats['devices_d24']*16,
          'necessary contacts')
    check(record['replayed']==stats['prior_orders_replayed']==16000 and
          [record[k] for k in ('orders','moves','replies','bits')]==
          [stats['orders']*u for u in (1,26,8,240)],'bill')
    return stats,diagnostic


def centered(data,mask):
    a=np.where(mask,data,0.)
    z=a.sum(axis=1,keepdims=True)/mask.sum(axis=1,keepdims=True)
    return np.where(mask,a-z,0.)


def association(data):
    # First occurrence per unordered pair. Ties receive the mean response
    # among all maximum-scoring pairs, not a favorable choice.
    names=list(data[0][0])
    score={k:np.vstack([v[0][k] for v in data]) for k in names}
    observed,timed,compatible,unique=[np.vstack([v[i] for v in data]) for i in range(1,5)]
    def metric(raw,mask,y,allowed):
        x=centered(raw,mask)
        def corr(target):
            d=centered(target,mask)
            return float(np.sum(d*x)/np.sqrt(np.sum(d*d)*np.sum(x*x)))
        select=mask&(raw==np.where(mask,raw,-np.inf).max(axis=1,keepdims=True))
        def top(values):
            return float(np.mean((values*select).sum(1)/select.sum(1)))
        return dict(correlation=corr(y),at1=top(y),path_correlation=corr(allowed),path_at1=top(allowed))
    result={}
    for label,valid in (('full',unique),('timed',unique&timed)):
        include=valid.sum(1)>=2
        scope=valid[include]
        values=observed[include]
        legal=compatible[include]
        def average(x):
            return float(np.mean((x*scope).sum(1)/scope.sum(1)))
        result[label]=dict(devices=int(include.sum()),pairs=int(scope.sum()),mean=average(values),
                           path=average(legal),counts=int(np.count_nonzero(values*scope)),
                           models={k:metric(x[include],scope,values,legal) for k,x in score.items()})
    return result


def billing(data):
    phases=defaultdict(list)
    for group in data:
        for row in group['log']:
            for method in MODES:
                phases[method].append(row['mode'][method]['cost'])
            for stage in ('cost','fc','settle'):
                phases[stage].append(row[stage])
    out={}
    for stage,fees in phases.items():
        check(len(fees)==400 and all(set(v)=={'cpu','wall','kib'} and v['kib']>0 and
              all(math.isfinite(x) and x>=0 for x in v.values()) for v in fees),'training time')
        out[stage]=dict(cpu=math.fsum(x['cpu'] for x in fees),
                        wall=math.fsum(x['wall'] for x in fees),peak=max(x['kib'] for x in fees))
    return out


def run(root,folder):
    archive=p.load(root/'deletion.json.gz')
    original=p.load(root/'practice.json.gz')
    devices=[]
    stats=Counter()
    by_group=[]
    for a,b in zip(archive,original,strict=True):
        measured,sample=history(a,b,folder)
        stats.update(measured)
        devices.extend(sample)
        panel=association(sample)
        def cut(key):
            scores=panel[key]['models']
            return [scores[name]['correlation'] for name in
                    ('survival','product','prior_forecast','paid_parity','shift')]
        by_group.append(dict(g=a['g'],orders=measured['orders'],full=cut('full'),timed=cut('timed')))
    charges={name:sum(r[name] for r in archive) for name in ('orders','moves','bits','replies','replayed')}
    return dict(archive=sha256(p.canon(archive)).hexdigest(),charges=charges,counts=stats,
                telemetry=billing(archive),groups=by_group,prequential=association(devices))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--checkpoints',type=Path)
    args=parser.parse_args()
    folder=args.checkpoints or args.root.parent/'work/.cache/conduit/deletion'
    print(p.canon(run(args.root,folder)).decode())
