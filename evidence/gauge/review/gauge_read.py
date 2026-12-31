"""Paid prefix interrogation, with exact integer conditioning and separate float commitments."""
from collections import Counter
from functools import lru_cache
import numpy as np
if __package__:
    from . import gauge_source as src
else:
    import gauge_source as src

check,sha = src.check,src.sha
# The investigator's public order dictionary, encoded as local digits.
KEYS = ['11111111','00000000','33333333','22222222','10101010','32323232',
        '50505050','51515151','52525252','53535353','41325023','55000111',
        '40233512','01353201','24113333','35002222']
SCHEDULE = (11,10,12,13)


def order(key,j):
    return [4*(8 if c>=4 else j)+c%4 for c in map(int,key)]


def probabilities(key):
    words = order(key,0)
    # Shape: shared family, shared calibration, local gain, position.
    return np.array([[[[32*a+b*z for z in src.states(words,(v,)*8+(4,),r,f)]
                       for v in src.GAINS] for a,b in src.CAL] for r,f in src.MECHANISMS],np.int64)


def entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


@lru_cache(1)
def menu():
    bank = np.array([probabilities(k) for k in KEYS])
    p = bank/3200
    mean = p.transpose(1,2,3,0,4).copy().reshape(144,-1)
    noise = entropy(p).sum(-1).reshape(len(KEYS),144).T.copy()
    # Exact tick-vector distribution given one hypothesis, for the dependence diagnostic.
    outcomes = np.arange(256)[:,None]>>np.arange(8)&1
    joint = np.prod(np.where(outcomes,p.reshape(-1,1,8),1-p.reshape(-1,1,8)),axis=2)
    check(np.allclose(joint.sum(1),1,rtol=0,atol=1.e-14),'vector law')
    return bank,p,mean,noise,joint.reshape(len(KEYS),144,-1).transpose(1,0,2).copy().reshape(144,-1)


class Weights:
    """Retain integer local likelihood factors, with a binary64 copy for receipt hashes."""
    def __init__(self):
        self.h = np.full((8,6,6,4),1,dtype=object)
        self.h[:,5] = [0,0,0,4]
        self.gains = np.asarray(self.h,dtype=float)/4
        self.mass = np.repeat((src.RELATIVE/10/6)[:,None],6,axis=1)
        self.steps = 0

    def lock(self):
        return sha(self.mass.tobytes()+self.gains.tobytes())

    def observe(self,j,numer,response):
        bits = np.asarray(response)
        factor = np.where(bits,numer,3200-numer)
        self.h[j] *= factor.astype(object).prod(axis=-1)
        self.steps += 1
        # Reproduce binary64 state representation to bind recorded digest fields.
        p = numer/3200
        f = self.gains[j]*np.where(bits,p,1-p).prod(axis=-1)
        normalization = f.sum(axis=-1)
        self.gains[j] = f/normalization[:,:,None]
        self.mass *= normalization
        self.mass /= self.mass.sum()

    def check(self):
        totals = self.h.sum(-1)
        common = src.RELATIVE[:,None]*totals.prod(0)
        normalizer = common.sum()
        distributions = np.asarray(common/normalizer,dtype=np.float64)
        locals_ = np.asarray(self.h/totals[...,None],dtype=np.float64)
        check(np.max(np.abs(distributions-self.mass))<=3.e-14 and
              np.max(np.abs(locals_-self.gains))<=3.e-14,'integer posterior')
        return distributions[None,:,:,None]*locals_


def lookup(posterior):
    _,p,matrix,noise,word_matrix = menu()
    flat = posterior.reshape(8,-1)
    avr = (flat@matrix).reshape(8,16,8)
    tick = entropy(avr).sum(-1)-flat@noise
    mixed = (flat@word_matrix).reshape(8,16,256)
    joint = -(mixed*np.log(mixed)).sum(-1)-flat@noise
    check(np.all(joint>=-1.e-12) and np.all(joint<=tick+1.e-12),'joint entropy')
    return avr,tick,joint


def prior_pick(state,n,method,d,stats):
    check(d['before']==state.lock() and n==state.steps,'prior chronology')
    exact = state.check()
    mass = exact[0].sum((1,2))
    check(np.allclose(mass,d['mass'],rtol=0.,atol=4.e-14),'family posterior')
    if n<2:
        j = 0
        num = probabilities(str(n+4)*8)
        x = src.OPEN[n]
        expected = np.sum(exact[0,...,None]*(num/3200),axis=(0,1,2))
        check(d['gain']==[],'commissioning')
    else:
        bank,p,matrix,noise,_ = menu()
        values = np.asarray(d['gain'])
        avr,tick,joint = lookup(exact)
        check(values.shape==(8,16) and np.allclose(tick,values,rtol=0.,atol=5.e-14),'all tick gains')
        # The exact receipt uses operational floating-point ties. Verify them separately.
        flat = (state.gains*state.mass[None,:,:,None]).reshape(8,-1)
        binary = (flat@matrix).reshape(8,16,8)
        operational = entropy(binary).sum(axis=-1)-flat@noise
        check(np.array_equal(operational,values),'binary64 ordering')
        if method=='cycle':
            j = (n-2)%8
            h = SCHEDULE[(n-2)//8]
        else:
            j,h = divmod(int(np.argmax(values)),16)
            check(values[j,h]==values.max() and tick.max()-tick[j,h]<1.e-12,'marginal winner')
            stats['near_ties'] += int((tick>=tick.max()-1.e-12).sum()>1)
            stats['not_first_near_tie'] += int(np.flatnonzero(tick>=tick.max()-1.e-12)[0]!=j*16+h)
            stats['joint_loss_over_1e_10'] += int(joint.max()-joint[j,h]>1.e-10)
            stats['joint_loss_nats'] += float(joint.max()-joint[j,h])
            stats['marginal_total_nats'] += float(tick[j,h])
            stats['joint_total_nats'] += float(joint[j,h])
        stats.update(offers=128,forecasted_bits=1024)
        expected = avr[j,h]
        x = order(KEYS[h],j)
        num = bank[h]
    check(d['connector']==j and len(d['forecast'])==8 and
          np.max(np.abs(expected-d['forecast']))<5.e-14,'selected forecast')
    return x,j,num


def audit(t,replay,b,stats):
    g,k = t['g'],t['k']
    x,y = t['x'],t['y']
    check(len(x)==len(y)==len(t['orders'])==32 and x[:2]==src.OPEN,'coverage')
    check(t['prices']=={str(n):src.bill(n) for n in (16,32)} and sha([x,y])==t['sha'],'billing')
    hidden = src.hidden(g,k)
    tape = src.stream(g+100000).random((32,8))
    blind = src.stream(379614)
    w = Weights()
    measured = set()
    for n,record in enumerate(t['orders']):
        d = record['detail'].copy()
        if b=='uniform':
            selected = src.OPEN[n] if n<2 else blind.integers(36,size=8).tolist()
            check(d=={'forecast':[.5]*8},'blind')
        else:
            after = d.pop('after')
            selected,j,num = prior_pick(w,n,b,d,stats)
        src.legal(selected)
        check(src.canonical(selected)==src.canonical(x[n]) and
              record['seal']==sha([n,selected,d]),'word before reply')
        answer = src.reply(hidden,selected,tape[n])
        check(src.canonical(answer)==src.canonical(y[n]) and sha(answer)==record['answer'],'display bit')
        if b!='uniform':
            w.observe(j,num,answer)
            check(w.lock()==after,'posterior after answer')
        measured.update(v//4 for v in selected if v<32)
        if n+1 in (16,32):
            stats[f'unknown_{n+1}'] += 8-len(measured)
            stats[f'complete_{n+1}'] += int(len(measured)==8)
        stats.update(orders=1,tokens=8,fields=24,replies=8,actions=10)
    if b!='uniform':
        w.check()
    received = {key:t[key] for key in ('prices','sha','orders','x','y')}
    check(replay==dict(g=g,k=k,sha=t['sha'],cost=replay['cost'],seal=sha(received),actions=0),
          'zero-action replay')
    check(set(t)==set(received)|{'g','k','cost'},'unexpected fields')
    stats.update(eligible=int(src.cost(t['cost'],10)),cases=1,cpu=t['cost']['cpu'],
                 replay_cpu=replay['cost']['cpu'])
    src.cost(replay['cost'])
    stats['peak_kib'] = max(stats['peak_kib'],t['cost']['kib'])


def run(b):
    tapes,checks = src.read('tapes-'+b),src.read('check-'+b)
    stats = Counter()
    for t,r in zip(tapes,checks,strict=True):
        audit(t,r,b,stats)
    for i in range(0,40,5):
        f,h = tapes[i+3:i+5]
        check(f['orders'][:2]==h['orders'][:2] and
              f['orders'][2]['seal']==h['orders'][2]['seal'],'twins')
        for cap in (16,32):
            stats[f'paired_collision_{cap}'] += int(f['x'][:cap]==h['x'][:cap] and
                                                    f['y'][:cap]==h['y'][:cap])
    if b!='info':
        check(len({sha(t['x']) for t in tapes})==1,'fixed schedule')
    return dict(tapes=sha(tapes),checks=sha(checks),summary=stats)


if __name__=='__main__':
    result = dict(proof=src.possibilities(),targets=src.goals(),
                  panels={b:run(b) for b in src.BUYERS})
    print(src.canonical(result).decode())
