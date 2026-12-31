"""Build float32 receipts from separate counts and check against NumPy double."""
from pathlib import Path
import numpy as np
import torch
from council import network
if __package__:
    from . import council_numpy as independent
else:
    import council_numpy as independent
p=independent.p
MODES=('start','short','live','shuffle','flat','fresh')


def model_table(folder=Path('council')):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    table={}
    for h,history in enumerate(p.archive(Path(folder)/'theta.json.gz')):
        p.check(history['h']==h,'training group')
        for item,name in zip(history['models'],MODES[:4],strict=True):
            expected='trained' if name=='live' else name
            p.check(item['variant']==expected and item['h']==h and
                    item['sha']==p.digest(item['theta']),'model receipt')
            table[h,name]=(network.load(item['theta']),item['sha'])
    p.check(len(table)==32,'model coverage')
    return table


def source(table,h,name):
    p.check(name in MODES,'method')
    if name=='flat':
        return None,None
    return table[h,'live' if name=='fresh' else name]


def native(model,arr):
    with torch.no_grad():
        q,r=model(torch.as_tensor(arr,dtype=torch.float32))
        matrix=q[0].numpy()
        return matrix,float(r[0])


def quantize(logits):
    return np.rint(np.tanh(logits.astype(np.float64)*.5)*1000.).astype(np.int32)


def forecast(table,h,name,x,y):
    model,_=source(table,h,name)
    if model is None:
        return np.zeros((25,25),np.int32),0.,None
    p.check(len(x)==len(y),'prefix')
    obs=independent.features([(x,y)],25,caps=(len(x),))[0]
    logits,route=native(model,obs)
    return quantize(logits),route,p.digest(logits.tobytes())

BUYERS=('blind','climb','triples','rival')
NAMES=('Keep','Invert','Route','Leader','Appeal')


def data(folder,stem):
    lines=p.archive(folder/(stem+'.json.gz'))
    p.check([(r['g'],r['k']) for r in lines]==[(g,k) for g in range(375500,375508) for k in NAMES],
            'panel')
    return lines


def utility(encoded,margin):
    # Decode assigned rank arrays directly from the slot byte strings.
    p.check(encoded[0] in ('-','+') and len(encoded) in (25,73),'program length')
    r=np.array([ord(v)-97 for v in encoded[1:]]).reshape(-1,24)
    p.check(np.all(np.sort(r)==np.arange(1,25)),'rank image')
    high=(r[:,:,None]>r[:,None,:]).sum(axis=0)>len(r)//2
    return int(margin[1:,1:][high].sum())


def audit(folder,buyer,table,weights):
    from collections import Counter
    import json
    import math
    tapes=data(folder,'tapes-'+buyer)
    ballots=data(folder,'ballots-'+buyer)
    prep=json.loads((folder/('ballots-'+buyer+'-setup.json')).read_text())
    p.check(len(prep)>0,'setup')
    meters=list(prep)
    worst=Counter()
    summary=Counter()
    crossings=[]
    for paid,decisions in zip(tapes,ballots,strict=True):
        x,y=paid['x'],paid['y']
        g,k=paid['g'],paid['k']
        h=g-375500
        p.check(paid['sha']==decisions['sha']==p.digest([x,y]),'original observations')
        p.check(len(x)==len(y)==32 and x[:2]==p.START,'complete inputs')
        features=independent.features([(x,y)],25,caps=(4,8,12,16,32))
        observed={}
        p.check(set(decisions['blocks'])=={'16','32'},'deadlines')
        for n in (16,32):
            section=decisions['blocks'][str(n)]
            p.check(section['prefix']==p.digest([x[:n],y[:n]]),'ordered inputs')
            banks=section['banks']
            p.check(set(banks)==set(MODES if n==16 else ('fresh',)),'controls')
            for label,bank in banks.items():
                meters.append(bank['cost'])
                model,sha=source(table,h,label)
                p.check(bank['theta']==sha,'weight digest')
                schedule=[n] if label=='fresh' else [4,8,12,16]
                p.check([s['n'] for s in bank['trace']]==schedule,'prefix stages')
                for record in bank['trace']:
                    level=record['n']
                    summary['steps']+=1
                    if label=='flat':
                        margin=np.zeros((25,25),np.int32)
                        alternate=margin
                        route,raw=0.,None
                        summary['flat']+=1
                    else:
                        uid=(sha,level)
                        if uid not in observed:
                            obs=features[(4,8,12,16,32).index(level)]
                            full,route=native(model,obs)
                            other,ref=independent.infer(weights[sha],x[:level],y[:level])
                            margin=quantize(full)
                            alternate=quantize(other)
                            raw=p.digest(full.tobytes())
                            shift=float(np.max(np.abs(other-full)))
                            direct=abs(ref-route)
                            worst['edge']=max(worst['edge'],shift)
                            worst['policy']=max(worst['policy'],direct)
                            p.check(max(direct,shift)<2.e-5,'numeric score')
                            p.check((ref>0)==(route>0),'policy sign')
                            p.check(np.array_equal(margin,-margin.T) and
                                    np.array_equal(alternate,-alternate.T),'pair signs')
                            differences=np.argwhere(np.triu(margin!=alternate,1))
                            if len(differences):
                                summary['rounded_calls']+=1
                                for a,b in differences.tolist():
                                    p.check(abs(int(margin[a,b]-alternate[a,b]))==1,
                                            'unstable quantization')
                                    summary['rounded_pairs']+=1
                                    summary['rounded_active']+=int(a>0)
                                    if len(crossings)<3:
                                        crossings.append([g,k,label,level,a,b,int(margin[a,b]),
                                                          int(alternate[a,b])])
                            observed[uid]=(margin,alternate,route,raw)
                            summary['unique_native']+=1
                        else:
                            margin,alternate,route,raw=observed[uid]
                        summary['network_steps']+=1
                    p.check(record['forecast']==raw and record['route']==route and
                            record['margin']==p.digest(margin.tobytes()),'committed forecast')
                proposed=bank['proposals']
                primary=[utility(seq,margin) for seq in proposed]
                secondary=[utility(seq,alternate) for seq in proposed]
                p.check(primary==bank['utility'],'candidate pair gains')
                summary['programs']+=len(primary)
                summary['changed_gains']+=sum(a!=b for a,b in zip(primary,secondary))
                summary['changed_best_on_fixed_pool']+=int(primary.index(max(primary))!=
                                                            secondary.index(max(secondary)))
                summary['banks']+=1
    for meter in meters:
        p.meter(meter)
    return dict(tapes=p.digest(tapes),ballots=p.digest(ballots),setup=p.digest(prep),
        counts=summary,max_error=worst,first_rounding=crossings,
        generation=dict(setups=len(prep),cpu=math.fsum(t['cpu'] for t in meters),
             wall=math.fsum(t['wall'] for t in meters),peak_kib=max(t['kib'] for t in meters)))


def solve(folder,buyers=BUYERS):
    lookup=model_table(folder)
    theta=p.archive(folder/'theta.json.gz')
    weights={r['sha']:r['theta'] for row in theta for r in row['models']}
    return dict(theta=p.digest(theta),buyers={b:audit(folder,b,lookup,weights) for b in buyers})


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('council')
    print(p.canonical(solve(folder,sys.argv[2:] or BUYERS)).decode())
