"""Recalculate the ten values and simultaneous ranges from the independent simulation."""
import argparse
from decimal import Decimal as D, getcontext
import json
from pathlib import Path
import sys

getcontext().prec=45
METRICS=('separate','shared','cold','cold_minus_separate','cold_minus_shared')
DYNAMIC=('Hold','Undo')


def check(value,why):
    if not value:
        raise ValueError(str(why))


def close(v,w):
    check(abs(v-D(str(w)))<=D('1e-12'),(v,w))


def offer_price(n):
    # Both profiles evaluate 2 possible gains at type one and 4 on each
    # other type, skipping the openings. Every use contributes 12 terms.
    keys=[(j-2)%13+1 for j in range(2,n)]
    return dict(orders=n,moves=14*n,polls=12*n,answers=12*n,fields=24*n,
                profiles=2,signed_controls=28,gain_likelihoods=2*(2+4*12),
                fixed_products=28*n,dynamic_ticks=2*12*sum(2 if i==1 else 4 for i in keys))


def ledger(lines,reference):
    check(len(lines)==2,'two laws')
    per_law={}
    for rule,line in zip(DYNAMIC,lines,strict=True):
        mode,n,wrong,states,*v=line.split()
        n=int(n)
        ref=reference[rule]
        check(int(mode)==DYNAMIC.index(rule) and len(v)==15 and ref['seed']==769553072+int(mode)
              and n==262144==ref['installations'] and int(wrong)==ref['cold_mode_mismatch']
              and int(states)==ref['modeled_candidates'],'draws')
        results={}
        for i,name in enumerate(METRICS):
            total,sq=map(D,v[2*i:2*i+2])
            mean=total/n
            var=(sq-total*mean)/(n-1)
            width=(D('.5'),D('.5'),D(1),D('1.5'),D('1.5'))[i]
            log=D(800).ln()
            rad=(2*var*log/n).sqrt()+7*width*log/(3*(n-1))
            q=ref['means'][name]
            close(mean,q['mean'])
            close(var,q['variance'])
            close(mean-rad,q['simultaneous95'][0])
            close(mean+rad,q['simultaneous95'][1])
            results[name]=[mean,mean-rad,mean+rad]
        for label in ('shared','separate'):
            close(results['cold'][0]-results[label][0],results['cold_minus_'+label][0])
        levels,static,flips,ties,near=map(int,v[-5:])
        per_law[rule]=dict(trials=n,wrong=int(wrong),states=int(states),level_pairs=levels,
                          static=static,dynamic_flips=flips,dynamic_ties=ties,
                          cdf_near_half=near,values=results)
    balanced={}
    for name in METRICS:
        a,b=[per_law[law]['values'][name] for law in DYNAMIC]
        q=reference['balanced'][name]
        balanced[name]=[(x+y)/2 for x,y in zip(a,b)]
        for x,y in zip(balanced[name],[q['mean'],*q['simultaneous95']],strict=True):
            close(x,y)
    return dict(laws=per_law,balanced=balanced,formula_tests=17**3*9,
                repeat_fit={n:offer_price(n) for n in (16,32)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path(__file__).with_name('pair_summary.json'))
    ref=json.loads(p.parse_args().reference.read_text())
    out=ledger(sys.stdin.readlines(),ref)
    print(json.dumps(out,sort_keys=True,separators=(',',':'),default=lambda x:round(float(x),12)))
