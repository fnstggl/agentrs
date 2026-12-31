"""Finite, privileged limits on choosing one whole saved finalist."""
from collections import Counter
if __package__:
    from . import guide_read as d
else:
    import guide_read as d

c=d.c
ROOT=d.ROOT
PHASES=('initial','frozen','fresh')


def all_saved(t,r):
    a,b=t['x'],t['y']
    truth,flip=c.draw(t['g'],t['k'])
    goals=c.goals(t['g'])
    actual=c.feature(truth,goals)^flip
    inputs=d.bitplane(a),d.pack(b),d.bitplane(goals),d.pack(actual),b[0][0]
    candidates={phase:[] for phase in PHASES}
    tally=Counter()
    for name in d.RELEASE+tuple(arm+'-cold' for arm in d.FRESH):
        arm=r['arms'][name]
        mode=arm['spec'][0]
        cap=32 if name.endswith('-cold') else 16
        stage=arm['work']
        if not mode:
            raise ValueError('no bank in structural trial')
        values=d.inspect_bank(stage,mode,inputs,cap,tally)
        for phase,hits in values.items():
            q=d.ranking(stage,hits)
            candidate=dict(q,arm=name.removesuffix('-cold'),mode_fit=int(mode==truth[0]))
            candidates[phase].append(candidate)
            if max(hits)==4096:
                for score,row in zip(hits,stage['bank']):
                    if score==4096:
                        tally['observational_match']+=1
                        tally['all_inputs']+=int(d.equivalence([mode,row['p']],truth)[0])
    out={}
    for phase,rows in candidates.items():
        main=next(z for z in rows if z['arm']=='guided')
        out[phase]=dict(chosen=main['chosen'],first=main['first'],any_max=main['any_max'],
                        tied_max=main['tied_max'],correct_timing=main['mode_fit'],
                        all_arms=max(q['any_max'] for q in rows))
    return out,tally


def run():
    outputs={}
    total=Counter()
    for buyer in d.BUYERS:
        t,r,g,p=[c.read(ROOT,stage+'-'+buyer) for stage in
                     ('buy','revise','grade-fit','grade-pool')]
        for law in c.LAWS[-2:]:
            key=buyer+'/'+law
            out={ph:Counter() for ph in PHASES}
            base={ph:Counter() for ph in PHASES}
            for receipt,record,cold,pool in zip(t,r,g,p,strict=True):
                if receipt['k']!=law:
                    continue
                c.check(receipt['sha']==record['sha']==cold['sha']==pool['sha'],'caps')
                stats,counts=all_saved(receipt,record)
                total.update(counts)
                for ph in PHASES:
                    out[ph].update(stats[ph])
                    age='16' if ph=='initial' else '32'
                    for stage in (cold,pool):
                        for name,grades in stage['arms'].items():
                            if name=='oracle' or (ph=='fresh')!=name.endswith('-cold'):
                                continue
                            row=grades[age]
                            base[ph][name]+=round(row['q']*4096)
            for ph in PHASES:
                top=max(base[ph],key=base[ph].get)
                fresh=max(base['fresh'],key=base['fresh'].get)
                outputs[key+'/'+ph]=dict(out[ph],rival=[top,base[ph][top]],
                                        rebuilt=[fresh,base['fresh'][fresh]])
    return dict(counter=total,upper=outputs)


if __name__=='__main__':
    print(c.dump(run()).decode())
