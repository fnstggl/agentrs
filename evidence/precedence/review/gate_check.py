"""Mask selection, feature arithmetic and costs from actual prior release bytes."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import gate_practice as training
else:
    import gate_practice as training

g=training.g
p=training.p
m=g.m
check=g.check
OPTIONS=('shift','paid','cut','full','random','wrong','sham','restore')
SOURCES=('gate','own','gate-repeat')
NAMES={'constant',*SOURCES,*('gate-'+name for name in OPTIONS)}


def plan(v,loss,n):
    live=int(np.argmax(v[:,0]))
    candidates=[i for i in range(63,-1,-1) if i.bit_count()==live.bit_count()]
    wrong=min(candidates,key=lambda i:v[i,0])
    return dict(gate=live,shift=int(np.argmax(v[:,1])),paid=int(np.argmin(loss)),cut=0,
                full=63,random=int(m.rng(490544+n).integers(64)),wrong=wrong)


def menu(parent,x,y,weights,trace,stats):
    spec=parent['spec']
    if spec[0]<2:
        return None
    mask=g.sweep(spec,x)
    features,loss=g.design(spec,mask,y)
    values=features@weights
    choice=plan(values,loss,len(x))
    check(m.sha(mask.tobytes())==trace['forecasts'] and p.signature(features)==trace['features'],
          'mask and feature commitments')
    check(np.array_equal(loss,trace['loss']) and np.array_equal(values,trace['value']) and
          trace['choice']==choice and trace['tests']==64,'scores and selections')
    stats.update(banks=1,masks=64)
    return choice


def check_grades(graded,names,stats):
    for key in names:
        scores=graded['arms'][key]
        for level,data in scores.items():
            base=graded['arms']['gate'+('-cold' if key.endswith('-cold') else '')][level]
            if key.split('-')[1:2] in (['restore'],['repeat'],['sham']):
                check(all(data[v]==base[v] for v in ('head','feature','prediction','mask','hits','exact')),
                      'identity across edits')
            if key in ('gate-cut','gate-cut-cold'):
                stamp='fresh' if key.endswith('-cold') else 'initial' if level=='16' else 'frozen'
                stats.update({stamp+'_cut_loss':base['hits']-data['hits'],
                              stamp+'_flips':int(base['head']!=data['head'])})


def check_case(t,release,grade,rival,anchor,weights,stats):
    names={a+s for a in NAMES for s in ('','-cold')}
    issues=release['arms']
    check(rival['sha']==anchor['sha']==release['sha']==grade['sha']==t['sha'],'link')
    check(set(issues)==set(grade['arms'])==names and
          set(release['traces'])=={a+s for a in SOURCES for s in ('','-cold')},'roster')
    check_grades(grade,names,stats)
    for n,suffix in ((16,''),(32,'-cold')):
        x=t['x'][:n]
        y=t['y'][:n]
        sha=m.sha([x,y])
        check(issues['constant'+suffix]['spec']==[8,[]],'constant')
        for source in SOURCES:
            name=source+suffix
            parent=(anchor['arms']['anchor'+suffix] if source=='own' else rival['arms']['rival'+suffix])
            model=parent['spec']
            trace=release['traces'][name]
            check(trace['parent']==parent['sha'] and sha==parent['prefix'] and
                  trace['weights']==p.signature(weights),'input provenance')
            if source!='gate-repeat':
                check(trace['prior']==parent['cost'],'parent fee')
            structural=model[0] in (2,3)
            selection=menu(parent,np.asarray(x),np.asarray(y),weights,trace,stats)
            if structural:
                if source=='gate':
                    live=selection['gate']
                    stats.update({f'slots_{n}':live.bit_count(),f'empty_{n}':int(live==0),
                              f'full_{n}':int(live==63),f'wrong_same_{n}':int(live==selection['wrong']),
                              f'shift_same_{n}':int(live==selection['shift']),
                              f'paid_same_{n}':int(live==selection['paid'])})
            else:
                check(set(trace)=={'prior','parent','load','cost','weights'},'no intervention')
            for action in (('gate',)+OPTIONS if source=='gate' else ('gate',)):
                arm=issues[source+('' if action=='gate' else '-'+action)+suffix]
                expected=model
                if structural:
                    code=selection.get(action,selection['gate'])
                    expected=[model[0]+4,model[1],code]
                    if action=='sham':
                        expected=g.transformed(expected)
                check(arm['spec']==expected and arm['prefix']==sha and arm['source']==name,'binding')
                bill=m.combine(trace['prior'],trace['load'],trace['cost'],arm['emit'])
                check(arm['cost']==bill,'total price')
                if source=='gate':
                    base=issues['gate'+suffix]
                    check(all(arm[k]==base[k] for k in ('charge','cells','nodes')),'matched charge')
        check(issues['gate'+suffix]['raw']==issues['gate-repeat'+suffix]['raw']==
              issues['gate-restore'+suffix]['raw'],'restored bytes')


def run(root,buyers):
    details,sets=training.run(root)
    out={}
    for buyer in buyers:
        stats=Counter()
        archives=[m.read(root,k+'-'+buyer) for k in ('buy','gates','grade-gates','rivals','preserve')]
        for t,release,grade,rival,anchor in zip(*archives,strict=True):
            try:
                check_case(t,release,grade,rival,anchor,sets[t['g']-m.START],stats)
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        out[buyer]=stats
    return dict(training=m.sha(details),buyers=out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=('plain','active'))
    args=ap.parse_args()
    print(m.canonical(run(args.root,args.buyers)).decode())
