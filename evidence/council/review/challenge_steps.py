"""Recompute conditional rank updates and finalists on one group per buyer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from council.review import pilot_source as s,pilot_orders as orders

FIELDS=('winner','slot_steps','double_steps','slots','distinct','policies','flips',
        'starts','finalists','sweeps','coordinates','moves','slot_losses','switches','search_frames')


def compare(receipt,row):
    work=row['work']
    for k in ('appeal','ranks'):
        s.same(receipt[k],row[k],'chosen '+k)
    for k in FIELDS:
        s.same(receipt[k],work[k],'counter '+k)
    risk=receipt['losses']
    s.check(len(risk)==work['finalists'] and all(0<=t<=1 for t in risk),'loss list')
    choice=0
    for i,v in enumerate(risk):
        if v<risk[choice]-1.e-12:
            choice=i
    s.check(choice==work['winner'],'earliest minimum')
    err=max(abs(risk[choice]-work['loss']),abs(risk[0]-work['anchor_loss']))
    s.check(err<=1.e-11,'final risk')
    return err


def run(folder,program):
    totals=Counter()
    worst=0.
    audit=[]
    for i,buyer in enumerate(orders.BUYERS):
        g=375500+i
        source=s.read(folder,'tapes-'+buyer)
        actual=s.read(folder,'strong-'+buyer)
        for k in s.CASES:
            paid=source[g,k]
            orders.verify(paid)
            s.check(actual[g,k]['sha']==paid['sha'],'prefix provenance')
            for n,tag in ((16,''),(32,'-cold')):
                inputs=[n]+s.flatten(paid['x'][:n])+s.flatten(paid['y'][:n])
                result=subprocess.check_output([str(program.resolve())],
                                    input=' '.join(map(str,inputs)).encode())
                receipt=json.loads(result)
                row=actual[g,k]['arms']['challenge'+tag]
                try:
                    gap=compare(receipt,row)
                except ValueError as error:
                    raise ValueError((buyer,g,k,n,str(error))) from error
                audit.append([buyer,g,k,n,receipt['winner'],receipt['losses']])
                totals.update({z:receipt[z] for z in FIELDS if z!='winner'})
                totals.update(dict(prefixes=1,improvements=int(receipt['winner']>0)))
                worst=max(worst,gap)
    return dict(work=totals,max_discrepancy=worst,endpoints=audit)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('executable',type=Path)
    parser.add_argument('--root',type=Path,default=Path('council'))
    args=parser.parse_args()
    print(s.canonical(run(args.root,args.executable)).decode())
