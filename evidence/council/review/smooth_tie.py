"""Separate diagnostic for identical rankings and identical effective relations."""
from collections import Counter
from pathlib import Path
from council.review import pilot_source as s,pilot_orders as o


def ballot(code):
    return code.startswith('+'),s.ranks([[0]+[ord(j)-97 for j in code[i:i+24]]
                                   for i in range(1,len(code),24)])


def scan(bank):
    maximum = max(bank['utility'])
    winners = [i for i,v in enumerate(bank['utility']) if v==maximum]
    options = [ballot(row) for row in bank['proposals']]
    flag,v = options[winners[0]]
    preferred = bank['trace'][-1]['route']>0
    same_ranks,same_duels = [],[]
    if flag!=preferred:
        for i in winners[1:]:
            alt,w = options[i]
            if alt==preferred and s.tournament(v)==s.tournament(w):
                same_duels.append(i)
                if w==v:
                    same_ranks.append(i)
    return winners,same_ranks,same_duels


def review(root):
    conflicts = []
    counts = Counter()
    for name in o.BUYERS:
        fitted,graded,audited = (s.read(root,p+'-'+name) for p in
                                   ('smoothfit','smoothgrade','smoothaudit'))
        for key,t in fitted.items():
            bank = t['blocks']['16']['banks']['live']
            winners,literal,effective = scan(bank)
            old = winners[0]
            s.check(t['arms']['direct']['work']['key']==bank['proposals'][old],'first maximizer')
            counts.update(cases=1,tie=int(len(winners)>1),literal=int(bool(literal)),
                          effective=int(bool(effective)))
            if effective:
                other = effective[0]
                slots = audited[key]['slots']
                before,after = slots[old],slots[other]
                s.check(before['q']==[graded[key]['arms']['direct'][n]['q'] for n in ('16','32')],
                       'original choice')
                conflicts.append(dict(buyer=name,g=key[0],k=key[1],route=bank['trace'][-1]['route'],
                    utility=max(bank['utility']),ties=winners,earliest=old,alternative=other,
                    actual=before,alternative_score=after,
                    change_in_mean=[(v-u)/8 for u,v in zip(before['q'],after['q'])]))
    return dict(counts=counts,conflicts=conflicts)


if __name__=='__main__':
    print(s.canonical(review(Path('council'))).decode())
