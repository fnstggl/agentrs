"""Apply the maximum of eight recorded cold starts as a sensitivity check."""
import json,gzip
from pathlib import Path
import argparse
if __package__:
    from .read_tapes import archive,eligible,check,sha
    from .read_rival import P,MENU
else:
    from read_tapes import archive,eligible,check,sha
    from read_rival import P,MENU


def extra(root):
    rows=json.loads(gzip.decompress((root/'cold.json.gz').read_bytes()))
    check(len(rows)==8)
    for values,cost in rows:
        check(values==dict(ranks=sha(P.tobytes()),winners=sha(MENU.tobytes()),storage=P.nbytes+MENU.nbytes))
        eligible(cost)
    return {q:max(t[q] for _,t in rows) for q in ('cpu','kib','wall')}


def replay(root,key,charge):
    n=changes=adjusted=mem=0
    high=0.
    for f,g in zip(archive(root,key),archive(root,'grade-'+key)):
        check(f['sha']==g['sha'])
        for m,vs in g['arms'].items():
            v=f['arms'][m]
            for z in vs.values():
                check(v['sha']==z['artifact'])
                bills=[v['cost'],z['fee']]
                n+=1
                if not v['work']['common']:
                    bills.append(charge)
                    adjusted+=1
                changes+=int(z['ok'] and not eligible(*bills))
                high=max(high,sum(b['cpu'] for b in bills))
                mem=max(mem,max(b['kib'] for b in bills))
    return dict(grades=n,recharged=adjusted,changes=changes,upper_cpu=high,peak_recorded_kib=mem)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stages',nargs='+')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    charge=extra(args.root)
    results={s+'-'+d:replay(args.root,s+'-'+d,charge)
             for s in args.stages for d in ('plain','pairs','wide','breadth','rival')}
    print(json.dumps(dict(cold=charge,costs=results),indent=2,sort_keys=True))
