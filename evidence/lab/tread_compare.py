"""Second and last tread panel. Use the originally registered solver and verifier."""
import json,sys
from pathlib import Path
from .tread_trial import practice,job,grade
from .tread_plan import prevent
from .graph import check


def run(h,path):
    bank,theta,bill=practice(h)
    with open(path,'x') as f:
        print(json.dumps(bill),file=f,flush=True)
        for j in range(4):
            for kind in ('keep','relabel','two','three'):
                first=job(bank,theta,h,j,kind,policy=prevent)
                print(json.dumps(first,separators=(',',':')),file=f,flush=True)
                old=job(bank,theta,h,j,kind)
                check(first['meta']['root']==old['meta']['root'])
                print(json.dumps(old,separators=(',',':')),file=f,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='grade':
        grade(sys.argv[2:])
    else:
        run(int(sys.argv[1]),sys.argv[2])
