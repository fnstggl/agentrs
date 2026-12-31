"""Recreate all pre-purchase decisions without calling the simulator."""
import sys
from .records import BUYERS, require, read, archive, setup, receipt, path
from .collect import run,init


def main(b):
    require(b in BUYERS,'buyer')
    tag = 'replay-'+b
    if path(tag).exists():
        read(tag)
        return
    tapes = read('tapes-'+b)
    model = setup(tag,lambda:init(b))

    def replay(g,k):
        old = tapes[g,k]
        row = run(g,k,b,model,old['data'])
        require(row['sha']==old['sha'] and row['bill']==old['bill'],'identity')
        row.pop('data')
        return row
    archive(tag,replay)
    receipt(tag)


if __name__=='__main__':
    main(sys.argv[1])
