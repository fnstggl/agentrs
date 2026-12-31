"""Extra comparisons on the same learned-acquisition tapes, without new queries."""
from pathlib import Path
import sys
if __package__:
    from . import check_sites as s
else:
    import check_sites as s

v=s.v
h=s.h


def run(folder):
    return dict(oracle=v.assess(folder,'invest'),
                challenge=s.d.audit(folder,'challenge','invest'),
                policy=h.u.audit(folder,'challenge','invest'),
                ordinary=s.d.audit(folder,'search','invest'),
                profiles=h.p.audit(folder,'invest'),
                writer=s.w.audit(folder,'writer','invest'),
                inputs=h.replay(folder,'invest'))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    print(v.canonical(run(folder)).decode())
