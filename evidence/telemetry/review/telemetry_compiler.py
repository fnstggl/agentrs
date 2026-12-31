"""Small portability probe. Use sampler bridges with two compilation targets."""
from pathlib import Path
import sys
if __package__:
    from . import telemetry_bank as bridge,telemetry_feedback as feedback
else:
    import telemetry_bank as bridge,telemetry_feedback as feedback
s=bridge.s


def probe(lib,folder):
    r=s.read(folder,'tapes-rival')[360500,'Adjacent']
    x,y=r['x'][:6],r['y'][:6]
    h=s.sha([x,y])
    graphs=bridge.make(lib,folder,h)[h]
    w=r['log'][4]['work']
    p,e,ties=feedback.predict(x,y,w,graphs)
    return dict(prefix=h,bank=s.sha(graphs),ties=ties,forecast=float(max(abs(p-w['p']))),
                entropy=max(abs(a-b) for a,b in zip(e,w['joint_entropy'])))


if __name__=='__main__':
    generic,native,*rest=sys.argv[1:]
    folder=Path(rest[0]) if rest else Path('telemetry')
    print(s.canonical(dict(generic=probe(generic,folder),native=probe(native,folder))).decode())
