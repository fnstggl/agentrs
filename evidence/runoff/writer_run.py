"""Export from paid evidence, replay from reset and grade in separate processes."""
from pathlib import Path
import json,time,sys
import torch
from lab.graph import check
from work.route import canonical,digest
from .local import library
from .train import setup,read as weights,inputs,statehash
from .pilot import judge,read
from .writer_panel import ROOT,extract,put
from .propose import freeze

HERE = Path(__file__).parent


def procedures(modeldir=ROOT.parent/'training'):
    nets,names = {},{}
    for tag,kind,n in [('start','real',0),('hundred','real',100),('thousand','real',1000),
                       ('live','real',10000),('within','shuffled',10000),('cross','cross',10000)]:
        net,_ = setup()
        checkpoint = weights(modeldir/kind/f'{n}.pt')
        table = json.loads((HERE/(kind+'.json')).read_bytes())
        expected = table['training'][n//100-1]['save'] if n else table['initial']
        check(checkpoint['count']==n and checkpoint['mode']==kind and checkpoint['sha']==expected['sha'])
        net.load_state_dict(checkpoint['net'])
        check(statehash(net.state_dict())==expected['weights'])
        nets[tag] = net.eval()
        names[tag] = expected['weights']
    nets.update(normal=None,solo=nets['live'],repeat=nets['live'],drop8=nets['live'])
    return nets,names


def infer(nets,tables,tape):
    out = {}
    for i in (16,32):
        x,y = tape['x'][:i],tape['y'][:i]
        out[str(i)] = freeze(nets,x,y,tables,library(x))
    return out


def run(phase,ids):
    check(phase in ('export','replay','score'))
    data = list(extract())
    if phase!='score':
        nets,hashes = procedures()
        spec,_,tables = inputs()
    for i in ids:
        _,ix,tape = data[i]
        dest = ROOT/f'{i:03}.{phase}'
        if dest.exists():
            read(ROOT,i,phase,ix)
            continue
        start,clock = time.process_time(),time.monotonic()
        if phase=='score':
            choice = read(ROOT,i,'export',ix)['choices']
            result = judge(*ix[:2],tape,choice)
        else:
            check(tape['x']==spec['x'])
            result = dict(choices=infer(nets,tables,tape),weights=hashes)
            if phase=='replay':
                old = read(ROOT,i,'export',ix)
                check(canonical(old)==canonical(result))
                result = dict(identity=digest(canonical(result)))
        put(dest,ix,result,start,clock)
        if i%20==0 or i==119:
            print(phase,i,time.process_time(),flush=True)


if __name__=='__main__':
    ids = range(*map(int,sys.argv[2:])) if len(sys.argv)>2 else range(120)
    run(sys.argv[1],ids)
