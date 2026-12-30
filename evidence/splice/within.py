"""Additional scrambled-feedback control. Preserve the latent size distribution."""
import torch
from . import course
from lab.graph import check
from work.route import canonical,commit_once


def frozen():
    net,_=course.initialize()
    log=course.load((course.CACHE/'within'/'pass-4.pt').read_bytes(),net)
    check(len(log)==4*course.TOTAL and all(x['mode']=='within' for x in log))
    return net.eval()


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Shift complete future traces by two, within the alternating shape groups.
    # Use the original input masks. Visible replies are never overwritten.
    course.practice('within',transform=lambda x,k,y:(x,k,y.roll(2,0)))
    archive=course.ROOT/'within.json'
    report=course.history('within')
    if not archive.exists():
        commit_once(archive,canonical(report))
    else:
        import json
        old=json.loads(archive.read_bytes())
        for entry in [old,report]:
            for rec in entry['history']:
                del rec['cpu']
        check(old==report)
