"""Recover the initial manifest as bytes only, without writing to historical paths."""
import json
from pathlib import Path
from work.route import canonical,digest,require


def compare():
    old,oldbill = json.loads(Path('receiver/initial.json').read_bytes())
    new,newbill = json.loads(Path('receiver/preflight.json').read_bytes())
    prior = {}
    for p,tag in new['files'].items():
        data = Path(p).read_bytes()
        require(digest(data)==tag,'current source')
        if p=='receiver/host.py':
            commissioning = b'        if n<2:\n            require(word==[pack(1,0,2 if n==0 else 0,1)])\n'
            require(data.count(commissioning)==1,'commissioning check')
            data = data.replace(commissioning,b'')
        if p=='receiver/preflight.py':
            data = data.replace(b'receiver_probe',b'patch_probe')
        prior[p.replace('receiver_probe','patch_probe')] = digest(data)
    require(prior==old['files'],'original manifest')
    require(old['rows']==new['rows'],'original measurements')
    return dict(rows=digest(canonical(new['rows'])),groups=len(old['rows']),
                costs=[oldbill,newbill],original_manifest=prior)


if __name__=='__main__':
    print(json.dumps(compare(),indent=2,sort_keys=True))
