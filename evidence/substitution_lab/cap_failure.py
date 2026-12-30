"""Regenerate the original failed acquisition, logging all successful replies."""
import json
from . import original,donors
if __name__=='__main__':
    log=[]
    def save(n,ask):
        def wrapped(w):
            y=ask(w)
            log.append([w,y])
            return y
        return original.induce(n,wrapped)
    donors.induce=save
    try:donors.collect(0)
    except ValueError as e:
        assert str(e)=='practice budget'
        print(json.dumps(dict(error=str(e),log=log),separators=(',',':')))
