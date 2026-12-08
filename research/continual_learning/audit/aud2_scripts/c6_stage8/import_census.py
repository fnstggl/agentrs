"""Try importing every crucible6 module in the private copy; record ok / missing dep."""
import importlib, pkgutil, sys, time, json, traceback
import crucible6
res = {}
roots = ['crucible6', 'crucible6_client']
mods = []
for r in roots:
    m = importlib.import_module(r)
    mods.append(r)
    for info in pkgutil.walk_packages(m.__path__, r + '.'):
        mods.append(info.name)
before = set(sys.modules)
for name in mods:
    t = time.time()
    try:
        importlib.import_module(name)
        res[name] = 'ok'
    except BaseException as e:
        res[name] = f'{type(e).__name__}: {str(e)[:100]}'
ok = [k for k, v in res.items() if v == 'ok']
bad = {k: v for k, v in res.items() if v != 'ok'}
print('total', len(res), 'ok', len(ok), 'fail', len(bad))
from collections import Counter
print(Counter(v.split(':')[0] + ':' + v.split(':')[1][:40] for v in bad.values()).most_common(20))
for k, v in sorted(bad.items()):
    print('FAIL', k, '->', v)
third = sorted({m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names) - {'crucible6', 'crucible6_client'})
print('third-party top-level modules loaded:', third)
