import sys, time
t0=time.perf_counter()
import crucible
from crucible.mechanisms import load_engines, MECH_FAMILIES
from crucible.research import tasks as T, envs as E
load_engines()
t1=time.perf_counter()
heavy=[m for m in ('torch','scipy','gymnasium','yaml','pydantic','jax','transformers','fastapi','sklearn','pandas','sqlite3','agentrs','cam') if m in sys.modules]
print('import_s', round(t1-t0,3), 'heavy_loaded', heavy, 'n_mods', len([m for m in sys.modules if m.startswith('crucible')]))
for n,f in sorted(MECH_FAMILIES.items()):
    print(n, f.engine, f.split, f.transfer, f.seats, ','.join(f.motifs))
print('n_families', len(MECH_FAMILIES))
# full load
t2=time.perf_counter()
try:
    crucible.load_all_modules()
    print('load_all_modules OK', round(time.perf_counter()-t2,2))
except Exception as e:
    print('load_all_modules FAIL', type(e).__name__, str(e)[:200])
heavy=[m for m in ('torch','scipy','gymnasium','yaml','pydantic','jax','transformers','fastapi','sklearn','pandas','sqlite3','agentrs','cam','httpx','jinja2') if m in sys.modules]
print('after load_all heavy', heavy)
