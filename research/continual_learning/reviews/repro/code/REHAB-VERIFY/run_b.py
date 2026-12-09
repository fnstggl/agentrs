"""REHAB-VERIFY wrapper: run an UNMODIFIED REHAB-B experiment script with its output root redirected.

usage: python run_b.py <out_root> <script.py> [script args...]
rehab_b.runutil.RESULTS is hard-coded to results/cam_rehab/B; the scripts import it by value
(`from rehab_b.runutil import RESULTS`), so patching the module attribute BEFORE the script is executed redirects every
output (driver and analysis) without editing builder code. Child processes started by a script (B5) receive explicit
--out paths derived from the redirected root.
"""
import os, runpy, sys
out_root, script = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, os.path.dirname(os.path.dirname(script)))          # cam_rehab/B (as the scripts do)
import rehab_b.runutil as ru
assert "results/cam_rehab/B" in ru.RESULTS
ru.RESULTS = out_root
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
