"""Regenerate the Round-5 screening report WITHOUT writing into reviews/R5/ (outside R6's write scope): runs the
unchanged generator reviews/R5/make_report.py with its output directory redirected to results/R6-CONFIRM/r5_regen/
(REPORT.md, figures/, report_data/; the frozen-prediction index is copied there read-only). Used by R6-CONFIRM to check
the R5 numbers quoted in reviews/R6/PLAN.md against a fresh regeneration from the raw R5 result files.
    PYTHONPATH=src python experiments/R6-PLAN/r5_regen.py"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "reviews", "R5")
OUT = os.path.join(ROOT, "results", "R6-CONFIRM", "r5_regen")
os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, "predictions")):
    shutil.rmtree(os.path.join(OUT, "predictions"))
shutil.copytree(os.path.join(SRC, "predictions"), os.path.join(OUT, "predictions"))
sys.path.insert(0, SRC)
spec = importlib.util.spec_from_file_location("r5_make_report", os.path.join(SRC, "make_report.py"))
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
mr.HERE, mr.FIG, mr.DATA = OUT, os.path.join(OUT, "figures"), os.path.join(OUT, "report_data")
mr.main()
