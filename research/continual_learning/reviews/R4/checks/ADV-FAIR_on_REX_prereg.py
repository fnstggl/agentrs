"""ADV-FAIR (Round 4): REX twin of ADV-FAIR_on_VCEN_prereg.py (same audit, design REX).

    PYTHONPATH=src taskset -c 52 /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-FAIR_on_REX_prereg.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib

m = importlib.import_module("ADV-FAIR_on_VCEN_prereg")
m.main(["REX"])
