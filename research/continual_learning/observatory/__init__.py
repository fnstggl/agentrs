"""Continual Learning Observatory (DIRECTIVE Part 5 §31-32).

Static scientific report generator: reads ONLY raw experiment artefacts (PROTOCOL v1 artefacts under
experiments/ + results/, and legacy Round-1 result files through adapters), computes every displayed number and
every plotted series through a registered derivation, and writes a self-contained offline HTML site to
observatory/site/. Rebuild: ``PYTHONPATH=src python -m observatory.build`` from the research root.
"""

__all__ = ["ROOT"]

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
