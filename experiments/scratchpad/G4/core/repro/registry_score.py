"""G4-core: the project's own prospective calibration report (PredictionRegistry.score, SE-04) on a COPY of a live
run's prediction registry; also verifies the hash chain. Usage: PYTHONPATH=<copy>/cam_live/src python registry_score.py <copy of prediction_registry.jsonl>"""
import json, sys
from cam_live.predict.registry import PredictionRegistry
reg = PredictionRegistry(sys.argv[1])
print(json.dumps({"chain_entries_verified": reg.verify_chain(),
                  "score": reg.score(family_of=lambda r: r.query.metric)}, indent=1, default=str)[:6000])
