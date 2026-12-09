"""Register CAM-REHAB-VC1 (manifest.json + MANIFEST.md written by hand; this validates and appends the registry
event to the reviewer's own registry experiments/CAM-REHAB-VC/REGISTRY.jsonl via clr.evalx.registry.append_event).
usage: python vc_register.py <EXP_ID> registered|started|completed|deviation [note / reason]"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vc_common import EXPERIMENTS, VC_REGISTRY, code_digest  # noqa: E402

from clr.evalx.registry import append_event, canonical_sha, git_state, validate_manifest  # noqa: E402

if __name__ == "__main__":
    exp, event = sys.argv[1], sys.argv[2]
    note = sys.argv[3] if len(sys.argv) > 3 else ""
    man = json.load(open(os.path.join(EXPERIMENTS, exp, "manifest.json")))
    errs = validate_manifest(man)
    if errs:
        raise SystemExit(f"manifest invalid: {errs}")
    commit, dirty = git_state()
    ev = {"exp_id": exp, "version": man["version"], "event": event, "manifest_sha256": canonical_sha(man),
          "actor": "REHAB-C-VERIFY", "git_commit": commit, "git_dirty": dirty, "note" if event != "deviation" else
          "reason": note,
          "reviewer_code_sha256": code_digest(["reviews/repro/code/REHAB-C-VERIFY"]),
          "system_under_test_sha256": code_digest(["cam_rehab/C/rehab_c", "cam_rehab/common/camrehab"])}
    out = append_event(ev, VC_REGISTRY)
    print(json.dumps({k: out.get(k) for k in ("exp_id", "event", "time", "manifest_sha256", "prev_sha256")}, indent=1))
