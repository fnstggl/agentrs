"""The end-to-end admission ladder of test_swm3_interp_e2e.py (scripted fake model: MECHANICS ONLY), run with the
skill executed as real Python inside the namespace sandbox (backend ``nsbox``):

    candidate --S + L1--> admitted_L1 --L2--> admitted_L2 --> executed through the executor plugin --> everything
    re-opened from disk --> executed again --> L3 settles; the contract recorded at admission still refuses a write
    to an unknown recipient.

The ladder body is the interpreter test's own function, called with ``backend="nsbox"``: every assertion there
(evidence ``detail["backend"]``, ``meta["validated_backend"]``, ``uses[-1]["backend"]``) then names nsbox. Skipped
where nsbox is not the active backend (macOS).
"""
from __future__ import annotations

import test_swm3_interp_e2e as ladder
from swm2.skills.sandbox_exec import backend_status, select_backend

from swm3_backends import needs_nsbox


@needs_nsbox
def test_full_ladder_execute_restart_execute_under_nsbox(tmp_path):
    assert select_backend() == "nsbox" and backend_status("nsbox") == (True, "")
    ladder.test_full_ladder_execute_restart_execute(tmp_path, "nsbox")
