"""Audit helper (read-only): sha256 of the installed servelearnbench files the banking_l1 runs depend on."""
import hashlib
from pathlib import Path

import servelearnbench

root = Path(servelearnbench.__file__).parent
for rel in ("protocol.py", "agent.py", "scoring.py", "scenarios.py", "engine/env.py", "engine/verifier.py",
            "domains/banking/tools.py", "domains/banking/l1/world.py", "domains/banking/l1/rules.py",
            "domains/banking/l1/docs.py"):
    print(hashlib.sha256((root / rel).read_bytes()).hexdigest()[:16], rel)
print(root)
