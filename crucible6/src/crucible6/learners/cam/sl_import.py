"""Load the vendored CAM core (`agentrs.sl`, copied verbatim from commit 190daabe6) after verifying every byte.

The vendored files keep their original absolute imports (`from agentrs.sl.model import ...`), so the top-level name
`agentrs` must resolve to the vendor directory while they are imported. `load()` therefore:

1. checks the sha256 of every vendored file against vendor/VENDOR.json (VendorIntegrityError on any difference);
2. refuses to run if a different `agentrs` package is importable or already imported (the main checkout's package
   must never be mixed in);
3. puts the vendor directory first on sys.path only for the duration of the import, then removes it;
4. checks that every imported module's file is the vendored one.

Nothing here touches any CAM branch, worktree, venv, run directory or credential; the vendored code is plain torch.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
MANIFEST_PATH = VENDOR_DIR / "VENDOR.json"
MODULES = ("agentrs.sl", "agentrs.sl.world", "agentrs.sl.featurize", "agentrs.sl.model", "agentrs.sl.runner",
           "agentrs.sl.learner")


class VendorIntegrityError(ImportError):
    pass


def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def verify() -> dict:
    """{relative path: sha256} of the vendored files; raises VendorIntegrityError if any differs from VENDOR.json."""
    m = manifest()
    out = {}
    for rel, meta in sorted(m["files"].items()):
        data = (VENDOR_DIR / rel).read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if h != meta["sha256"] or len(data) != meta["bytes"]:
            raise VendorIntegrityError(f"vendored CAM file {rel} differs from VENDOR.json (sha256 {h})")
        out[rel] = h
    return out


def _is_vendored(mod) -> bool:
    f = getattr(mod, "__file__", None)
    if f is not None:
        return Path(f).resolve().is_relative_to(VENDOR_DIR)
    paths = [Path(p).resolve() for p in getattr(mod, "__path__", [])]
    return bool(paths) and all(p.is_relative_to(VENDOR_DIR) for p in paths)


_CACHE: SimpleNamespace | None = None


def load() -> SimpleNamespace:
    """The vendored modules as a namespace: world, featurize, model, runner, learner (+ commit, sha256)."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    hashes = verify()
    pre = sys.modules.get("agentrs")
    if pre is not None and not _is_vendored(pre):
        raise ImportError("a non-vendored 'agentrs' package is already imported; the CAM adapter only runs the "
                          "vendored copy (crucible6/learners/cam/vendor)")
    if pre is None and importlib.util.find_spec("agentrs") is not None:
        raise ImportError("an 'agentrs' package is importable from this environment; refusing to shadow it")
    added = str(VENDOR_DIR)
    sys.path.insert(0, added)
    try:
        mods = {name: importlib.import_module(name) for name in MODULES}
    finally:
        if added in sys.path:
            sys.path.remove(added)
    for name, mod in mods.items():
        if not _is_vendored(mod):
            raise VendorIntegrityError(f"{name} was not imported from the vendor directory ({mod})")
    m = manifest()
    _CACHE = SimpleNamespace(world=mods["agentrs.sl.world"], featurize=mods["agentrs.sl.featurize"],
                             model=mods["agentrs.sl.model"], runner=mods["agentrs.sl.runner"],
                             learner=mods["agentrs.sl.learner"], commit=m["source_commit"], sha256=hashes,
                             source_ref=m["source_ref"])
    return _CACHE
