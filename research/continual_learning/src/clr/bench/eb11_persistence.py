"""E-B11 — persistent parametric learning: train, save, kill, restart, evaluate with retrieval disabled
(DIRECTIVE Part 5 §25 E-B11, §29 level 7). A PROTOCOL wrapped around a base family; the evaluator implements it.

The generator returns the base family's episode (default E-B4, hidden recurring mechanisms) re-labelled "E-B11"
with ``protocol["restart"]`` describing exactly what the evaluator must do. Nothing about the hidden structure
changes; see the base family's docstring for it.

Restart procedure (normative; evaluator-side, PROTOCOL §2 "Persistence check")
-------------------------------------------------------------------------------
0. ORIGINAL CHECKPOINT: right after construction (before any event) the evaluator stores ``state_dict()`` as the
   reference S_0 and scores every capability with it (``R_orig``).
1. Train a learner process on events [0, r] for every restart point r in ``restart_at`` (ascending).
2. At r: query the dev_anchor and sealed inputs of every capability -> O_pre (float64 copy); call ``state_dict()``,
   serialise it (pickle protocol 5 / npz) to a file, fsync, record sha256 and file bytes (= persistent bytes).
3. Kill the learner process with SIGKILL (no shutdown hooks; anything not on disk is lost).
4. Spawn a FRESH interpreter (multiprocessing "spawn" or subprocess) with the same thread counts and environment,
   record ``clr.verify.numerical_env()``, rebuild the learner from its registered constructor and resolved config,
   ``load_state_dict`` from the file, and DISABLE RETRIEVAL: learners must declare
   ``uses_retrieval_at_inference`` (attribute, default False) and, if True, implement ``set_retrieval(False)``;
   learners that cannot disable it are reported with retrieval on and are NOT counted as persistent-parametric.
5. Query the same inputs -> O_post. Report separately: bitwise equality of the float64 outputs (``np.array_equal``),
   max absolute and max relative difference, and whether thread counts / BLAS kernels matched. Never call
   tolerance equality "bitwise".
6. Continue training on (r, next restart point] in the restarted process. A never-restarted TWIN run (same seed,
   same events) gives the reference R matrix; report per-row bitwise / tolerance agreement and the §11 C/D metrics
   of both runs.
7. Persistent improvement = score(after final restart, retrieval disabled) - R_orig, per capability (sealed
   split), with 95% intervals over seeds. This is the quantity E-B11 is about: what the learner keeps in its own
   persistent parameters/statistics, versus an episodic store.
Negative controls (must be detected): (a) restart WITHOUT loading the state (fresh construction) must score like
R_orig; (b) loading a state with one array perturbed by one ulp must fail an ``integrity_manifest`` check when the
learner implements one, and must change O_post otherwise; (c) a learner whose predictions secretly read the raw
training archive at inference must be flagged by step 4 (outputs change when retrieval is disabled).
"""
from __future__ import annotations

import copy

from .contract import Episode, resolve

FAMILY, VERSION = "E-B11", "1"

DEFAULTS = dict(base="E-B4", base_config={}, restart_fracs=[0.5, 1.0], tolerance_abs=1e-9)
KNOBS = {"base": "base family id (any supervised E-B family)", "base_config": "config of the base family",
         "restart_fracs": "restart points as fractions of the event stream (1.0 = after the last event)",
         "tolerance_abs": "absolute tolerance reported next to bitwise equality"}
PRESETS = {"calib": {}, "revision": dict(base="E-B6"), "long": dict(base="E-B8", restart_fracs=[0.25, 0.5, 0.75, 1.0])}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    from . import FAMILIES
    base = FAMILIES[cfg["base"]].make(dict(cfg["base_config"]), seed)
    ep = copy.copy(base)
    n = len(base.train_events)
    restart_at = sorted({min(n - 1, max(0, int(round(f * n)) - 1)) for f in cfg["restart_fracs"]})
    ep.family, ep.version, ep.config = FAMILY, VERSION, {**cfg, "base_resolved": base.config}
    ep.protocol = {**base.protocol, "metrics": ["B", "C", "D", "E"],
                   "restart": {"restart_at": restart_at, "original_checkpoint": "state_dict() before event 0",
                               "kill": "SIGKILL", "spawn": "fresh interpreter, same thread counts",
                               "retrieval": "disabled (uses_retrieval_at_inference / set_retrieval(False))",
                               "compare": ["bitwise", f"abs<={cfg['tolerance_abs']}", "max_rel"],
                               "twin_run": True,
                               "negative_controls": ["no_load", "one_ulp_tamper", "hidden_archive_read"]}}
    ep.private = {**base.private, "base_family": cfg["base"]}
    return ep
