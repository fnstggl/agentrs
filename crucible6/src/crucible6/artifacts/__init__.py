"""Evaluator-side artifact system for milestone M2 (INTERFACE_CONTRACTS_v2 section 6; MASTER_SPEC Parts 8, 25).

Ruling L4: artifact identity lives here, never in the world state, never in an observation, never in a learner
process. The world transition knows bonds, excitation, marks and chemistry; it never learns that an "artifact"
exists. This package only reads states and events.

* ``labelling`` -- artifact support and canonical component labels (6.1, 6.2);
* ``tracker``   -- persistent ids across ticks (create / merge keeps the older id / split keeps the id on the
  larger part / dissolve), ``part`` provenance, builder and user attribution, lineage records, shape hashes (6.3);
* ``probe``     -- the counterfactual removal probe with null and placebo controls and a structured verdict (6.4,
  acceptance E5);
* ``lineage``   -- dependency edges and depth, reuse, lineage JSONL and tracker checkpoints (6.5, 6.6);
* ``backends``  -- the world + transition the system runs on (ref; the M2 prototype for development only);
* ``recordbook`` -- v4 records as artifacts: author (INSCRIBE) and reader (READ) attribution, motion with matter,
  destruction (contract v4 3.5, 3.8); kept in ``TrackerState.book``;
* ``claimstrip`` -- the E9 claim-strip helper: c6claim/1 claims decoded from bonded record strips or dictated symbol
  streams through ``evalx.science``'s parser (never raises; MALFORMED) (contract v4 6.1-6.2, N17);
* ``trackd``    -- Track D (scripted, privileged, DIAGNOSTIC) construction controllers that show the world PERMITS
  construction (E3/E4/E5). Track D output is never evidence that a learner invents (MASTER_SPEC Parts 16, 18, 25).
"""
from .labelling import components_bfs, degree, label, labels_of, support  # noqa: F401
from .spec import ArtifactSpec  # noqa: F401
from .tracker import (ArtifactInfo, Tracker, TrackerState, describe, footprint, root_of, shape_hash,  # noqa: F401
                      subtree, track_sequence)
from . import probe  # noqa: F401  (module: removal, run_branches, probe_with_controls, run)
from .probe import loose_matter_placebo, probe_with_controls, removal, run_branches  # noqa: F401
from .lineage import (LineageLog, dependency_edges, depth, evaluate_dependencies, reuse_events,  # noqa: F401
                      reuse_summary, track_store)
from .backends import Backend, prototype_backend, ref_backend, ref_v2_available, store_backend  # noqa: F401
from . import claimstrip, recordbook  # noqa: F401  (v4: records as artifacts; the E9 claim-strip helper)
