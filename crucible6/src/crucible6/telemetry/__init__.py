"""Crucible run records (directive Part IV 26.1; INTERFACE_CONTRACTS_v5 section 7; docs/OBSERVATORY.md).

One schema, "crucible6.run_record" (v1 = WS-LI's harness record; v2 = v1 + optional fields): telemetry.schema defines
it, emitters write with RunRecordWriter, the Observatory reads with the loader (read-only).
"""
from .schema import (ALL_COUNTERS, ARCH_FAMILIES, COUNTERS, DISCOVERY_LEVELS, EVAL_KINDS, EXTRA_COUNTERS,  # noqa
                     NOT_MEASURED_26_1, NOT_MEASURED_STATUS, PHASES, READABLE_VERSIONS, RECORD_TYPES, RUN_STATUSES,
                     SCHEMA, SCHEMA_VERSION, V1_RECORD_TYPES, RunRecordError, SchemaError, counters,
                     experience_block, make_counters, not_measured_block, validate_record)
from .writer import RunRecordWriter, compute_block  # noqa: F401
from .loader import RunRecords, find_telemetry, is_append_of, load_run, load_tree, read_run_record  # noqa: F401
