# Knowledge repository (swm2.knowledge)

Plain files, versioned by git; written only through `swm2.knowledge.Repository` transactions.

- `entries/<kind>/<id>.md`: one typed entry per file. Header lines `key: value` (strings raw or JSON-quoted,
  structured values JSON), one blank line, then the body in plain language.
  kinds: fact, rule (business knowledge), mechanism (world-model hypothesis, opaque payload), skill (program
  reference, opaque payload), example (worked example), question (docket), episode (evidence record),
  contradiction (conflicting entries + their evidence).
- `entries/<kind>/<id>.payload.json`: the opaque payload; `payload_sha256` in the header must match.
- `briefings/_global.md`, `briefings/<scope path>.md`: curated briefings per scope.
- `journal.jsonl`: one line per transaction.

Every entry has: id, kind, scope (paths where it applies, scope_not where it does not, when / not_when in
words), dated validity (first_seen_t, last_confirmed_t, valid_from_t, valid_to_t, superseded_by, drift),
provenance (derived_from), status (hypothesis / confirmed / contradicted / retired), evidence_for /
evidence_against, a brief of at most 300 characters and a body. Superseded entries are retired, never deleted.
Schema adapted from hermit's MWM memory entries (Apache-2.0; see swm2/knowledge/NOTICE).
