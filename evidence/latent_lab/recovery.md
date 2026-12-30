# Frozen playback and re-induction are different checks

The archive in a2b9d125 is unchanged. Following executor recovery we ran
both Node entry points from the evidence directory with Node 24.24.0
(ICU 78.3). The original V8 host version was unavailable.

* `node latent_lab/replay.js --search` stopped at line 18. For block 201,
  grapheme, uniform, the fifth probe score changed from 24.381645975334415
  to 24.38164597533441 and the count of simulated actions from 2369545
  to 2369429. Frontiers at a tie can differ. Do not assume a common trace.
* `node latent_lab/replay.js` stopped at check.js:10. In block 201 word,
  the same later word 335015050305 returned 111011000100 in Node against
  111011000110 in the original run. This check correctly refused the data.
* `node latent_lab/port.js` compares every re-induction without skipping
  differences. drift1 through drift8 are consecutive four-case groups
  of its JSONL output. Each change lists path, old value and new value.
  All eight word live graphs differ and seven purchase sequences differ.
  Whole word streams at 16 went from 135 to 177 of 1024 in the second
  runtime. A service comparison with `node latent_lab/port.js --held`
  finds 128 changed word answers and no changes to other held labels.
  Live grapheme and both live control graphs agree everywhere. Even there
  the uniform control changed two grapheme and one of each control graph.
  Results from different hosts must not be pooled or treated as paired.
* The four held files materialize the public synthetic questions and
  labels regenerated in the original V8 service after acquisition. They
  were not exported before the trial, so this is a reconstruction, not
  independent host provenance. They are for scorer replay only.
* `python3 -I latent_lab/verify.py` checks the original live program bytes
  in lab.graph.Program, in a new isolated interpreter per fit. All 64
  matches at 16 and 32, including heads, whole streams, bits and final
  responses. verify.jsonl records block, source index, fit, SHA-256 of
  the supplied program string, head and the three scores. The code is
  independently implemented within the project. External signoff is open.

Keep this source retired. New studies should freeze the reference
service implementation and quantize scores before beam pruning.
