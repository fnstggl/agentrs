# Python round one: the alternative is too brittle

Frozen implementation ba3640b. All 96 trajectories reproduced, including
their censored searches. Each buyer sees 32 reset strings or 384 prefix
answers, using two CSV calls or one lexer call per prefix. At 16 the
primary solved 45/512 complete CSV streams and 110/512 shell streams.
It exported only one and three graphs respectively. Frozen scores
unchanged after refit at 32. Fourfold cold at 16 got 94 and 170.
Revised at 32 primary got 0 and 465, cold 140 and 465. Both
instantaneous controls scored 512. Keep these negatives.

Across 64 changed-case buying opportunities, 41 fell back. In the
23 remaining purchases the priority learned on numbers refuted a
merge at its specific target 9 times (first available 0/24, shortest
1/24). Even replaying a forecast-conditioned plan without real feedback
found wrong merges. The 9 matches to the proposed change were each
followed by a wrong prediction somewhere else in the same reply.
Reopen.observe requires all 12 answers, so zero proposed alternatives
were accepted directly. Evidence persisted in the search, but no
direct structural transfer can be credited. Exhaustive search also
often ran out of visits before returning any consistent theory.

Raw bundle: archive.unpack([HERE/'receipts0.txt']) returns filename to
text. score.py reproduces score.txt. Rows give fit size, arm, exact
streams /512, bits /12288, exports /4 and lower bound on incorrect
bits under arbitrary outputs on the same state and action. CPU is
measured separately in microseconds. Blind uses an extra imagined
planner and is not cost matched. audit.py launches isolated Program
deployments. replay.py compares everything except clocks. 556 of 704
slots actually deployed. All missing slots count zero. No G2 credit.
