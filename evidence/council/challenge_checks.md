# Cold extension engineering checks

Use the existing council/rival.cpp and one C++17 translation unit for
the library, with no extra CPU targets. From the evidence directory run

```sh
mkdir -p work/.cache
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/challenge.cpp -o work/.cache/council_challenge.so
g++ -std=c++17 -O3 -ffp-contract=off council/test_challenge.cpp -o work/.cache/test_challenge
work/.cache/test_challenge
python -B -m unittest council.test_challenge
python -B -m council.test_challenge
```

The last command writes a smoke report to stdout. Its twelve calls use
invented traces and responses only. The wrapper reads the default shared
library or the value of COUNCIL_CHALLENGE_LIB. The call solve(x,y)
returns appeal, ranks and work. Use only appeal and ranks for emission.
The paid-prefix head in work is a diagnostic. Always fit the deployed
head again with the appropriate paid labels, including frozen 16 on
all 32.

The native checks compare 4,032 slot losses with direct full-menu
replays. The largest absolute discrepancy was 1.94e-14 or less. Another
576 Gibbs steps matched explicit sampling on the same uniform draws,
including simultaneous two-voter placements. These cross-check the
update shortcuts while sharing Rule and Data. Python independently
checks head values and marginal likelihood with integer weights and
simulates raw admission by majority, plus grammar, deterministic replay,
work identities and rejection tests. These are developer checks.

Single-thread Linux CPU smoke timings for the entire solver API ranged
from 0.304 to 0.845 seconds. Peak process RSS was 17,696 KiB. These
measurements include the original fit, rejuvenation, forecast, search
and JSON bridge. They exclude test data generation, D01 construction,
scoring and the separate library load. No time guarantee follows.
The extended forecast objective tied the anchor twice and improved in
ten fits. No held performance was measured.

Each solution uses exactly 768 predictive draws with multiplicities.
They are correlated, including possible identical repeats. The maximum
number of slot alternatives is 384 × 48 × 24 + 192 × 552 = 548,352.
Within each step memoization keys the comparison row of the selected
role. Moving that role leaves all other pair directions fixed. Thus
one likelihood per distinct row suffices. Slot multiplicities are
retained in the Gibbs probabilities. Each triple update of the appeal
policy uses both alternative likelihoods. The unconditional family
weights of the rival's finite prior sampler remain an approximation.

The scores counts include shared and new likelihood assessments by
family. Trajectories count their paid words. The 18 sensor terms are
evaluated once per visited sufficient-statistic cell. The separate
anchor_frames, predictive_frames, search_frames and final_frames add
to the simulated synthetic decisions, including replays. The 32
post-sweep seed positions in the 768-element array are 12+24j,
j=0..31. Finalists index 0 always denotes the conventional anchor.
The search loss is the distance to a conditional average forecast.
Its proxy can improve even as actual prediction worsens.
