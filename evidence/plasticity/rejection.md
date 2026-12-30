# Replay the complete search with safe early exit

This check uses only the old trajectories. It does not add a panel.
Neither sign can lose error as further rows arrive. Count identical
input and output pairs once with multiplicity. Start with the most
variable readings. If a candidate's best partial loss, reachable size
and number of stored signals already miss the worst retained member,
including an exact tie placed at the back, reject it immediately.
Duplicates of a live genome cannot change selection.

    g++ -Wall -Wextra -O3 -fPIC -std=c++17 -shared race.cpp -o race.so
    python -B racing.py
    python -B cost_report.py

The first two commands require the original library in design.md and
create costs.jsonl. The last reads the compressed record archive.
Every retained graph, loss, sign, size, register mask and observed
mistake count matched at each of 1,664 schedule checkpoints. Full
chronological regeneration checks the original incumbents and counts.
This is exact for the replayed search. No estimate of a quality change.

Staged search dropped from 27,525,120 to 3,836,826 simulated ticks and
from .725 to .278 CPU seconds. But the stronger wide16 competitor now
takes .219 seconds for 91.38% against 90.99%. Total CPU is not proportional
to simulated tick count. Each measurement covers the optimizer call and
its data preparation, excluding training, task simulation, fresh export
and final scoring. Time measurements are short and machine-specific.
Keep the veto. The remaining method check must include acquisition and
the cost of failed proposals as well as fresh reproduction.
