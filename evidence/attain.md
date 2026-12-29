# How much could a blind plan learn?

[Supplement to the development plan](panel_plan.md) · [Code](lab/blind.py) · [Outcomes](panel_controls.json)

Added during the development comparison. The original controls stay in the record. This stronger benchmark is exact only under the following distribution. Half of consoles map each button to itself. The others use a uniform permutation. Commissioning identifies two possible drivers with identical signed settings. Each driver is equally likely. The judge grades configurations where they disagree. Button presses cost .005 and a measurement costs .03. These are structural assumptions, supplied to both analytical controls.

A blind plan may use the entire commissioning table. Afterward its reader can learn from true observations but its buyer must stick to a script. Write a binary code for each button, one bit per measurement indicating whether its toggle is active. Two possible drivers can be distinguished exactly when their codes differ. Thus the planner groups buttons by identical code prefixes. Pressing changes the current mask, and reading splits each existing group by that mask. Within the shuffled half the chance of ambiguity is the fraction of the 15 unordered pairs still grouped. In the direct half only the two candidate positions matter. The exact value at commitment equals one minus half the mixture probability of ambiguity.

Dynamic programming checks each useful next mask, immediate commitment, minimum direct movement and an optional reset followed by presses. A useless read can be skipped. More than one reset or an extra pair of identical presses without an intervening read cannot improve the outcome. Only the script is passed to the buyer. The solver normalizes the two known candidates to the first two slots. Short schedules may use less than the cap.

The adaptive control presses an apparent driver first, then other unused buttons until one of the two candidate settings changes. It measures immediately and ends. Under shuffled bindings the first relevant button has probability (6−i)/15 at position i from 1 to 5. Before this happens no reading can distinguish the drivers. Every remaining new press with room to measure has positive expected value at these prices. This yields an attainable upper bound. Enumerating both drivers for all 15 possible pairs checks both calculations against deployed artifacts.

| Commands allowed | Blind net | Adaptive net | Room for improvement |
|---:|---:|---:|---:|
| 0 or 1 | .5000 | .5000 | .0000 |
| 2 | .7983 | .8083 | .0100 |
| 4 | .8550 | .9153 | .0603 |
| 8 or 16 | .8817 | .9617 | .0800 |

At two commands the requested five-point advantage is impossible on this mixture. At four it would require capturing almost the entire available improvement. The ceiling changes with prices and mechanism. None of these analytical results can establish a learned policy or success on a new domain.

Use `python -m unittest test_blind test_panel` and `python -m lab.attain` in evidence. Each row in panel_controls.json gives seed, board, cap, then blind and adaptive [quality, fee in thousandths, command string]. Every digit is the index in the legal list. All unmeasured disagreement cases have the same correctness under each fitted signed projection, so intersecting their exam sets leaves these scores unchanged.
