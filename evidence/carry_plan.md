# Why do the first four replies sometimes make a prediction worse?

Exploratory diagnosis selected after seeing high losses following four purchases in refine_panel. No new confirmation claims. Recreate all 48 soft runs including every purchase and five checkpoints. For each graph refresh, check whether the previous signed tree dropped out of the coarse top 32. Keep exactly one previously selected signed tree if necessary, evicting the last coarse finalist. Refit under all 125 edits. Compare both with the old purchase sequence forced and with new independent purchases. Every arm still considers the same number of fits. If the error comes from losing a good tree in the coarse search, this intervention should immediately help on high-loss refreshes, including with identical evidence. If it comes from an errant final ranking or an unavailable operation, the tree may stay available without being selected. Include the old program itself freshly refit at 12. Report the entire learning curve and the mean after the first purchase. Reassess 32 and retain harms.

```sh
python evidence/carry_study.py {0..11} > carry_panel.jsonl
python evidence/carry_study.py read carry_panel.jsonl
```
