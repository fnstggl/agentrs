# First revision. Compose on the way to a decision

Single-step edits are insufficient even with perfect selection.
Given the Reheat minimum on Plain at 16, the best joint
change or no change would average .8919 on Fade and .8349
on Trail. The independent cold Medoid scores .9045 on Fade
and its Minimum .8830 on Trail. The [reach](reach.py)
calculation grants the selector full answers, refits from
zero on the paid prefix and considers all legal joint
changes of this type. At 32 even the best such change
on Active cannot improve either mean. A temporal change
alone could attain the reference mean on both.

Keep all methods, consumers, practice and prices. Change
how proposed edits are composed. Retain the original
graph in the competition. From the same Reheat minimum
make 12 separate 1,600-step tempered walks. Draw operations
using the preferences learned for the initial proposal bank.
Half the proposals explore uniformly. For the rest take
the highest initial score among 16 draws. Apply the same
relative transposition, temporal edit or both to the
current graph. This allows multiple repairs across presets,
including isolated speed and older-source changes. Keep
the structural mode fixed to isolate the effect. Use
identical random numbers across preferences, including
an acceptance draw even on downhill moves. Evaluate each
new proposal by the same conventional constrained fit as
Reheat and release the best paid loss including the
original. Record best visits, accepted edits, duplicate
endpoints, scored work and replay. The new inference
control uses uniform proposals and the same walk.

Cross the joint predictor, its two individually trained
scores, exchanged outcomes, ordinary paid loss and no
preferences. Compare with exact replay, the earlier single
step, all previous alternatives and the best independent
solver. Count the full initial search, features, parameter
retrieval and all rejected steps. This is a test of
proposal credit. Successful cooling alone cannot be
credited to training.
