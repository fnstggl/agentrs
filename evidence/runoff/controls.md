# Control clarification before the first learner evaluation

The implementation at b558276f runs the shuffled control by permuting
the 22 joint replies **within** each practice episode. This preserves
orientation and the difficulty of each setup. The preregistration
called for shuffling **across** episodes. An independent reader caught
this discrepancy during training. Keep the entire original run as an
additional negative. Add the intended control as cross, using an
independently randomized cyclic derangement of every column of joint
responses among the 100 public rows in each practice block. Keep the
opening and solo data in both, reuse the same masks and optimizer
schedule and charge all three runs. Cross can corrupt the meter sign,
so differences from this arm alone do not establish the value of
correct feedback. No new purchase, label or score.

Each consecutive 100-episode block uses five passes of four batches.
Half the masks in expectation reveal a prefix, half a random subset,
each with 0..20 later observations available. Only held joint
responses enter the masked loss. The additional reconstruction term
uses observed solos and joint probes with weight 0.25. The fixed
control and shared gain fit are assessed at deployment.
