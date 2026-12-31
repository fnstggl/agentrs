# Independent review of action credit and live purchases

Use the evidence directory, matching CPU PyTorch and NumPy versions and a single thread. Set DIRECTORY to an empty directory for the public records. STATE is the separately reproduced state directory containing training/real/10000.pt, credit/0.pt through credit/99.pt and credit/{live,scramble,blind}.pt. The default state location is the one used by the training commands. The reader verifies checkpoint signatures before inference. No fitting, meter calls or new assessment draws occur in this check.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m runoff.buyer_data unpack "$DIRECTORY"
python -B -m runoff.review.check_buyers "$DIRECTORY" "$STATE" | cmp - runoff/review/check_buyers.json
python -B -m runoff.review.check_credit "$STATE" | cmp - runoff/review/check_credit.json
python -B -m runoff.review.check_turns "$DIRECTORY" | cmp - runoff/review/check_turns.json
python -B -m unittest runoff.review.test_check_buyers
```

## Training evidence

Regenerate the 10,000 practice outcomes from [the earlier independent reader](training_check.md) and reconstruct the random partition of the 22 measured contacts for each record. The six validation labels, five common contacts and four candidate actions are disjoint. Reveal zero to five common contacts before branching. Test stopping, each single addition, then each addition with the common contacts completed. Hidden entries are explicitly removed before the recurrent calculation. The reader reconstructs 90,000 branch forecasts and compares all recorded feature, credit, stop, prefix, action and reservation tensors. The original branch forecasts themselves were not archived. The 80,000 credit targets match exactly. They subtract the stop value and charge one reading or all remaining readings up to six at 1/128 each.

The same public parameters reconstruct the prediction digests, preferences, errors and score summaries on all 1,000 reserved records. Their outcomes were excluded from fitting the action scorers. The recurrent writer had previously used all 10,000 episodes. The live model's selected mean net short and delayed credits here are −0.000664 and −0.005693. The blind scores are +0.001585 and −0.005292. All are surrogates on noisy short lines. They cannot establish gains on long goals or a reliable stopping policy. The rotation tape uses nonzero offsets on the 9,000 fit rows. The optimizer trajectory was not replayed.

## Purchases and numerical results

The [independent recurrent calculation](writer_check.md) reconstructs each decision using only words and responses already purchased. A separate action calculation builds six fields for the mask, budget and inlet visits, and 21 additional fields from binding, capacity, timing, calibrated gain, forecast and contact statistics. The blind arm ranks solely on the first six. The entropy arm uses p(1−p) for the two directed masses combined. No offered combined mass exceeded one. Rank every unused contact with the earliest index on an exact tie. Check each prefix digest, frozen state hash, 22 values, 22 signed forecasts, selected word and remaining budget. After the six discretionary actions, verify that all unused contacts were purchased in fixed menu order. Reconstruct the 32 noisy replies separately by setup and purchase index. The contact and work reader then aggregates all turns and paid resources against the report.

All five buyers on 80 setups reproduced exactly, including 2,400 choices, 52,800 preferences, 52,800 forecasts, 12,800 outcomes and 72,800 ticks. The blind order is [0,1,2,3,4,8] on every setup, with 400 tied maxima. The delayed buyer produced 80 orders and 79 distinct sets. Its best available net estimate was negative on 409 of 480 choices, versus 219 short, 480 blind and 312 scrambled. Purchase was compulsory. Entropy is on a different scale. The squared errors in the receipt are against the selected next noisy observation, which changes with the policy. The five tapes for each setup are paired and do not multiply the number of independent groups.

The credit replay took about 58 CPU seconds and the buyer replay about 17. This audit takes learned tensors as inputs and shares PyTorch kernels. It verifies consistency of the recorded information flow and scores. It does not authenticate historical process separation, optimizer updates or timing. Graph selection and downstream deployment are outside this reader.
