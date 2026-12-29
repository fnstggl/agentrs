# Local comparison at the same current observation budget

No human data have been collected. This is an instrument for one narrow question. Can the participant and the protected investigator each predict a new device's response from the same eight initial examples and, in one condition, four measurements of their choice? The device is simulated. General human learning efficiency is outside this test.

Use the CPU setup from [the README](README.md). Start one of the following commands on a facilitator's computer. Give each participant only the terminal interaction, without source, state or a view of the answer generator. The script makes no network calls and saves no file.

```sh
python evidence/paired_session.py 8
python evidence/paired_session.py 12
```

The participant sees five scalar settings per example and a measured response. There are 48 candidate measurements. The budget is fixed in advance. Responses are noisy. The objective is to minimize mean squared prediction error on 16 later settings. Inputs and answers are shown at sufficient precision to round-trip the model's float32 observations. The participant selects distinct offers by index. The machine uses the same initial rows and candidate inputs but selects independently. Each commits to its measurement sequence before seeing the grading inputs. No answers arrive during prediction.

After the responses are final the protected solver runs once on its own decisions, then again on the participant's chosen measurements. The latter is a diagnostic of the informativeness of those rows for this solver. It cannot grade how well a human reasoned. The two agent results must coincide at eight rows. The numeric receipt includes the seed after completion, numbers of examples and queries, chosen rows, the three scores, timings and machine practice cost. A label of manual entry does not prove the respondent was human. The source is inspectable, so the terminal is suitable for supervised sessions only.

## What would count as evidence

Before collecting data, freeze a sampling plan, number of independent participants, allowed aids, time policy, score, assignment to eight versus twelve, and exclusion criteria. Use new draws, with no reuse of a completed seed in a subsequent session. Do not let the machine learn from participant answers. Use informed, voluntary participation and keep individual data out of this repository. Report participant and problem uncertainty separately. Measure the interaction between agent type and the number of labels, alongside absolute quality in each arm.

The shared budget controls current observations. It does not equate prior experience, arithmetic capacity, access to a problem-specific hypothesis language or compute. The agent gets 1,376 base practice labels plus 768 direction labels per device history. A person brings a lifetime of other knowledge. This instrument cannot compare acquisition from a common starting state. For that stronger question a separate matched familiarization phase and multiple independently constructed domains are required. A calculator, a programming environment and unaided mental prediction are different conditions. Never pool them.

The tests in [test_session.py](test_session.py) use a constant synthetic respondent. Those calls and any other simulated interactions are excluded from human results.
