# Third-party research code

Separate checkouts at pinned commits under `$AGENTRS_UPSTREAM` (default `/home/user`); nothing of theirs is in this repository. `python -m swm2.investigation.upstream` fetches them; `upstream.where` refuses a wrong commit or modified files.

| Repository | Commit | Used how | Where |
|---|---|---|---|
| sapientinc/hrm-text | aaa948ea674fd84b7bc455c9cfb455ecfefdf914 | class `HierarchicalReasoningModel` imported unmodified, one of four reasoning cores | `upstream.hrm`, `core.py` (`hrm`) |
| microsoft/ticl | 4d60af2dcec2182b389d24bc889a0a32b7984e37 | `MLPModelDecoder` (MotherNet) imported unmodified: parent state to all weights of a specialist | `upstream.mothernet`, `investigator.py` |
| mbzuai-oryx/loopedwsp | faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd | supplied weights executed as a privileged positive control, zeroed weights as negative control | `upstream.loopedwsp`, `test_upstream.py` |
| zgcagi/recurloop | c09c0768f03eb2798aa5ecbb83811c8275ff08ce | read only, not imported | |
| rssalessio/icpe | 032a7deddf9266361e8ac0be95bb081585a53ff0 | class `ICEDQN` (networks, buffer, target networks, learning rule) imported unmodified and trained on the delayed-value problems as a published opponent | `upstream.icpe`, `published.py` |
| facebookresearch/jepa | 51c59d518fc63c08464af6de585f78ac0c7ed4d5 | read only, not imported | |

**Replaced boundaries of HRM-Text:** its packed flash attention needs a GPU package (`flash_attn_interface`) and is replaced by the same attention over padded sequences (`upstream.attend`; values and gradients tested against torch and against an independent version). Its truncated gradient (last 2 to 5 steps) is replaced by the full one through all cycles. No training script, tracker or web service of any of them is run.

**Replaced boundaries of ICPE:** its tracker, table printer, solver and bandit base class (`wandb`, `tabulate`, `cvxpy`, `gymnasium` ...) are inert stand-ins during the import and are removed afterwards; nothing is reported anywhere. The loop that plays the problems is mine, written after its `train`, because the original can only play bandits.

**Not used, with reasons.** *Recurloop:* a recurrent-reasoning trainer for language-like tasks; its questions (how many passes, which gradient) are answered here with the HRM core and the capacity runs of the A40 worker, and it brings no component that the problems of this track miss. *JEPA:* self-supervised video and image prediction with pretrained checkpoints; there are no images here, pretrained models are forbidden inside the learner, and no experiment of this track is limited by raw perception. Both remain "read only"; that is a gap against the directive's list, not a result.
