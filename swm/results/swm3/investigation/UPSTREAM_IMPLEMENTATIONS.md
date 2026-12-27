# Third-party research code

Separate checkouts at pinned commits under `$AGENTRS_UPSTREAM` (default `/home/user`); nothing of theirs is in this repository. `python -m swm2.investigation.upstream` fetches them; `upstream.where` refuses a wrong commit or modified files.

| Repository | Commit | Used how | Where |
|---|---|---|---|
| sapientinc/hrm-text | aaa948ea674fd84b7bc455c9cfb455ecfefdf914 | class `HierarchicalReasoningModel` imported unmodified, one of four reasoning cores | `upstream.hrm`, `core.py` (`hrm`) |
| microsoft/ticl | 4d60af2dcec2182b389d24bc889a0a32b7984e37 | `MLPModelDecoder` (MotherNet) imported unmodified: parent state to all weights of a specialist | `upstream.mothernet`, `investigator.py` |
| mbzuai-oryx/loopedwsp | faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd | supplied weights executed as a privileged positive control, zeroed weights as negative control | `upstream.loopedwsp`, `test_upstream.py` |
| zgcagi/recurloop | c09c0768f03eb2798aa5ecbb83811c8275ff08ce | read only, not imported | |
| rssalessio/icpe | 032a7deddf9266361e8ac0be95bb081585a53ff0 | read only, not imported | |
| facebookresearch/jepa | 51c59d518fc63c08464af6de585f78ac0c7ed4d5 | read only, not imported | |

**Replaced boundaries of HRM-Text:** its packed flash attention needs a GPU package (`flash_attn_interface`) and is replaced by the same attention over padded sequences (`upstream.attend`; values and gradients tested against torch and against an independent version). Its truncated gradient (last 2 to 5 steps) is replaced by the full one through all cycles. No training script, tracker or web service of any of them is run.
