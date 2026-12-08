# ARCH-X3 references — verification log (2026-12-08)

A helper agent checked each item against the page listed here (arXiv abs, PMLR, OpenReview or ICLR virtual, NeurIPS
proceedings, Crossref DOI record), working only from the web. Status meanings: V = title, authors, year and venue
confirmed; P = partly confirmed, with the caveat stated. Only the content noted in the right-hand column was checked;
nothing else about these papers is claimed here.

| key | status | citation | source fetched | content checked |
|---|---|---|---|---|
| scholkopf2021crl | V | Schölkopf, Locatello, Bauer, Ke, Kalchbrenner, Goyal, Bengio. *Toward Causal Representation Learning*. Proc. IEEE 109(5):612–634, 2021. arXiv 2102.11107, DOI 10.1109/JPROC.2021.3058954 | crossref + ar5iv 2102.11107 | Sec. IV states the Sparse Mechanism Shift hypothesis |
| parascandolo2018icm | V | Parascandolo, Kilbertus, Rojas-Carulla, Schölkopf. *Learning Independent Causal Mechanisms*. ICML 2018, PMLR 80:4036–4044 | proceedings.mlr.press/v80/parascandolo18a | competing experts specialise to independent mechanisms |
| goyal2021rim | V | Goyal, Lamb, Hoffmann et al. *Recurrent Independent Mechanisms*. ICLR 2021. arXiv 1909.10893 | arxiv.org/abs/1909.10893 | modular recurrent mechanisms, sparse communication |
| bengio2020metatransfer | V | Bengio, Deleu, Rahaman et al. *A Meta-Transfer Objective for Learning to Disentangle Causal Mechanisms*. ICLR 2020. arXiv 1901.10912 | arxiv.org/abs/1901.10912 | adaptation speed under sparse shift as a structure signal |
| barreto2017sf | V | Barreto, Dabney, Munos et al. *Successor Features for Transfer in Reinforcement Learning*. NeurIPS 2017. arXiv 1606.05312 | arxiv.org/abs/1606.05312 | SF + GPI for transfer across reward functions |
| nagabandi2019mole | V | Nagabandi, Finn, Levine. *Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL*. ICLR 2019. arXiv 1812.07671 | arxiv.org/abs/1812.07671 | EM with a Chinese-restaurant-process prior over a mixture of dynamics models |
| xu2020imgp | V | Xu, Ding, Zhu et al. *Task-Agnostic Online RL with an Infinite Mixture of Gaussian Processes*. NeurIPS 2020. arXiv 2006.11441 | papers.nips.cc (2020 abstract page) | mixture of GP dynamics experts, online sequential VI |
| adams2007bocpd | V | Adams, MacKay. *Bayesian Online Changepoint Detection*. arXiv 0710.3742, 2007 (preprint) | arxiv.org/abs/0710.3742 | exact online run-length inference |
| gershman2010context | P | Gershman, Blei, Niv. *Context, learning, and extinction*. Psychological Review 117(1):197–209, 2010. DOI 10.1037/a0017808 | crossref + Princeton record | latent-cause inference explains context-dependent learning, extinction and renewal; spontaneous recovery is NOT confirmed from the abstract, so it is not cited for that |
| friedman1998dbn | V | Friedman, Murphy, Russell. *Learning the Structure of Dynamic Probabilistic Networks*. UAI 1998. arXiv 1301.7374 | arxiv.org/abs/1301.7374 | structure scoring and search for DBNs |
| pitis2020coda | V | Pitis, Creager, Garg. *Counterfactual Data Augmentation using Locally Factored Dynamics*. NeurIPS 2020. arXiv 2007.02863 | arxiv.org/abs/2007.02863 | local causal models; counterfactual transitions |
| wang2022cdl | V | Wang, Xiao, Xu, Zhu, Stone. *Causal Dynamics Learning for Task-Independent State Abstraction*. ICML 2022, PMLR 162. arXiv 2206.13452 | proceedings.mlr.press/v162/wang22ae | sparse causal dynamics model gives a task-independent abstraction |
| mendez2021compositional | V | Mendez, Eaton. *Lifelong Learning of Compositional Structures*. ICLR 2021. arXiv 2007.07732 | arxiv.org/abs/2007.07732 | learn the composition first, then adapt components |
| kessler2023worldmodels | V | Kessler, Ostaszewski, Bortkiewicz et al. *The Effectiveness of World Models for Continual Reinforcement Learning*. CoLLAs 2023, PMLR 232. arXiv 2211.15944 | proceedings.mlr.press/v232/kessler23a | task-agnostic world-model agent for continual RL |
| liu2025online | P | Liu, Fu, Du, Lee, Lin. *Continual Reinforcement Learning by Planning with Online World Models*. ICML 2025, PMLR 267. arXiv 2507.09177 | proceedings.mlr.press/v267/liu25p | Follow-The-Leader shallow online world model, MPC planning, "immune to forgetting by construction", regret bound; closed-form updates NOT confirmed from the abstract |
| kearns2002e3 | P | Kearns, Singh. *Near-Optimal Reinforcement Learning in Polynomial Time*. Machine Learning 49:209–232, 2002 | crossref record; attribution of the simulation lemma confirmed only via a secondary source (arXiv 2406.16249) | simulation lemma (used in T6; proof restated in Appendix A) |
| kearns1999factored | V | Kearns, Koller. *Efficient Reinforcement Learning in Factored MDPs*. IJCAI 1999 | ijcai.org/proceedings/1999/106 | sample complexity scales with DBN parameters, not states |
| howard2021cs | V | Howard, Ramdas, McAuliffe, Sekhon. *Time-uniform, nonparametric, nonasymptotic confidence sequences*. Ann. Statist. 49(2), 2021. arXiv 1810.08240 | arxiv.org/abs/1810.08240 | uses Ville's maximal inequality for non-negative supermartingales |
| rahimi2007rff | V | Rahimi, Recht. *Random Features for Large-Scale Kernel Machines*. NIPS 2007 | papers.nips.cc/paper/3182 | random Fourier features |
| peters2016icp | V | Peters, Bühlmann, Meinshausen. *Causal inference by using invariant prediction*. JRSS-B 78(5), 2016. arXiv 1501.01332 | arxiv.org/abs/1501.01332 | invariance across environments identifies causal predictors |
| milan2016fmn | V | Milan, Veness, Kirkpatrick et al. *The Forget-me-not Process*. NIPS 2016 | proceedings.neurips.cc 2016 abstract page | non-parametric piecewise-stationary repeating sources; one model per segment type |
| jerfel2019mixtures | V | Jerfel, Grant, Griffiths, Heller. *Reconciling meta-learning and continual learning with online mixtures of tasks*. NeurIPS 2019. arXiv 1812.06080 | proceedings.neurips.cc 2019 abstract page | Dirichlet-process mixture of meta-learned priors |
| seitzer2021cid | V | Seitzer, Schölkopf, Martius. *Causal Influence Detection for Improving Efficiency in RL*. NeurIPS 2021. arXiv 2106.03443 | proceedings.neurips.cc 2021 abstract page | state-dependent causal influence of actions |
| shapiro2011crdt | V | Shapiro, Preguiça, Baquero, Zawirski. *Conflict-free Replicated Data Types*. SSS 2011, LNCS. DOI 10.1007/978-3-642-24550-3_29 | crossref record | bibliographic record only |
| kirkpatrick2017ewc | V | Kirkpatrick, Pascanu, Rabinowitz et al. *Overcoming catastrophic forgetting in neural networks*. PNAS 114(13), 2017 | crossref record | bibliographic record only |
