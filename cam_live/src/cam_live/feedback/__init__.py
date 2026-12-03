"""cam_live.feedback — generalized environmental feedback and continually learned consequence value (operator directive
2026-12-03 "GENERALIZED ENVIRONMENTAL FEEDBACK AND CONTINUALLY LEARNED REWARD INTELLIGENCE"; docs/RF.md).

Five representations are kept apart (directive section 5):

    A  observed consequences        ``ledger.ConsequenceLedger`` — readings of metrics, as changes, with provenance
    B  predicted consequences       the existing metric-conditioned world model (``predict.world.WorldHeads``): every
                                    consequence the ledger attaches to a decision becomes an ordinary outcome of one of
                                    its queries, so the world model trains on it (nothing new is predicted here)
    C  estimated objective value    ``value.ConsequenceValue`` — a learned, goal-conditioned, uncertainty-aware estimate
                                    of how much verified objective progress a set of observed consequences predicts;
                                    always labelled ``estimate``, never stored or counted as an outcome
    D  information / learning value the existing bootstrap terms (learning progress, realised information value)
    E  verified achievement         the independent verifier and ``reward.integrity.OutcomeLedger`` (unchanged)

    metrics      MetricDescriptor / MetricRegistry: the semantic description of a measurement and its discovery from
                 tool schemas, environment-declared outcome queries and structured results (never invents a metric)
    ledger       ConsequenceLedger: hash-chained, de-duplicated readings -> increments; late readings, corrections,
                 removals and decreases handled so that one consequence is never credited twice
    obligations  ObligationBook: persistent pending measurement obligations with adaptive intervals that survive
                 decisions, objectives and run transitions
    value        ConsequenceValue: the goal-conditioned learned value of consequences (hindsight, return
                 decomposition over verified level changes, bootstrapped ensemble)
    authority    ConsequenceAuthority: anytime-valid prospective evidence that the learned value orders decisions like
                 their later verified progress better than never-trained and fixed controls; the only way the value
                 gains weight in a policy update
    progress     ProgressAssessment: the runtime review's distinction between novelty, procedural completion,
                 environmental consequences, verified progress and pending delayed consequences

Nothing here grants a permission, contacts a platform, or changes what the verifier measures. Measurements are taken
only by measurers that the environment adapter registers for artifacts CAM itself created, through the interfaces
that adapter is already authorized to use.
"""
