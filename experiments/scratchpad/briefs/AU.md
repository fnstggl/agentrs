# AU — operational autonomy (amendment "OPERATIONAL AUTONOMY"). Commit prefix `cam live [AU]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/harness/auth/** (policy, default_policy.yaml and
configs/authorization.yaml kept byte-identical), src/cam_live/harness/{sandbox.py,sandbox_host.py,http_api.py,internal.py,
operator_requests.py,publishing.py,credentials.py,factories.py,env.py}, tools/authorize_live.py, tests/harness/** (not
tests/harness/skills/** — SG's), docs/AUTONOMY.md, docs/status/AU.json, docs/change_requests/AU.md. Not: browser.py,
discord*.py unless a defect needs it (then change request).
Work: (1) a capability audit for every bullet of the amendment (research APIs / MCP servers / libraries / services; read
docs; generate integration code; inspect and test third-party tools in isolation; reusable skills from integrations;
account registration where automated registration is explicitly permitted; requests for operator help; using approved
integrations without repeated intervention; learning from consequences) — for each: exists (with the executed check),
needs implementation (then implement it here), or needs a resource from the operator (exact item). (2) Standing
authorization: a signed-record / policy profile for routine, reversible operations within CAM's designated
infrastructure (its own Discord server, public web reading, sandboxed development incl. package installation from
registries with network approval rules, website deployment to operator-provided hosting, management of its own digital
resources, publishing through approved integrations) without per-item approval; and retained approval for new external
permissions, financial commitments, consequential irreversible actions, sensitive data access. Narrow revocable scoped
credentials (email, domain / DNS, hosting, API tokens) entered by the operator through harness/credentials.py, never in
learner observations or logs; resource limits; transparent automated identity; emergency stop. Hard constraints
(X-HUMAN-VERIFICATION, X-USER-ACCOUNT, X-PLATFORM-ADAPTER) stay; account registration only where the service explicitly
permits automated registration and never through CAPTCHA / verification circumvention. (3) docs/AUTONOMY.md: the
infrastructure the operator would provide (dedicated email, domain, hosting, scoped API credentials), how each is
entered, what CAM can then do on its own — without deciding CAM's strategy. Tests incl. -m privileged / -m browser.
