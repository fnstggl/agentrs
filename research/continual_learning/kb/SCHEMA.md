# Knowledge-base schemas

## kb/papers.jsonl — one JSON object per line, one file per literature team: kb/papers_<team>.jsonl
Fields (all required; use null when unknown, never guess):
- id: short key, e.g. "kirkpatrick2017ewc"
- title, authors (list, first 3 + "et al." allowed), year, venue (e.g. "PNAS", "ICML 2020", "arXiv preprint")
- status: "peer-reviewed" | "preprint" | "workshop" | "book" | "thesis"
- source_url: a URL the agent actually fetched (arXiv abs, DOI, OpenReview, PMLR, proceedings)
- arxiv_id / doi: when they exist
- verified: true only if the agent fetched the source and title/authors/year match
- problem: exact problem formulation (setting, what is known at train/test time)
- mechanism: architectural / algorithmic mechanism
- guarantees: mathematical guarantees + assumptions (or "none")
- params_updated: true/false/"partly" (+ which)
- task_identity: "required at train" / "required at test" / "not required" / "boundaries only"
- stores_history: what raw data / statistics are stored
- param_growth: "none" | "per task" | "per sample" | "bounded" (+ rate)
- evidence: what experiments support the claims (benchmarks, scale, metrics)
- failure_modes: conditions under which it fails (from the paper or later work)
- relevance_to_cam: 1-3 sentences
- code: official implementation URL(s) or null
- tags: list
- notes_by: team name

## kb/repos.jsonl
- url, commit_sha, date_checked, license, language, key_deps, what_it_implements, how_to_run, reproduced (true/false/partial), notes

## kb/claims.md (append-only)
`- [C-<team>-<n>] <claim> — <evidence tag> <source/proof/experiment pointer>`

## kb/open_questions.md, kb/disagreements.md (append-only)
`- [Q-<team>-<n>] ...` / `- [D-<team>-<n>] <position A> vs <position B> — status`
