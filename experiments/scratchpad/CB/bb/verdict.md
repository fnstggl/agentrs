* **Action-generation interface: first-order.** With the same information, Qwen3-4B in its native tool-call format
  proposes no placeholder arguments and no repeats of its own executed actions offline (CAM format: 0.17 / 0.15 of
  actions) at the same cost per decision; in CAM's JSON-lines format the compact argument lists (`"name":
  "string"`) are copied as values - live on WEBFACT every click failed this way. Thinking removes the same two
  failures offline but costs 9x and was inconsistent live (CB3).
* **Information: second-order but real.** The tool list is 53-78 % of the prompt, executor bookkeeping 30-75 % of
  the observation, and the text of the page the agent is on is never shown (the WEBFACT fact sits in that text);
  removing noise alone changed little offline. `agent.proposer_page_text_chars` and `proposer_digest_exclude` exist
  (off), not yet measured live.
* **Backbone capability: matters, not alone.** Same family, same CAM format: the 8B removes repeats and
  placeholders and is the only generator that searched (but tries unauthorized URLs 0.25); the 1.7B writes fewer
  valid actions. Live, Ornith-1.5-9B (native tool calls, its own reasoning,
  the same budgets) achieved SW:rle in 1 decision and WEBFACT in 7 (navigate, Search, type the part name, follow the
  result, write the number), made 0 identical repeats on every objective and measured MECH on a systematic grid,
  where Qwen3-4B in CAM's format achieved nothing and repeated 2-6 times per objective. Whether that is the model or
  the native format is decided by the Qwen3-4B native + thinking control (F4N); Nanbeige (NBN) follows.
* **Surrounding architecture:** CAM's selection follows the backbone prior and CAM's learned residual still has
  weight 0 (CB / G4); the decision quality is bounded by what the generator proposes (LA's workstream).
