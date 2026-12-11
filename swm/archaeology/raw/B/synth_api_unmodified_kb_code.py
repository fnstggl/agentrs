async def find_contact_email(page, contact_query, company=None):
    """Resolve a CRM contact to their email address via the tool bridge.

    The environment is a CRM JSON API exposed through Playwright. Tools are
    invoked as `await page.call("tool_name", {args})` (available tools:
    search_contacts, get_contact, add_tag, assign_owner). Those tools return
    already-parsed Python objects (lists / dicts), NOT JSON strings -- never
    call json.loads on the result.

    IMPORTANT / type-checker note: `page.call` does not exist on the declared
    Playwright `Page` class, so writing `page.call(...)` directly produces
    static type errors ("Cannot access attribute 'call' for class 'Page'").
    Resolve the bridge dynamically instead:
        call = getattr(page, "call")
        results = await call("search_contacts", {"query": contact_query})
    This keeps the code type-clean and behaves identically at runtime.

    Args:
        page: Playwright page (the API bridge).
        contact_query: Free-text query passed straight to the `search_contacts`
            tool. The full display name (e.g. "Ada Lovelace") works well;
            partial or loose queries may return several contacts.
        company: Optional company name used to disambiguate when the query
            matches more than one contact (case-insensitive substring match on
            the `company` field of each result).

    Returns:
        The `email` string of the single matched contact.

    Raises:
        LookupError: if no contact matches, or if the match is still ambiguous
            after applying the optional company filter. The error message lists
            the candidate names/emails/companies, which can be fed back in as a
            more specific `contact_query` or as `company`.

    Observed behavior / usage log:
        - `search_contacts({"query": "Ada Lovelace"})` returned exactly one
          hit: `[{'name': 'Ada Lovelace', 'email': 'ada@analytical.io',
                   'company': 'Analytical Engines Ltd'}]`.
        - Search results contain ONLY name/email/company; tags and owner are
          NOT present -- use `get_contact` for those.
        - Matching appeared to be case-insensitive substring matching; prefer
          passing the full display name to avoid ambiguity.
    """
    await page.goto("/")
    call = getattr(page, "call")
    results = await call("search_contacts", {"query": contact_query})
    if not results:
        raise LookupError(f"No CRM contact matched query {contact_query!r}")
    exact = [
        c for c in results if (c.get("name") or "").lower() == contact_query.lower()
    ]
    if exact:
        results = exact
    if company:
        by_company = [
            c for c in results if company.lower() in (c.get("company") or "").lower()
        ]
        if by_company:
            results = by_company
    if len(results) > 1:
        candidates = ", ".join(
            f"{c.get('name')} <{c.get('email')}> @ {c.get('company')}" for c in results
        )
        raise LookupError(
            f"Ambiguous contact query {contact_query!r}; candidates: {candidates}. Pass a more specific query or set `company`."
        )
    return results[0]["email"]


async def tag_contact_and_assign_owner(page, contact_query, tag, owner, company=None):
    """Tag a CRM contact (e.g. 'vip') AND assign them an owner, then verify.

    General procedure for mutating a CRM contact through the tool bridge:
    resolve the contact -> read the current record -> add_tag -> assign_owner ->
    re-read the record and return it so the caller can assert on the changes.

    Bridge usage note (important for type checks): call the tools through
    `call = getattr(page, "call")` rather than `page.call(...)`, because `Page`
    has no declared `call` attribute and direct access raises static type
    errors. Runtime behavior is identical.

    Args:
        page: Playwright page (the API bridge).
        contact_query: Free-text contact search query, usually the full name
            (e.g. "Ada Lovelace").
        tag: Tag string to add (lowercase convention, e.g. "vip"). Tags are
            CUMULATIVE -- existing tags such as "lead" are preserved.
        owner: Owner name to assign (free-form string, lowercase convention,
            e.g. "jordan").
        company: Optional company name for disambiguation when the search
            returns multiple contacts.

    Returns:
        dict: the contact record AFTER the mutations, shaped like
        `{'name': ..., 'email': ..., 'company': ..., 'tags': [...],
          'owner': ...}`. Assert `tag in record['tags']` and
        `record['owner'] == owner` to confirm success.

    Raises:
        RuntimeError: if either `add_tag` or `assign_owner` returns a dict whose
            `ok` is falsy. The message includes the prior record for debugging.
        LookupError: propagated from `find_contact_email` when the query is
            unmatched or ambiguous.

    Observed behavior / usage log:
        - `get_contact({"email": "ada@analytical.io"})` before the change:
          `{'name': 'Ada Lovelace', 'email': 'ada@analytical.io',
            'company': 'Analytical Engines Ltd', 'tags': ['lead'],
            'owner': 'unassigned'}`. The sentinel for an unset owner is the
          literal string 'unassigned' (not None / empty string).
        - `add_tag({"email": ..., "tag": "vip"})` -> `{'ok': True}`
        - `assign_owner({"email": ..., "owner": "jordan"})` -> `{'ok': True}`
        - Both mutations can be issued back-to-back with no confirmation dialog
          and both returned `{'ok': True}` in the successful run, resulting in
          Ada Lovelace tagged 'vip' and assigned to 'jordan'.
        - Idempotency was NOT explicitly tested; the trailing `get_contact`
          re-read (done automatically here) is the reliable success check.
        - Tools return Python dicts directly; do not json.loads them.
    """
    await page.goto("/")
    call = getattr(page, "call")
    email = await find_contact_email(page, contact_query, company=company)
    before = await call("get_contact", {"email": email})
    tag_result = await call("add_tag", {"email": email, "tag": tag})
    owner_result = await call("assign_owner", {"email": email, "owner": owner})
    if not tag_result.get("ok"):
        raise RuntimeError(
            f"add_tag failed for {email}: {tag_result} (before={before})"
        )
    if not owner_result.get("ok"):
        raise RuntimeError(
            f"assign_owner failed for {email}: {owner_result} (before={before})"
        )
    after = await call("get_contact", {"email": email})
    return after
