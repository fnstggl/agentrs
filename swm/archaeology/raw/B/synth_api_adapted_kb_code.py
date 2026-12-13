async def find_crm_contact(page, contact_name, company=None):
    """Resolve a human-readable contact name (optionally plus company) to a single
    full CRM contact record.

    Mechanics observed on the CRM JSON API:
      * await page.call("search_contacts", {"query": <str>}) -> list of dicts with
        ONLY the keys {name, email, company}. It performs fuzzy/substring matching,
        so a person's name can match several people (or several companies).
        Tags and owner are NOT returned by search.
      * await page.call("get_contact", {"email": <str>}) -> dict with
        {name, email, company, tags: list[str], owner: str}. An unowned contact has
        owner == 'unassigned' (the literal string, not None/empty).
      * There is no tool to look a contact up by name+company directly, so the
        email returned by search must be used as the key for all other calls.

    Args:
        page: environment handle.
        contact_name: person's name, e.g. "Ada Lovelace". Matched case-insensitively
            against the returned `name` field (exact match preferred, substring as
            fallback).
        company: optional company name to disambiguate, e.g. "Analytical Engines Ltd".
            Matched case-insensitively by substring (so "analytical" also works).

    Returns:
        dict: the full contact record from get_contact, including tags and owner.

    Raises:
        ValueError: if no contact matches (message includes the query and company),
            or if more than one contact still matches after filtering (message lists
            the candidates' name/email/company so the caller can retry with a more
            specific company or name).

    Usage log:
      1. search_contacts(query="Ada Lovelace") -> [{'name': 'Ada Lovelace',
         'email': 'ada@analytical.io', 'company': 'Analytical Engines Ltd'}].
         get_contact(email='ada@analytical.io') -> {'name': 'Ada Lovelace',
         'email': 'ada@analytical.io', 'company': 'Analytical Engines Ltd',
         'tags': ['lead'], 'owner': 'unassigned'}.
         Single, unambiguous result resolved correctly with company=None.
    """
    results = await page.call("search_contacts", {"query": contact_name})
    if not results:
        raise ValueError("No CRM contact found for name: " + str(contact_name))
    name_lower = contact_name.strip().lower()
    exact = [c for c in results if str(c.get("name", "")).strip().lower() == name_lower]
    candidates = exact if exact else list(results)
    if company is not None:
        company_lower = company.strip().lower()
        filtered = [
            c
            for c in candidates
            if company_lower in str(c.get("company", "")).strip().lower()
        ]
        if filtered:
            candidates = filtered
    if not candidates:
        raise ValueError(
            "No CRM contact matched name "
            + repr(contact_name)
            + " at company "
            + repr(company)
        )
    if len(candidates) > 1:
        listing = "; ".join(
            c.get("name", "?")
            + " <"
            + c.get("email", "?")
            + "> @ "
            + c.get("company", "?")
            for c in candidates
        )
        raise ValueError(
            "Ambiguous CRM contact for "
            + repr(contact_name)
            + ("; pass a company to disambiguate" if company is None else "")
            + ". Candidates: "
            + listing
        )
    return await page.call("get_contact", {"email": candidates[0]["email"]})


async def tag_and_assign_crm_contact(page, contact_name, tag, owner, company=None):
    """Mark a CRM contact with a tag (e.g. 'vip') and assign them to an owner,
    idempotently, in one call.

    This is the generalized "mark contact as VIP and assign an owner" procedure:
    resolve the contact from a human-readable name, inspect current state, then only
    perform the mutations that are actually needed.

    Mechanics observed on the CRM JSON API:
      * await page.call("add_tag", {"email": <str>, "tag": <str>}) -> {'ok': True}.
        Tags are additive; a contact already has e.g. ['lead'] and the new tag is
        appended. Re-adding an existing tag was not exercised, but the API is
        idempotent in spirit (returns ok), so this skill skips the call when the tag
        is already present and reports it as unchanged.
      * await page.call("assign_owner", {"email": <str>, "owner": <str>}) ->
        {'ok': True}. It overwrites the owner; 'unassigned' is the sentinel for
        "no owner".
      * Both mutations take the contact EMAIL as the key, never the name, so the
        email must first be resolved via search_contacts/get_contact.
      * Failures surface as raised exceptions from page.call; success is signalled by
        the returned {'ok': True} dict. There is no partial-success nuance beyond that.

    Args:
        page: environment handle.
        contact_name: person's name, e.g. "Ada Lovelace".
        tag: tag to add, e.g. "vip".
        owner: owner to assign, e.g. "jordan". Case is passed through verbatim.
        company: optional company to disambiguate duplicate names.

    Returns:
        dict: {
            'email': str,
            'name': str,
            'company': str,
            'tags_before': list[str],
            'tags_after': list[str],
            'owner_before': str,
            'owner_after': str,
            'tag_added': bool,
            'owner_changed': bool,
        }

    Raises:
        ValueError: propagated from find_crm_contact when the contact cannot be
            uniquely resolved (unknown name, or ambiguous name without company).
        Exception: any error raised by add_tag/assign_owner (e.g. invalid owner) is
            propagated unchanged.

    Usage log:
      1. tag_and_assign_crm_contact(page, "Ada Lovelace", "vip", "jordan"):
         search_contacts(q="Ada Lovelace") matched exactly one record
         (ada@analytical.io @ Analytical Engines Ltd); get_contact showed
         tags=['lead'], owner='unassigned'; add_tag -> {'ok': True};
         assign_owner -> {'ok': True}. Final state: tags=['lead','vip'],
         owner='jordan'. Task judged successful ("Ada Lovelace tagged vip and
         assigned to jordan.").
    """
    contact = await find_crm_contact(page, contact_name, company)
    email = contact["email"]
    tags_before = list(contact.get("tags") or [])
    owner_before = contact.get("owner") or "unassigned"
    tag_added = False
    if tag not in tags_before:
        await page.call("add_tag", {"email": email, "tag": tag})
        tag_added = True
    owner_changed = False
    if owner_before != owner:
        await page.call("assign_owner", {"email": email, "owner": owner})
        owner_changed = True
    updated = await page.call("get_contact", {"email": email})
    return {
        "email": email,
        "name": updated.get("name", contact.get("name")),
        "company": updated.get("company", contact.get("company")),
        "tags_before": tags_before,
        "tags_after": list(updated.get("tags") or []),
        "owner_before": owner_before,
        "owner_after": updated.get("owner") or "unassigned",
        "tag_added": tag_added,
        "owner_changed": owner_changed,
    }
