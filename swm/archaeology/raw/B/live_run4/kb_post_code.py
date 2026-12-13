async def add_tag_and_assign_owner(page, contact_slug: str, tag: str, owner: str):
    """Add a tag to a contact and assign an owner from the contact detail page.

    Navigates to the contact detail page at /contacts/<contact_slug>, then:
      1. Fills the "New tag" textbox with the provided tag.
      2. Clicks the "Add tag" button.
      3. Selects the provided owner from the native "Owner" combobox.
      4. Clicks the "Assign owner" button.

    Parameters:
        contact_slug: Human-readable URL slug for the contact, e.g. "ada-lovelace".
        tag: The tag text to add, e.g. "vip".
        owner: The owner option to select. Observed options on the contact page are
            "unassigned", "jordan", "sam", and "alex". The value should match the
            option text/value exactly.

    Observed behavior:
        - The Owner control is a native select element and can be interacted with
          using .select_option(owner).
        - The "Add tag" action did not require pressing Enter after filling the tag.
        - No confirmation toast/message was observed in the page snapshot after the
          actions, so callers may need to inspect the Tags list or Owner combobox if
          they need explicit confirmation.
        - Owner option values are lowercase usernames as shown in the page snapshot.

    Usage log:
        - Used on /contacts/ada-lovelace with:
              await add_tag_and_assign_owner(page, "ada-lovelace", "vip", "jordan")
          Result feedback: "Successfully added the tag 'vip' and assigned owner
          'jordan' to Ada Lovelace." This was successful.
        - An earlier attempt failed only because the automation code was not wrapped
          in an async function; the selectors and page actions themselves were valid.

    Unexpected behavior:
        - None observed during the successful attempt. Behavior when adding a tag that
          already exists was not observed.
    """
    await page.goto(f"/contacts/{contact_slug}")
    await page.get_by_role("textbox", name="New tag", exact=True).fill(tag)
    await page.get_by_role("button", name="Add tag", exact=True).click()
    await page.get_by_role("combobox", name="Owner", exact=True).select_option(owner)
    await page.get_by_role("button", name="Assign owner", exact=True).click()
