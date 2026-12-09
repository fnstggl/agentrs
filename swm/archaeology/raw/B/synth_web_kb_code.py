async def list_newest_forum_posts(page, forum_name: str, limit: int = 3):
    """List the newest posts in a forum on Postmill.

    Procedure:
    1. Opens the forum index at /forums.
    2. Clicks the forum link matching `forum_name` exactly.
    3. Opens the sort menu button whose accessible name begins with "Sort by".
    4. Chooses the "New" sort option.
    5. Reads the headings from article elements on the sorted forum page and
       returns up to `limit` of them.

    Parameters:
        page: Playwright page object.
        forum_name: Human-readable forum name, e.g. "gaming".
        limit: Maximum number of newest post titles to return. Defaults to 3.

    Returns:
        A list of post title strings in the order shown on the "New" listing.

    Observed behavior:
        - On /forums, each forum is shown in an article with a link whose
          accessible name is the forum name, e.g. link "gaming".
        - After clicking a forum link, the page URL becomes /f/<forum>.
        - The sort control is a button whose accessible name includes the
          current sort, observed as "Sort by: Hot". Using a regex for
          "Sort by" is safer than hardcoding "Hot".
        - Choosing the "New" link navigates to a URL such as /f/gaming/new.
        - On the New listing, post titles are exposed as headings inside
          article elements. `page.get_by_role("article").get_by_role("heading")`
          returned the post titles.

    Failure behavior:
        - If `forum_name` does not match a forum link exactly, the locator will
          time out and raise a Playwright error. The function does not silently
          return an empty list in that case.

    Usage log:
        - Successful task attempt: called with forum_name="gaming" and limit=3.
          It opened /forums, clicked the "gaming" link, selected "New", and
          returned ['Best indie games of 2023?', 'Steam Deck battery tips',
          'Which controller for PC?']. The task terminated with those post
          titles as the result.
    """
    import re

    await page.goto("/forums")
    await page.get_by_role("link", name=forum_name, exact=True).click()
    await page.get_by_role("button", name=re.compile("Sort by")).click()
    await page.get_by_role("link", name="New", exact=True).click()
    await page.wait_for_load_state()
    headings = (
        await page.get_by_role("article").get_by_role("heading").all_inner_texts()
    )
    return headings[:limit]
