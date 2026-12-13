TRAJ_API = '''<state 0>
Environment: CRM JSON API. Available tools (call as `await page.call(tool_name, args_dict)`):
- search_contacts(query: str) -> list[{name, email, company}]
- get_contact(email: str) -> {name, email, company, tags: list[str], owner: str}
- add_tag(email: str, tag: str) -> {ok: bool}
- assign_owner(email: str, owner: str) -> {ok: bool}
</state 0>

<reasoning>
Find the contact for Ada Lovelace at Analytical Engines Ltd.
</reasoning>

<code>
async def act(page):
    return await page.call("search_contacts", {"query": "Ada Lovelace"})
</code>

<result>
[{'name': 'Ada Lovelace', 'email': 'ada@analytical.io', 'company': 'Analytical Engines Ltd'}]
</result>

---

<reasoning>
Check current tags and owner before changing anything.
</reasoning>

<code>
async def act(page):
    return await page.call("get_contact", {"email": "ada@analytical.io"})
</code>

<result>
{'name': 'Ada Lovelace', 'email': 'ada@analytical.io', 'company': 'Analytical Engines Ltd', 'tags': ['lead'], 'owner': 'unassigned'}
</result>

---

<reasoning>
Tag her as 'vip' and assign owner 'jordan'.
</reasoning>

<code>
async def act(page):
    r1 = await page.call("add_tag", {"email": "ada@analytical.io", "tag": "vip"})
    r2 = await page.call("assign_owner", {"email": "ada@analytical.io", "owner": "jordan"})
    return [r1, r2]
</code>

<result>
[{'ok': True}, {'ok': True}]
</result>

---

<terminate_with_result>
Ada Lovelace tagged vip and assigned to jordan.
</terminate_with_result>

---

'''
