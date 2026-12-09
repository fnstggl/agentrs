"""(A) Unmodified SkillWeaver skill synthesis (KnowledgeBase.update) on a hand-written Playwright trajectory, using deepseek-flash."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
import asyncio
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.lm import LM

traj = '''<state 0>
URL: /forums
Title: 'Forums'

navigation {
    link "Postmill";
    searchbox "Search query";
    button "Search";
};
main {
    heading "Forums";
    article {
        heading "news — 1,203 subscribers";
        link "news";
    };
    article {
        heading "gaming — 845 subscribers";
        link "gaming";
    };
};
</state 0>

<reasoning>
I will open the 'gaming' forum and sort its submissions by 'New'.
</reasoning>

<code>
async def act(page):
    await page.get_by_role("link", name="gaming", exact=True).click()
</code>

---

<reasoning>
Now I am on /f/gaming. The sort menu is a button "Sort by: Hot". I open it and choose "New".
</reasoning>

<code>
async def act(page):
    await page.get_by_role("button", name="Sort by: Hot").click()
    await page.get_by_role("link", name="New").click()
</code>

---

<reasoning>
The page /f/gaming/new now lists the newest submissions. I read the titles of the first 3.
</reasoning>

<code>
async def act(page):
    titles = await page.get_by_role("article").get_by_role("heading").all_inner_texts()
    return titles[:3]
</code>

<result>
['Best indie games of 2023?', 'Steam Deck battery tips', 'Which controller for PC?']
</result>

---

<terminate_with_result>
Newest 3 posts in gaming: Best indie games of 2023?; Steam Deck battery tips; Which controller for PC?
</terminate_with_result>

---

'''
async def main():
    kb = KnowledgeBase()
    lm = LM("deepseek-flash")
    task = {"type": "explore", "task": "List the newest posts in a given forum"}
    diag = await kb.update(lm, task, traj, "iter_0")
    out = "/home/user/agentrs/swm/archaeology/raw/B"
    kb.save(out + "/synth_web_kb")
    json.dump(diag, open(out + "/synth_web_diagnostics.json", "w"), indent=2)
    print("ATTEMPTS:", len(diag["procedures"]["attempts"]))
    for i, a in enumerate(diag["procedures"]["attempts"]):
        print(f"--- attempt {i} violations:", a["violations"])
    print("=== FINAL KB CODE ===\n" + kb.code)
    print("metadata:", json.dumps(kb.metadata))
    spend("A_synth_web")
asyncio.run(main())
