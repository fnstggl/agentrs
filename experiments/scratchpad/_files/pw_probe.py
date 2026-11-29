import time, sys
from playwright.sync_api import sync_playwright
t=time.time()
with sync_playwright() as p:
    print("exe", p.chromium.executable_path)
    ctx = p.chromium.launch_persistent_context(sys.argv[1], headless=True, args=["--no-sandbox"], viewport={"width":1280,"height":800}, accept_downloads=True)
    print("launch", round(time.time()-t,2))
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    page.set_content("<html><body><h1>Hi</h1><button id=b>Go</button><table><tr><th>a</th></tr><tr><td>1</td></tr></table></body></html>")
    loc = page.locator("body")
    print("has aria_snapshot", hasattr(loc, "aria_snapshot"))
    try:
        print(loc.aria_snapshot())
    except Exception as e:
        print("aria err", e)
    print("has accessibility", hasattr(page, "accessibility"))
    try:
        s = ctx.new_cdp_session(page); r = s.send("Accessibility.getFullAXTree"); print("ax nodes", len(r["nodes"]))
    except Exception as e: print("cdp err", e)
    print(ctx.browser, ctx.browser.version if ctx.browser else None)
    ctx.close()
print("total", round(time.time()-t,2))
