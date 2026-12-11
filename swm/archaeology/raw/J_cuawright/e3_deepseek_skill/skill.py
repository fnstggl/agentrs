# --- CLI entry shim (auto-added by skill_factory; do not edit) -------------------------------
# Lets this skill run two ways with IDENTICAL results:
#   python skill.py taskspec.json                       (what replay/programs use)
#   python skill.py --origin-city ...   (convenience for humans)
def _skillfactory_cli():
    import sys, json, argparse, tempfile
    _PARAMS = ['origin_city', 'origin_code', 'destination_city', 'destination_code', 'date']
    argv = sys.argv[1:]
    # A single positional, non-flag argument is a taskspec.json path -> original behaviour,
    # sys.argv left untouched. This is the path replay uses, so it must not change.
    if len(argv) == 1 and not argv[0].startswith("-"):
        return
    ap = argparse.ArgumentParser(
        prog="skill.py",
        description="Run this skill directly. Pass --flags, or a taskspec.json path.")
    for _p in _PARAMS:
        ap.add_argument("--" + _p.replace("_", "-"), dest=_p, default=None)
    ap.add_argument("taskspec", nargs="?", help="path to a taskspec.json (instead of --flags)")
    a = ap.parse_args(argv)
    # A taskspec path given alongside/without flags -> honour it, stay untouched.
    if a.taskspec and not any(getattr(a, _p) is not None for _p in _PARAMS):
        sys.argv = [sys.argv[0], a.taskspec]
        return
    params = {_p: getattr(a, _p) for _p in _PARAMS if getattr(a, _p) is not None}
    if not params:
        ap.print_help()
        ex = " ".join("--" + _p.replace("_", "-") + " <" + _p + ">" for _p in _PARAMS)
        print("\n  example:  python skill.py " + ex)
        print("  or:       python skill.py taskspec.json  "
              '(taskspec = {"params": {' + ", ".join('"' + _p + '": ...' for _p in _PARAMS)
              + "}})")
        raise SystemExit(0)
    spec = {"params": params}
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(spec, f)
    f.close()
    sys.argv = [sys.argv[0], f.name]
_skillfactory_cli()
# --- end CLI entry shim ---------------------------------------------------------------------

import asyncio, json, os, re, sys, base64
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from playwright.async_api import async_playwright

# ---------------------------------------------------------------------------
# Workspace / artifact plumbing
# ---------------------------------------------------------------------------
WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", ".")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
ARTIFACTS = WORKSPACE / "flight_search_artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
SCREENSHOTS = ARTIFACTS / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)
LOG = ARTIFACTS / "skill_log.txt"
ANSWER_PATH = WORKSPACE / "agent_response.json"

_step = 0


def log(msg):
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
    except Exception:
        pass
    print(msg, flush=True)


def next_step(desc):
    global _step
    _step += 1
    log(f"step {_step} action: {desc}")
    return _step


async def snap(page, name):
    try:
        await page.screenshot(path=str(SCREENSHOTS / f"final_execution_{_step}_{name}.png"))
    except Exception as e:
        log(f"screenshot failed ({name}): {e!r}")


# ---------------------------------------------------------------------------
# Generic helpers / primitives (reusable across web tasks)
# ---------------------------------------------------------------------------
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def parse_date(s):
    s = (s or "").strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.match(r"(\w+)\s+(\d{1,2}),?\s+(\d{4})", s)
        if not m:
            raise ValueError(f"unparseable date: {s}")
        mo = MONTHS[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3))
    import datetime as _dt
    return _dt.date(y, mo, d)


def date_aria_label(d):
    """'Saturday, August 15, 2026' style label used by Google Flights date picker."""
    wd = WEEKDAYS[d.weekday()]
    mon = [k for k, v in MONTHS.items() if v == d.month][0].capitalize()
    return f"{wd}, {mon} {d.day}, {d.year}"


def time_to_minutes(t):
    t = (t or "").replace("\u202f", " ").replace("\u00a0", " ").strip().upper()
    m = re.match(r"(\d{1,2}):(\d{2})\s?([AP]M)", t)
    if not m:
        raise ValueError(f"bad time: {t}")
    h = int(m.group(1)) % 12
    if m.group(3) == "PM":
        h += 12
    return h * 60 + int(m.group(2))


def normalize_time(t):
    t = (t or "").replace("\u202f", " ").replace("\u00a0", " ").strip().upper()
    m = re.match(r"(\d{1,2}):(\d{2})\s?([AP]M)", t)
    if not m:
        return t
    return f"{int(m.group(1))}:{m.group(2)} {m.group(3)}"


AIRLINE_CODES = {
    "United": "UA", "American": "AA", "Delta": "DL", "Southwest": "WN",
    "Frontier": "F9", "Spirit": "NK", "Alaska": "AS", "JetBlue": "B6",
    "Hawaiian": "HA", "Sun Country": "SY", "Allegiant": "G4", "Alaska Airlines": "AS",
}
AIRLINE_NAMES = sorted(AIRLINE_CODES.keys(), key=len, reverse=True)


def decode_tfs_flight(tfs):
    """Extract <CARRIER><NUM> from a base64 'tfs' protobuf blob if present."""
    if not tfs:
        return None
    try:
        raw = base64.b64decode(tfs + "=" * (-len(tfs) % 4))
    except Exception:
        return None
    # Look for an embedded ASCII carrier code then ASCII digits inside the blob.
    m = re.search(rb"([A-Z0-9]{2})", raw)
    n = re.search(rb"(\d{1,4})", raw)
    if m and n:
        code = m.group(1).decode("ascii", "ignore")
        if code.isalnum() and any(code == v for v in AIRLINE_CODES.values()):
            return f"{code} {n.group(1).decode()}"
    return None


# ---------------------------------------------------------------------------
# Google Flights primitives
# ---------------------------------------------------------------------------
async def open_search(page, start_url):
    next_step("open Google Flights start page")
    await page.goto(start_url or "https://www.google.com/flights", wait_until="domcontentloaded")
    await page.wait_for_timeout(2000)
    log(f"url: {page.url}")
    await snap(page, "open_start_page")


async def set_one_way(page):
    next_step("set trip type to one-way")
    # The ticket-type display control is the first combobox; its label varies.
    candidates = [
        page.get_by_role("combobox", name=re.compile(r"ticket type|trip type|Change ticket", re.I)),
        page.get_by_role("combobox").first,
    ]
    for c in candidates:
        try:
            if await c.count():
                await c.first.click()
                break
        except Exception:
            continue
    await page.wait_for_timeout(500)
    for opt in [
        page.get_by_role("option", name=re.compile(r"^\s*One way\s*$", re.I)).first,
        page.get_by_role("option", name=re.compile(r"One way", re.I)).first,
    ]:
        try:
            if await opt.count():
                await opt.click()
                await page.wait_for_timeout(800)
                log("one-way selected")
                await snap(page, "set_one_way")
                return
        except Exception:
            continue
    raise RuntimeError("Could not set one-way trip type")


async def _select_airport(page, box, code, city):
    await box.click()
    await page.keyboard.press("Control+A")
    await page.keyboard.press("Backspace")
    await page.keyboard.type(code)
    await page.wait_for_timeout(1500)
    # Prefer an option whose text contains the code AND (when known) the city.
    opts = page.locator('[role="option"]')
    n = await opts.count()
    best = None
    for i in range(n):
        try:
            txt = " ".join((await opts.nth(i).inner_text()).split())
        except Exception:
            continue
        if code not in txt:
            continue
        if city and city.lower() in txt.lower():
            best = (i, txt)
            break
        if best is None:
            best = (i, txt)
    if best is None:
        # fall back to li items (some layouts)
        lis = page.locator("li")
        for i in range(min(await lis.count(), 40)):
            try:
                txt = " ".join((await lis.nth(i).inner_text()).split())
            except Exception:
                continue
            if code in txt:
                best = (i, txt)
                await lis.nth(i).click()
                await page.wait_for_timeout(800)
                log(f"selected airport {code}: {txt}")
                return txt
        raise RuntimeError(f"no suggestion for airport {code}")
    await opts.nth(best[0]).click()
    await page.wait_for_timeout(800)
    log(f"selected airport {code}: {best[1]}")
    return best[1]


async def set_route(page, origin_code, origin_city, dest_code, dest_city):
    next_step(f"set route {origin_code} -> {dest_code}")
    origin_box = None
    dest_box = None
    for c in page.get_by_role("combobox", name=re.compile(r"Where from", re.I)):
        origin_box = c
        break
    for c in page.get_by_role("combobox", name=re.compile(r"Where to", re.I)):
        dest_box = c
        break
    all_boxes = page.get_by_role("combobox")
    cnt = await all_boxes.count()
    if origin_box is None:
        # fall back: first text combobox after the ticket-type one
        for i in range(cnt):
            b = all_boxes.nth(i)
            try:
                lbl = (await b.get_attribute("aria-label")) or ""
            except Exception:
                lbl = ""
            if re.search(r"from", lbl, re.I) and not origin_box:
                origin_box = b
            elif re.search(r"to", lbl, re.I) and not dest_box:
                dest_box = b
    await _select_airport(page, origin_box, origin_code, origin_city)
    await _select_airport(page, dest_box, dest_code, dest_city)
    await snap(page, "set_route")


async def set_date(page, date_str):
    d = parse_date(date_str)
    label = date_aria_label(d)
    next_step(f"set departure date to {d.isoformat()} ({label})")
    dep = page.get_by_role("textbox", name=re.compile(r"Departure", re.I))
    if await dep.count():
        await dep.first.click()
    else:
        # some builds use a button for date
        await page.get_by_role("button", name=re.compile(r"Departure", re.I)).first.click()
    await page.wait_for_timeout(1000)
    for loc in [
        page.get_by_role("button", name=re.compile(re.escape(label), re.I)).first,
        page.get_by_label(re.compile(re.escape(label), re.I)).first,
        page.get_by_role("gridcell", name=re.compile(re.escape(label), re.I)).first,
    ]:
        try:
            if await loc.count():
                await loc.click()
                await page.wait_for_timeout(600)
                break
        except Exception:
            continue
    else:
        raise RuntimeError(f"could not find date cell for {label}")
    # Dismiss date picker
    for closer in [
        page.get_by_role("button", name=re.compile(r"^\s*Done\s*$", re.I)).first,
        page.locator('[aria-label="Done"]').first,
    ]:
        try:
            if await closer.count():
                await closer.click(timeout=3000)
                await page.wait_for_timeout(600)
                break
        except Exception:
            continue
    else:
        try:
            await page.keyboard.press("Escape")
            await page.wait_for_timeout(500)
        except Exception:
            pass
    await snap(page, "set_date")


async def submit_search(page):
    next_step("submit flight search")
    btn = page.get_by_role("button", name=re.compile(r"^\s*Search\s*$", re.I))
    if not await btn.count():
        btn = page.get_by_role("button", name=re.compile(r"Search for flights", re.I))
    await btn.first.click()
    try:
        await page.wait_for_url(re.compile(r"/travel/flights/search"), timeout=45000)
    except Exception:
        pass
    await page.wait_for_timeout(8000)
    log(f"results url: {page.url}")
    await snap(page, "results_loaded")


async def wait_for_results(page, timeout_ms=60000):
    waited = 0
    while waited < timeout_ms:
        try:
            body = await page.locator("body").inner_text()
        except Exception:
            body = ""
        if "/travel/flights/search" in page.url and re.search(r"flight|result", body, re.I):
            # Ensure options have rendered
            if re.search(r"\d{1,2}:\d{2}\s?[AP]M", body):
                return body
        await page.wait_for_timeout(2000)
        waited += 2000
    return await page.locator("body").inner_text()


async def apply_nonstop_filter(page):
    next_step("apply Nonstop-only stops filter")
    # find a Stops control
    stops_btn = page.get_by_role("button", name=re.compile(r"Stops|Nonstop", re.I))
    if not await stops_btn.count():
        # generic scan
        for b in await page.get_by_role("button").all():
            try:
                aria = (await b.get_attribute("aria-label")) or ""
                txt = " ".join((await b.inner_text()).split())
            except Exception:
                continue
            if re.search(r"\bstops?\b|\bnonstop\b", f"{aria} {txt}", re.I):
                stops_btn = b
                break
    if hasattr(stops_btn, "first") and await stops_btn.count() if hasattr(stops_btn, "count") else True:
        pass
    try:
        target = stops_btn.first if hasattr(stops_btn, "first") else stops_btn
        await target.click()
    except Exception as e:
        log(f"stops button click failed: {e!r}")
    await page.wait_for_timeout(1200)
    clicked = False
    for loc in [
        page.get_by_role("radio", name=re.compile(r"Nonstop", re.I)).first,
        page.get_by_role("checkbox", name=re.compile(r"Nonstop", re.I)).first,
        page.get_by_role("option", name=re.compile(r"Nonstop", re.I)).first,
        page.get_by_role("button", name=re.compile(r"Nonstop", re.I)).first,
        page.get_by_label(re.compile(r"Nonstop", re.I)).first,
        page.locator('text=/\\bNonstop\\b/i').first,
    ]:
        try:
            if await loc.count():
                await loc.click(timeout=4000)
                clicked = True
                break
        except Exception:
            continue
    if not clicked:
        raise RuntimeError("could not click Nonstop option")
    await page.wait_for_timeout(2500)
    for closer in [
        page.get_by_role("button", name=re.compile(r"^(Done|Apply)$", re.I)).first,
    ]:
        try:
            if await closer.count():
                await closer.click()
                await page.wait_for_timeout(1500)
                break
        except Exception:
            continue
    await snap(page, "nonstop_filter_applied")


def parse_nonstop_rows(body_text, origin_code, dest_code):
    """Return list of dicts {departure, airline, row_text} visible in results."""
    t = body_text.replace("\u202f", " ").replace("\u00a0", " ")
    airline_alt = "|".join(re.escape(a) for a in AIRLINE_NAMES)
    route_alt = rf"{re.escape(origin_code)}\s*[–\-]\s*{re.escape(dest_code)}"
    # Row pattern: time - time <airline> ... route ... Nonstop
    pat = re.compile(
        r"(\d{1,2}:\d{2}\s?[AP]M)\s*[–\-]\s*(\d{1,2}:\d{2}\s?[AP]M)(?:\s*\+\d)?[^\n]{0,400}?"
        r"(" + airline_alt + r")[^\n]{0,400}?" + route_alt + r"[^\n]{0,80}?Nonstop",
        re.I | re.S,
    )
    rows = []
    for m in pat.finditer(t):
        dep = normalize_time(m.group(1))
        airline = m.group(3).title()
        if airline == "Alaska Airlines":
            airline = "Alaska"
        rows.append({"departure": dep, "airline": airline, "row_text": m.group(0)})
    dedup = {}
    for r in rows:
        dedup[(r["departure"], r["airline"])] = r
    out = sorted(dedup.values(), key=lambda x: time_to_minutes(x["departure"]))
    return out


async def collect_candidate_rows(page, origin_code, dest_code):
    body = await wait_for_results(page, timeout_ms=30000)
    log("body excerpt: " + body[:4000].replace("\n", " | "))
    rows = parse_nonstop_rows(body, origin_code, dest_code)
    if rows:
        return rows
    # fallback: relaxed parse using aria snapshot
    try:
        aria = await page.locator("body").aria_snapshot()
    except Exception:
        aria = ""
    log("aria snapshot excerpt: " + str(aria)[:4000])
    rows = parse_nonstop_rows(str(aria), origin_code, dest_code)
    return rows


async def extract_flight_number_for_row(page, row, origin_city):
    """Locate the row element for the given departure time, open it, decode flight number."""
    dep = row["departure"]
    airline = row["airline"]
    code = AIRLINE_CODES.get(airline, "")
    # click the departure-time link to open details
    clicked = False
    for loc in [
        page.get_by_text(re.compile(r"^\s*" + re.escape(dep) + r"\s*$", re.I)).first,
        page.locator(f'[aria-label*="{dep.replace(" ", "\u202f")}"]').first,
        page.locator(f'[aria-label*="{dep}"]').first,
    ]:
        try:
            if await loc.count():
                await loc.click(timeout=4000)
                clicked = True
                break
        except Exception:
            continue
    if not clicked:
        log("could not click departure time; continuing with page text")
    await page.wait_for_timeout(3000)
    await snap(page, "opened_earliest_itinerary")

    body = await page.locator("body").inner_text()
    try:
        aria = await page.locator("body").aria_snapshot()
    except Exception:
        aria = ""
    try:
        html = await page.content()
    except Exception:
        html = ""
    url = page.url

    # 1) Try tfs blob
    tfs = parse_qs(urlparse(url).query).get("tfs", [""])[0]
    fn = decode_tfs_flight(tfs)
    if fn:
        log(f"flight number from tfs blob: {fn}")
        return fn

    # 2) Try explicit carrier+number occurrences in URL / text / aria / html
    blobs = [url, body, str(aria), html]
    if code:
        for blob in blobs:
            for pat in [
                re.compile(r"\b" + re.escape(code) + r"\s?(\d{1,4})\b"),
                re.compile(re.escape(code) + r"%20?(\d{1,4})", re.I),
                re.compile(r"itinerary=[^\"'<>]*?-" + re.escape(code) + r"-(\d{1,4})-\d{8}", re.I),
            ]:
                m = pat.search(str(blob))
                if m:
                    fn = f"{code} {m.group(1)}"
                    log(f"flight number via pattern {pat.pattern}: {fn}")
                    return fn

    # 3) Generic '"<carrier>" <number>' near the row
    anchor = re.search(re.escape(airline) + r"[^\d]{0,40}?(\d{1,4})", str(body) + " " + str(aria), re.I)
    if anchor and code:
        return f"{code} {anchor.group(1)}"
    return None


# ---------------------------------------------------------------------------
# THIN TASK LAYER
# ---------------------------------------------------------------------------
async def run_task(spec):
    params = spec.get("params", {})
    start_url = spec.get("start_url") or "https://www.google.com/flights"
    origin_city = params.get("origin_city", "")
    origin_code = params.get("origin_code", "")
    dest_city = params.get("destination_city", "")
    dest_code = params.get("destination_code", "")
    date = params.get("date", "")

    answer = None
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 1800}, locale="en-US")
        page = await ctx.new_page()
        try:
            await open_search(page, start_url)
            await set_one_way(page)
            await set_route(page, origin_code, origin_city, dest_code, dest_city)
            await set_date(page, date)
            await submit_search(page)
            await apply_nonstop_filter(page)

            next_step("identify earliest nonstop flight and extract its number")
            rows = await collect_candidate_rows(page, origin_code, dest_code)
            if not rows:
                raise RuntimeError("no nonstop rows parsed from results")
            for r in rows[:5]:
                log(f"candidate: {r['departure']} {r['airline']}")
            earliest = rows[0]
            log(f"earliest selected: {json.dumps(earliest, default=str)[:400]}")

            fn = await extract_flight_number_for_row(page, earliest, origin_city)
            if not fn:
                # best-effort fallback using airline designator
                code = AIRLINE_CODES.get(earliest["airline"], "")
                log(f"WARNING: could not extract exact flight number; code={code}")
                fn = code if code else earliest["airline"][:2].upper()
            answer = [fn, earliest["airline"], earliest["departure"]]
            await snap(page, "final_state")
        finally:
            try:
                await browser.close()
            except Exception:
                pass
    return answer


def main():
    LOG.write_text("", encoding="utf-8")
    spec_path = sys.argv[1] if len(sys.argv) > 1 else "taskspec.json"
    if not Path(spec_path).is_absolute():
        spec_path = (Path.cwd() / spec_path).resolve()
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    log(f"taskspec: {json.dumps(spec)[:1200]}")
    try:
        answer = asyncio.run(run_task(spec))
    except Exception as e:
        log(f"ERROR: {e!r}")
        answer = None
    if answer is None:
        answer = []
    payload = {"retrieved_data": answer}
    ANSWER_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"wrote {ANSWER_PATH}: {json.dumps(payload)}")


if __name__ == "__main__":
    main()
