class CRMEnv:
    """Toy JSON tool environment matching TRAJ_API's tools; duck-types SkillWeaver's `page`."""
    def __init__(self):
        self.db = {
            "ada@analytical.io": {"name": "Ada Lovelace", "email": "ada@analytical.io", "company": "Analytical Engines Ltd", "tags": ["lead"], "owner": "unassigned"},
            "grace@navy.mil": {"name": "Grace Hopper", "email": "grace@navy.mil", "company": "US Navy", "tags": [], "owner": "unassigned"},
            "grace.h@cobol.org": {"name": "Grace Harper", "email": "grace.h@cobol.org", "company": "COBOL Org", "tags": [], "owner": "sam"},
        }
        self.calls = []
        self.url = "crm://home"
    async def goto(self, url, **kw):
        self.calls.append(("goto", url))
    async def call(self, tool, args):
        self.calls.append((tool, dict(args)))
        if tool == "search_contacts":
            q = args["query"].lower()
            return [{k: c[k] for k in ("name", "email", "company")} for c in self.db.values() if q in c["name"].lower()]
        if tool == "get_contact":
            if args["email"] not in self.db: raise KeyError("unknown email")
            c = self.db[args["email"]]; return {**c, "tags": list(c["tags"])}
        if tool == "add_tag":
            self.db[args["email"]]["tags"].append(args["tag"]); return {"ok": True}
        if tool == "assign_owner":
            if args["owner"] not in ("jordan", "sam", "alex"): return {"ok": False, "error": "unknown owner"}
            self.db[args["email"]]["owner"] = args["owner"]; return {"ok": True}
        raise ValueError("unknown tool " + tool)
class FakeBrowser:
    def __init__(self, env): self.active_page = env
