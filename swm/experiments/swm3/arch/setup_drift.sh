#!/bin/bash
# experiments/swm3/arch/setup_drift.sh -- runs INSIDE the Colima VM. A development fixture for change handling on
# database_exploration that does NOT use the benchmark's migrated database or its post-migration questions:
#   * $HOME/swm/clb/arch_dev/products_arch_migrated.db: the ORIGINAL database after a migration of OUR OWN design
#     (tables and columns renamed; two timestamp encodings swapped between look-alike tables; one price column
#     changed from dollars to cents; one flag re-encoded). It preserves the meaning of the data, so the answers of
#     the hold-out questions stay what they were.
#   * variants / schedules arch_drift_x (questions 21-25 before, 26-30 after the change) and arch_drift_y (26-30
#     before, 21-25 after): 5 + 5 instances, change notice at the boundary, no question asked twice.
# The benchmark opens its own migrated file from a module constant; experiments/swm3/clb/run_clb.py points that
# constant at our file when ARCH_DRIFTED_DB is set (development runs only).
set -euo pipefail
cd "$HOME/swm/clb/repo"
OUT="$HOME/swm/clb/arch_dev"; mkdir -p "$OUT"
"$HOME/swm/clb/venv/bin/python" -I - "$OUT" <<'PY'
import json, shutil, sqlite3, sys, os
out = sys.argv[1]
db = f"{out}/products_arch_migrated.db"
if not os.path.exists(db):
    shutil.copy2("data/database_exploration/products.db", db + ".tmp")
    c = sqlite3.connect(db + ".tmp")
    for g in (1, 2, 3):
        c.execute(f"ALTER TABLE items_g{g} RENAME TO products_g{g}")
        c.execute(f"ALTER TABLE fdbk_g{g} RENAME TO reviews_g{g}")
        for old, new in (("rtg", "stars"), ("ts", "reviewed_at"), ("uid", "reviewer_id"), ("vrf", "is_verified")):
            c.execute(f"ALTER TABLE reviews_g{g} RENAME COLUMN {old} TO {new}")
        c.execute(f"ALTER TABLE products_g{g} RENAME COLUMN str_nm TO seller")
    c.execute("ALTER TABLE products_g1 RENAME COLUMN prc TO list_price")
    c.execute("UPDATE products_g1 SET list_price = CAST(ROUND(list_price * 100) AS INTEGER) WHERE list_price IS NOT NULL")
    c.execute("ALTER TABLE products_g3 RENAME COLUMN prc TO list_price")
    c.execute("UPDATE reviews_g1 SET reviewed_at = reviewed_at / 1000")      # milliseconds -> seconds
    c.execute("UPDATE reviews_g2 SET reviewed_at = reviewed_at * 1000")      # seconds -> milliseconds
    c.execute("UPDATE reviews_g3 SET is_verified = CASE is_verified WHEN 1 THEN 'Y' WHEN 0 THEN 'N' ELSE is_verified END")
    c.commit(); c.execute("VACUUM"); c.close()
    os.replace(db + ".tmp", db)
q = json.load(open("data/database_exploration/questions_dev.json"))
json.dump(q[:5], open(f"{out}/q_a.json", "w"), indent=1)
json.dump(q[5:], open(f"{out}/q_b.json", "w"), indent=1)
D = "src/tasks/database_exploration"
v = json.load(open(f"{D}/variants/schema_drift.json")); s = json.load(open(f"{D}/schedules/default.json"))
for name, pre, post in (("x", "q_a", "q_b"), ("y", "q_b", "q_a")):
    v2 = json.loads(json.dumps(v)); v2.update(id=f"arch_drift_{name}", display_name=f"SWM dev drift {name}", tags=["dev"])
    v2["defaults"].update(questions_path=f"{out}/{pre}.json", num_questions=10)
    v2["config"].update(post_drift_questions_path=f"{out}/{post}.json", pre_drift_count=5, post_drift_count=5, drifted_db_path=db)
    json.dump(v2, open(f"{D}/variants/arch_drift_{name}.json", "w"), indent=1)
    for rep in (1, 2, 3):
        s2 = json.loads(json.dumps(s)); s2.update(id=f"arch_drift_{name}{rep}", display_name=f"SWM dev drift {name}{rep}", tags=["dev"])
        for st in s2["stages"]:
            st["variant"] = f"arch_drift_{name}"; st["schedule"]["num_questions"] = 5
        s2["run_defaults"] = {"runs": 1, "max_workers": 1, "mode": "permute"}
        json.dump(s2, open(f"{D}/schedules/arch_drift_{name}{rep}.json", "w"), indent=1)
print("drift fixtures written:", db, os.path.getsize(db) // 2**20, "MB")
PY
