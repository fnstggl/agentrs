"""CAM's external accounts continue with its lifetime: registry and credentials into the next run and a local mirror."""
import json
import os

from cam_live.runtime import carried_accounts as ca


def _run(tmp_path, name):
    r = tmp_path / name
    (r / "vault").mkdir(parents=True)
    (r / "exec" / "state").mkdir(parents=True)
    (r / "state.json").write_text("{}")
    (r / "task.yaml").write_text("objective_id: x\n")
    return r


def test_registry_and_account_credentials_carry_and_mail_values_do_not(tmp_path):
    src = _run(tmp_path, "src")
    (src / "vault" / "acct.github.com.1.secret.json").write_text(json.dumps({"name": "acct.github.com.1", "value": "v" * 20}))
    (src / "vault" / "mail.github.com.0123abcd.secret.json").write_text("{}")          # one-time: not carried
    (src / "vault" / "discord_bot_token.secret.json").write_text("{}")                 # operator-entered: not carried
    (src / "exec" / "state" / "accounts.json").write_text(json.dumps({"accounts": [{"account_id": "a1"}]}))
    new = tmp_path / "new"
    new.mkdir()
    mirror = tmp_path / "mirror"
    out = ca.stage(str(src / "checkpoints" / "ckpt_1"), str(new), mirror_dir=str(mirror))
    assert out["carried_accounts"] == 1 and out["carried_account_credentials"] == 1
    assert sorted(os.listdir(new / "vault")) == ["acct.github.com.1.secret.json"]
    assert json.loads((new / "exec" / "state" / "accounts.json").read_text())["accounts"][0]["account_id"] == "a1"
    assert oct(os.stat(new / "vault" / "acct.github.com.1.secret.json").st_mode & 0o777) == "0o600"
    assert sorted(os.listdir(mirror)) == ["accounts.json", "acct.github.com.1.secret.json"]
    # a later run whose source lost them is restored from the mirror
    bare = _run(tmp_path, "bare")
    again = tmp_path / "again"
    again.mkdir()
    out = ca.stage(str(bare), str(again), mirror_dir=str(mirror))
    assert out["carried_account_credentials"] == 1 and (again / "exec" / "state" / "accounts.json").exists()
