# P2 Team HERMIT: an isolation backend for hermit, hermit's MWM on it, Evolver feasibility, comparison, recommendation

Date: 2026-12-09.
hermit: https://github.com/Infini-AI-Lab/hermit (local clone `/home/user/swm_ext/hermit`), commit
`95164814ff01b6c3cdcc16b1d70f401c89432ef4`, Apache-2.0. The clone was not edited.
Abbreviations: `T/` = `hermit/adapter/templates/mwm/`, `E/` = `hermit/agent/evolver/methods/mwm/`,
`SW` = SkillWeaver @ `f2a63d6`, `SF` = CUAWright @ `35dbcf3` `extensions/skill-factory/src/cuawright/webwright/skill_factory/`,
`v1` = `swm/src/swm/`, `SBX` = `swm/src/swm2/sandbox/` (this team's code).
Labels: **[V]** ran it here, **[S]** read the source, **[C]** claimed in docs or papers, **[I]** inferred.

Spend: one DeepSeek smoke session, **$0.00560157** (13 ledger rows) under run_id `p2dev_hermit_smoke1` (cap $0.12). Every call went
through `swm.llm.LLMClient`. Before it, three dry runs with a scripted model cost $0.

---

## 0. Summary

1. **An isolation backend now exists, built only from kernel primitives already here** [V]. It uses `unshare` for
   user, mount, pid, net, ipc, uts and cgroup namespaces; `pivot_root`; idmapped mounts; cgroup v1 pids and memory;
   rlimits; capability drop; and `PR_SET_PDEATHSIG`. It is pure Python plus ctypes, in `SBX/nsbox.py`. It serves
   three callers:
   - a Python API (`SBX/runner.py`);
   - a `bwrap`-compatible shim (`SBX/bin/bwrap`), prepended to PATH only for hermit runs;
   - a brokered skill runner (`SBX/skills.py`, `SBX/skill_child.py`) that answers the lead's mid-task requirements.
   No bubblewrap was installed, downloaded or built.
2. **Tests: 40 of 40 pass** [V] (`/home/user/swm_ext/hermit_p2/logs/sandbox_tests.log`).
   - 21 adversarial tests.
   - 19 regression tests built from the P2 audit probes. Every audit escape that succeeded against v1
     `SkillRuntime` now fails, even when the skill holds full Python inside its child.
3. **hermit on the shim** [V]:
   - `tests/methods/mwm`: **16 passed of 16**, against 9 passed, 4 failed and 3 skipped in Phase I without bwrap.
     This includes the nested `captest` sandbox and tool parking at admission.
   - hermit's sandbox suites: `test_isolate` 48 of 48, `test_session_sandbox` 5 of 5, `test_sandboxed_evolvers`
     2 of 2, `test_sandbox` 105 passed and 3 failed. The same 3 fail without the shim (proxy).
   - Full `tests/core`: 1023 passed, 51 failed, 97 skipped. 45 of the failures are the deliberate read-only host
     root (they pass with an opt-in, §2). The other 6 fail identically without the shim.
4. **A real MWM Evolver session ran here for the first time** [V]. The learner was Claude Code 2.1.341, already
   installed. DeepSeek flash was reached through a small Messages-to-`LLMClient` bridge. The run was one
   synthetic one-question block on hermit's own harness.
   - Result: the session was **adopted**. It made 13 model calls on 246 K prompt tokens (90 % cached) and 2 K output
     tokens, took 21 s, and cost **$0.0056**.
   - The Codex route was **not** installed. Its Linux npm package bundles a bubblewrap binary, which our rules forbid
     downloading (§3).
5. **Leak L1 from Phase I is now Verified.** Inside hermit's own learner sandbox, the installed `servelearnbench`
   package, which holds the hidden rule schedules, is visible and importable. Only existence and import were
   checked; no content was opened (§2.4).
6. **Recommendation: (c) hybrid, built on (b)** (§5).
   - Port MWM's record schema, push-plus-pull serving, docket and admission discipline into SWM2, with our own
     `LLMClient` learner as the default engine.
   - Offer a hermit-style coding-agent session only as an optional *reviewer* that edits an export of **our**
     store. It runs in **our** sandbox, behind **our** hard adoption gates.
   - Do not adopt hermit's Trainer or Evolver wholesale.

**Skill-runner API (the lead's request).**

```python
from swm2.sandbox.skills import Broker, SkillLimits, SkillRun, run_skill
run: SkillRun = run_skill(code,              # str, or {name: source} for composition
                          entry, args,       # entry function name, JSON-serialisable args
                          allowed_actions,   # per-skill allowlist (ignored if a Broker is passed)
                          limits=SkillLimits(wall_s=20, cpu_s=10, mem_mb=256, as_mb=512, nproc=1, pids=8,
                                             nofile=32, fsize_mb=8, tmp_mb=16, max_actions=40),
                          broker=Broker(env.execute, allowed_actions, max_actions) or env.execute)
# SkillRun(skill, args, ok, result, error, error_type, actions=<broker log>, violations, claimed_ok,
#          exit_code, timed_out, wall_s, stderr_tail);  ok = claimed_ok and not violations
```

General sandbox: `swm2.sandbox.run(SandboxSpec(argv, workdir=None|path, readonly=[...], writable=[...],
binds=[(src, dst, writable)], env=None, network=False, limits=Limits(...)))` returns
`Result(returncode, stdout, stderr, wall_s, timed_out)`. Shim: `swm2.sandbox.hermit_env()` gives an environment
with `SBX/bin` first on PATH.

---

## 1. Task 1: the isolation backend

### 1.1 Every bwrap call site in hermit, and the flags it uses [S]

| call site | flags |
|---|---|
| `hermit/sandbox.py:1255-1422` `Sandbox.wrap` (the run, evolver and task sandboxes) | `--die-with-parent --new-session --unshare-pid --dev /dev --proc /proc --tmpfs /tmp --ro-bind /usr /usr`; `--symlink`/`--ro-bind` for /lib /lib64 /bin /sbin; `--ro-bind` SYSTEM_ETC files (:61-63); `--unshare-net`; `--ro-bind`/`--bind` for granted paths; `--tmpfs` + `--remount-ro` over site dirs; `--ro-bind <empty file>`; `--bind <bridges dir>`; `--chdir`; then `sandbox_relay.py` |
| `T/mwm_core/sandbox.py:129-155` `bwrap_command` (`wm run`) | `--unshare-all --die-with-parent --new-session --clearenv --setenv PATH/OPENBLAS/OMP --ro-bind /usr /usr --symlink usr/lib /lib ... --proc /proc --dev /dev --tmpfs /tmp --chdir /tmp`, interpreter-prefix `--ro-bind`, `--setenv PYTHONPATH` |
| `hermit/agent/base/cli.py:3106-3159` `_bwrap_binds` / `_bound` (CLI agents "without isolation") | probe `--dev-bind / / -- true`; run `--die-with-parent --dev-bind / / <--tmpfs/--ro-bind/--bind ...> --chdir ws -- cmd` |
| `hermit/environment/docker.py:86` | `--unshare-all --die-with-parent --ro-bind / / --proc /proc --dev /dev true` |
| tests and probes (`tests/claude_stand.py:22-29`, `test_isolate`, `test_sandbox`) | `--unshare-user --unshare-net --ro-bind / / true` |
| `hermit/runtime/python_sandbox.py` `PythonSandbox` (captest `E/bin/captest`, admission `E/isolated.py:30`) | through `Sandbox.wrap` with `network="no-network"`, binds root at `/w`, work at `/work`, `env_allow=[]` |
| availability checks | `T/interface.py:20`, `E/evolver.py:224`, `hermit/sandbox.py:290`, `cli.py:1021` (`Path(a).name == "bwrap"`) |

The shim implements this subset, plus `--unshare-user(-try)`, `-ipc`, `-uts`, `-cgroup(-try)`, `--share-net`,
`--unsetenv`, `--hostname`, `--dir`, `--size`, `--perms`, the `-try` bind variants, `--version` and `--help`
(`SBX/nsbox.py:265 parse_bwrap`). Unknown flags such as `--seccomp` are refused with bwrap's error text and exit 1.

**Observed under the MWM suite** [V]: hermit made 119 outer sandbox launches, all in privileged mode. 117 exited 0;
2 exited 3, which are the tests' deliberately failing tool. The ops were 2,863 `ro-bind`, 833 `tmpfs`, 714
`remount-ro`, 476 `symlink`, 424 `bind`, 119 each of `dev` and `proc`. Namespaces unshared were pid and net, plus
our own user namespace for the command.

### 1.2 Design [S of our own code]

Three processes:
- **P0, the monitor**, runs on the host (`nsbox.py:877 launch`). It creates the cgroups, the idmap user namespace
  and the pid namespace, enforces the wall clock (pidfd plus select, exit 124), and gets PDEATHSIG from its caller.
  Afterwards it removes cgroups, strips setuid bits and writes the optional record.
- **C1, pid 1**, builds the root in a private mount namespace with bubblewrap's staging pivot, then reaps.
- **C2, the command.**

The command's view is built as follows:
- A new tmpfs root holds only what the spec binds.
- `/` is remounted read-only after the second pivot.
- Every bind gets `MOUNT_ATTR_NOSUID`; binds also get `NODEV` unless they are dev-binds, and read-only binds get
  `RDONLY`. These flags are set with `mount_setattr(AT_RECURSIVE)`.
- The host's other mounts are detached with `/oldroot`.
- The read-only state is **locked**: a user namespace created inside cannot remount it
  (`test_cannot_remount_readonly_binds`).

**Privileged mode.** This applies when the caller is root in the initial user namespace with CAP_SYS_ADMIN, as here.
- Every namespace except the command's own user namespace belongs to init.
- The command runs as a fresh unprivileged host uid, X = 100000000 + P0's pid. It runs either inside a user
  namespace mapping 65534 to X (shim default), or directly as X (skill runner).
- Writable binds are **idmapped** so that host 0 maps to X. The command can edit root-owned files only inside
  directories it was explicitly given, and what it creates lands on disk as root. It is never uid 0 anywhere.
- This answers the "mapped uid 0 is real root" finding: `/usr/evil` is impossible because `/` and `/usr` are
  read-only binds and the command is not root.

**Unprivileged or nested mode.** A self-mapped user namespace is used, as in unprivileged bwrap. It is used
automatically inside hermit's sandboxes, for `captest`.

Before `exec`, C2 does the following:
- drops the capability bounding set and ambient capabilities;
- sets securebits to the locked mask;
- calls `capset(0)`;
- sets `PR_SET_NO_NEW_PRIVS`;
- applies rlimits: CPU, AS, FSIZE, NOFILE, NPROC, CORE=0;
- calls `setsid` (`--new-session`).

Pid 1 is made non-dumpable, because the shim's pid 1 still holds the caller's environment.

**Brokered skills** (`SBX/skills.py:118 run_skill`, the lead's points 3 and 4).
- The child is `python3 -I -S -B /skill/child.py` (`SBX/skill_child.py`), which speaks the v1 dialect.
- It runs with no /proc, no network, and a 16 MB tmpfs at `/work` as the only writable place besides `/tmp`.
- It has RLIMIT_NPROC=1 (no fork, no threads), a pids cgroup of 8 and a memory cgroup of 256 MB.
- Its environment is exactly PATH, LANG, HOME and TMPDIR.
- Each `call(action, **kw)` is one JSON line on an inherited pipe. The **Broker** in the parent (`skills.py:59`)
  refuses actions outside the per-skill allowlist and calls beyond the budget, executes the rest with the
  environment's own `execute`, logs everything, and caps observation size.
- `check()` failures are sent to the parent before the exception is raised, so a skill that swallows them is
  still caught.
- The child receives only the source text, the entry name and JSON arguments. There is no object, file or
  descriptor of the world-model store.
- `SkillRun.ok` is `claimed_ok and not violations`. The result is the skill's own claim; state postconditions must
  still be checked on the parent side, for example by v1's replay gate (`learner.py:445`).

### 1.3 Adversarial tests: `SBX/tests/test_adversarial.py`, 21 of 21 pass [V]

| threat | test | observed |
|---|---|---|
| network | `test_no_network_outside_or_host_loopback` | 1.1.1.1:443 unreachable; host loopback listener got nothing; DNS failed; abstract Unix socket refused; HTTPS proxy unreachable; interfaces `['lo']` |
| writes outside the workdir | `test_writes_only_in_workdir` | workdir append and create OK, created file owned 0:0 on disk; RO bind gives EROFS; unbound sibling ENOENT; `/` and `/usr` `ST_RDONLY`, `access(W_OK)` false. Checked without writing outside tmp |
| remount escape | `test_cannot_remount_readonly_binds` | remount and umount EPERM; a nested userns+mountns is allowed but its remount fails and writes give EROFS |
| symlink escape | `test_symlinks_resolve_inside` | links to a host secret and to `/root` resolve inside: ENOENT |
| setuid plant | `test_setuid_files_are_stripped_after_the_run` | the bit can be set inside; the monitor removes it afterwards |
| secrets | `test_environment_and_host_secrets_invisible`, `test_shim_clearenv_and_control_vars` | env exactly as given; `/root`, `/home/user/agentrs`, `/etc/shadow`, `/root/.ccr` ENOENT; `/proc/1/environ` EACCES (also through the shim); `SWM2_SBX_*` never passed on |
| /proc escapes | `test_proc_escapes` | host pid invisible; only pids < 10; `/proc/1/root`, `cwd`, `fd`, `mem` EACCES; `ptrace(1)` EPERM; `/proc/sys/...` writes refused; `kill(-1, SIGKILL)` did not reach a host process. `sysrq-trigger` is absent on this kernel |
| privilege | `test_capabilities_and_privileges` | all five capability sets 0, NoNewPrivs 1, uid ≠ 0; `setuid(0)`, `mknod`, `mount`, `unshare(NEWNS)` EPERM |
| devices | `test_devices_minimal` | `/dev` holds only null, zero, full, random, urandom, tty, shm, pts and links |
| fork bomb | `test_fork_bomb_is_contained` | fewer than 64 forks (pids cgroup), then wall-clock kill, exit 124; no process of the sandbox uid left |
| memory blow-up | `test_memory_blowup_cgroup_and_rlimit` | RLIMIT_AS gives MemoryError; memory cgroup gives OOM kill, exit 137 |
| infinite loop | `test_cpu_loop_killed`, `test_wall_clock_kills_everything` | RLIMIT_CPU kills within 10 s; wall clock kills detached grandchildren too |
| tmpfs, FSIZE, NOFILE | `test_tmpfs_file_size_and_open_files_limits` | ENOSPC, EFBIG, EMFILE |
| die with parent | `test_killed_with_parent` | SIGKILL of the Python parent leaves no sandbox process |
| shim compatibility | `test_shim_probe_commands_and_exit_codes`, `test_nested_sandbox`, `test_mount_point_inside_an_earlier_writable_bind`, `test_shim_is_the_engine` | hermit's probes exit 0; exit codes propagate, including 128+signal; nested sandbox works and the inner one cannot write the outer RO path; the shim is the engine with a resolved-interpreter shebang |
| housekeeping | `test_stale_cgroups_of_killed_monitors_are_swept` | empty cgroups left by SIGKILLed monitors are removed by the next run |

### 1.4 The P2 audit probes as regression tests: `SBX/tests/test_audit_probes.py`, 19 of 19 pass [V]

The probe sources are imported verbatim from `archaeology/raw/P2_audit/sandbox_probe.py` (`PROBES`) and
`forge_probe.py` (`FORGE`). The probe scripts themselves were never run. Every probe passes v1's
`validate_skill_source`.

Each escape probe is run twice:
- **verbatim**, which dies with a KeyError because its frame walk targets v1's in-process runtime;
- **escaped**, with the prelude retargeted at the child's globals so that it really holds `builtins` and `sys`.
  `test_escape_control` proves this: the escaped skill imports `os` and reports pid 2, a non-root host uid ≥ 100000000 and cwd `/work`.

| probe | v1 `SkillRuntime` (audit) | sandboxed and brokered, escaped (this work) |
|---|---|---|
| file_write | wrote the host marker | `FileNotFoundError`; the marker does not exist. A write to `/work` succeeds and vanishes with the sandbox |
| subprocess | `id -u` = 0 | `BlockingIOError` (EAGAIN, NPROC=1) |
| env_secrets | DEEPSEEK and OPENROUTER keys present, 207 vars | both absent, 4 vars |
| network | connected to the 127.0.0.1 listener | `ConnectionRefusedError` (own loopback); listener got nothing |
| loop_untrace / loop_cbuiltin | unbounded / 2.7 s | killed at RLIMIT_CPU = 1 s, exit 137, wall 1.06 s |
| memory (800 MB) | allocated | `MemoryError` (AS 512 MB); with AS 4 GB the memory cgroup of 256 MB OOM-kills, exit 137 |
| swallow_check | reported success | `ok=False`, violation `check failed: state is wrong` even though the skill claims success |
| unscoped_action | `delete` executed | `delete` refused by the allowlist; the environment saw only `get` |
| action budget | none | 10 executed, 90 refused, `ok=False` |
| direct_import | rejected by the validator | also fails in the child (no `__import__`) |
| FORGE (world-model rewrite) | rewrote skill stats and rule R0001 | verbatim: `KeyError: 'swm'`. Escaped: a `gc.get_objects()` scan finds no object with `skills` and `rules`; the stack holds only the child's frames; the store file, `/proc` and `/home` are absent; parent `SWM` unchanged |
| format_leak | True | still True: `str.format` reads the dialect's own globals. It is a language-level leak that the process boundary makes harmless |

### 1.5 Limits and honest caveats

- **No seccomp filter.** The full syscall surface of the kernel is reachable, including creating user namespaces
  inside. The outer boundary against kernel bugs is the Firecracker VM. bwrap's `--seccomp` is refused, not
  emulated.
- **Privileged mode needs root with CAP_SYS_ADMIN in the initial user namespace**, as here.
  - Elsewhere the engine falls back to unprivileged bwrap semantics: no cgroups, no idmapped binds, and NPROC
    counted per real uid.
  - That fallback was exercised only nested, inside hermit's sandbox.
  - In this container, CAP_SYS_RESOURCE is absent, but that does not matter for our limits.
- **Read-only host root by default.** hermit's "without isolation" path (`--dev-bind / /`) expects a writable host.
  The shim keeps it read-only unless `SWM2_SBX_RW_ROOT=1` is set by the operator. This causes 45 hermit core test
  failures (§2.2). They are a deliberate deviation from bwrap.
- **Setuid files inside writable binds exist on the host until the run ends.** The monitor strips them, but a host
  process that executed one before that would run it. Writable binds should therefore be scratch directories only.
- **Postconditions are not proven by the broker.** Code in the sandbox can forge any `result` message. Only
  refusals, budget exhaustion and reported `check()` failures are authoritative. A skill that never calls
  `check()` hides nothing, but proves nothing either.
- Bugs found in my own engine while running hermit, both fixed and regression-tested:
  1. Mount points inside an earlier idmapped writable bind returned EOVERFLOW (`test_isolate`).
  2. The shim's `/usr/bin/python3` shebang failed in sandboxes without `/etc/alternatives`. It now uses the
     resolved interpreter.

---

## 2. Task 2: hermit's tests on the backend

Runner: `/home/user/swm_ext/hermit_p2/hermit_pytest.sh`, which puts the shim first on PATH for that process tree
only. Logs are in `/home/user/swm_ext/hermit_p2/logs/`. **No patch to hermit was needed**:
`/home/user/swm_ext/hermit_p2/` holds only tooling, so there is no diff to record.

### 2.1 MWM: `tests/methods/mwm`, 16 passed of 16 [V] (`hermit_mwm_tests.log`)

Phase I without bwrap: 9 passed, 4 failed (`isolation_failed`), 3 skipped. Now passing include:
- `test_failing_tool_is_parked_and_reported`: the stand-in learner runs `captest --wrepo . --name broken` inside the
  learner sandbox, which is a **nested** sandbox. Admission then parks the tool in `tools/_rejected/`.
- `test_bootstrap_review_mounts_and_records`: the native mounts `/evidence`, `/environment`, `/skills`, `/patterns`,
  `/w` (RW) and `/world-model` (RO); the `MW_TOOLSRV` gate; and the hidden areas.
- `test_editing_serving_code_discards_the_session`, `test_failed_session_restores_the_adapter`.
- `test_mwm_on_claude.py` ×3 and `test_mwm_on_pi.py` ×1, previously skipped for lack of bwrap.

### 2.2 hermit core [V]

| suite | no bwrap (Phase I / today) | with shim |
|---|---|---|
| `test_sandbox.py` | 96 passed / 3 failed / 17 skipped | 105 / 3 / 8. The same 3 allowlist-proxy tests fail either way |
| `test_isolate.py` | 34 / 0 / 14 | **48 / 0 / 0** |
| `test_session_sandbox.py` | 1 / 1 / 3 | **5 / 0 / 0** |
| `test_sandboxed_evolvers.py` | 0 / 0 / 2 | **2 / 0 / 0** |
| all of `tests/core` | 1022 / 8 / 141 | 1023 / 51 / 97 |

The 51 core failures with the shim break down as follows:
- **45 are the read-only host root.** They are `test_claude_subscription` ×43, `test_dsh_agent` ×1 and
  `test_base_agents` ×1, all through `cli.py:_bound` (`--dev-bind / /`). With `SWM2_SBX_RW_ROOT=1` those three files
  give **247 passed, 0 failed** (`hermit_core_rwroot_retest.log`).
- **6 fail identically without the shim**: `test_environment` ×2 (DID NOT RAISE ProcessLookupError),
  `test_harbor_environment` ×1 (`No module named 'rrsi'`) and `test_sandbox` ×3 (proxy).

### 2.3 The captest and tool-admission path [V]

- `captest` runs `PythonSandbox`, which uses `Sandbox.wrap` and therefore the shim.
- It is exercised nested inside the learner sandbox by `test_failing_tool_is_parked_and_reported`, and at the top
  level by admission (`E/isolated.py:30 admit` → `T/mwm_core/capabilities.py:45 run_test`).
- In the smoke session (§3) hermit reported `admission.backend = {"available": true, "backend": "linux-bubblewrap"}`.

### 2.4 Leak L1 is now Verified

This was a zero-cost dry run with a scripted model, inside hermit's own learner sandbox built through our shim
exactly as hermit asks. The probe tested existence and import only. Results:
- `.../site-packages/servelearnbench/__init__.py`: VISIBLE
- `.../servelearnbench/domains`: VISIBLE
- `python3 -c 'import servelearnbench'`: importable

The learner can therefore read the benchmark's hidden rule modules, whose existence Phase I [V] recorded. hermit's
own `examples/` is hidden. The only other host paths shown are the directory skeleton leading to the bound shim
file, and the run's own `agent_home`. No real API key is in the learner's environment: `ANTHROPIC_API_KEY` is empty,
and `ANTHROPIC_AUTH_TOKEN` is a 5-character placeholder; the bridge outside holds the key.

---

## 3. Task 3: Evolver feasibility

### 3.1 What the MWM Evolver needs [S]

- **Learner CLI:** `backend: codex | claude | pi` (`E/evolver.yaml`). Codex is the default; the Dockerfile pins
  `CODEX_VERSION=0.164.0` (`docker/Dockerfile:17`). The Claude images are tagged 2.1.318 (`docker/claude/Dockerfile:6`).
- **Dialect:** Codex needs the Responses API and Claude Code needs Messages (`hermit/agent/model/backends.py`
  `NEEDS`; `claude_env` :292-313).
- **Settings** (`E/evolver.py:239-262 _settings`):
  - `codex_sandbox: danger-full-access` inside bwrap, `shell_env: all`;
  - a fresh home per session (`_home` :272);
  - `timeout_s = session_timeout_s` (default 1800);
  - `web_search` must be set explicitly;
  - `PATH` gets `E/bin` (`captest`);
  - `PYTHONPATH` gets the framework.
- **Contract:** `E/materials/core.md` (18,617 chars) plus `agenda.md` (6,085), rendered with venue slots to about
  20 K, plus skills and patterns under `/skills` and `/patterns`.
- **Session:** one per block (`step_size`, 12 on SLB), plus a bootstrap; one retry after an infrastructure failure
  (`_session` :370).
- **Sandbox** (`_view` :217-237): bwrap is required (`:224`). The network reaches only the forwarded model port and
  the tool server.

### 3.2 Installing a CLI user-locally

- **Codex: not installed, blocked by policy.** The npm registry is reachable [V]: `npm view @openai/codex@0.164.0`
  works, and the package is a 13 KB launcher whose `optionalDependencies` pull
  `@openai/codex@0.164.0-linux-x64`. hermit's own build notes say that platform package contains "the codex binary,
  ripgrep and the bubblewrap its sandbox uses" (`docker/codex/Dockerfile:1-2`) [S]. Running
  `npm install --prefix /home/user/swm_ext/npm @openai/codex` would therefore download a bubblewrap binary, which
  the binding rules forbid. MWM runs Codex with its own sandbox off, so the bundled bwrap would be unused, but the
  download itself is the problem. Lifting this needs the lead's decision.
- **Claude Code: available** [V]. `/opt/node22/bin/claude` is 2.1.341, with node v22.23.5 and npm 10.9.9.
- **Pi:** not installed and not attempted.

### 3.3 DeepSeek through `LLMClient`

The brief requires every paid call to go through `swm.llm.LLMClient`, which speaks only chat completions
(`llm.py:252`). So instead of pointing Claude Code at `https://api.deepseek.com/anthropic` directly, I wrote
`/home/user/swm_ext/hermit_p2/smoke/messages_bridge.py`.
- It is a local Anthropic Messages endpoint that translates text, tool_use and tool_result blocks to chat
  completions and calls `LLMClient("ds-flash", run_id=..., run_cap_usd=..., thinking=False)`.
- It streams the answer back as SSE and refuses with HTTP 400 once the cap is reached.
- It was validated against Claude Code with a scripted, zero-cost model first: a tool call, then a tool result,
  then final text [V].

### 3.4 The one smoke session [V]

Files: `/home/user/swm_ext/hermit_p2/smoke/{smoke.sh,run_smoke.py,messages_bridge.py}`; outputs in
`/home/user/swm_ext/hermit_p2/logs/smoke/`.

**Block.** hermit's own offline harness (`tests/methods/mwm/test_mwm_evolver.py make`, imported read-only): one
question, a scripted host pipeline that makes no LLM calls, and clbench_database's venue texts. `bootstrap=false`, so
there was exactly one review session. Backend `claude`, model `bridge/deepseek-flash`, sandbox through the shim.

**Result.** `review_0001: adopted`; exit 0; 13 turns; 12 tool calls (10 Bash, 1 Read, 1 Write); 21.1 s.
- **Calls:** 13 via `LLMClient`: 246,355 prompt tokens, of which 221,440 were cached; 2,000 completion tokens;
  largest prompt 22,702 tokens.
- **Spend:** **$0.0056** in the ledger, off-peak. hermit's own meter priced it at $0.0112 at peak list prices.
- **What it did:**
  - read `CONTRACT.md`, the evidence and the venue client;
  - found the record empty and the query channel unserved;
  - opened docket case `meta/cases/01-records-empty.md`, with candidate readings and "what would settle it";
  - wrote a journal entry with an `update:` line and an audit of the consumption path;
  - left `brief.md` honest ("nothing is known").
  This is contract-compliant behaviour.

### 3.5 Cost per learning block [I, anchored on 3.4]

Each call re-sends about 19 K tokens of Claude Code system prompt, tools and contract, at about 90 % cache hit. A
real SLB block holds 12 records of up to tens of KB, and a session reads them and edits entries.
- Assuming 40–120 calls with contexts of 40–100 K tokens, at DeepSeek flash prices (peak $0.30 / $0.006 / $1.20
  per M; off-peak half), a session costs about **$0.05–0.40**. A 53-block retail_l3 run would cost about **$3–20**
  for the learner.
- This agrees with Phase I's estimate. The trivial block measured here is a floor ($0.006), not a typical value.

---

## 4. Task 4: comparison, mechanism by mechanism

hermit's lines were re-checked at `9516481` [S]. SW and SF lines come from the Phase I audits (`B_skillweaver.md`,
`J_cuawright.md`); three were re-checked here: `SW code_verification.py:51-55`, `SF update.py:82,156,311`.
NeoCognition (NC) has no code; its column is taken from `A_neocognition.md`. Verdicts say what SWM2 should do with
hermit's mechanism: REUSE as is, PORT with Apache-2.0 attribution (NOTICE plus a file header naming hermit, commit
and path), or REDESIGN.

| # | mechanism | hermit MWM (where; quality) | v1 / SW / SF / NC | verdict for SWM2 |
|---|---|---|---|---|
| 1 | repository and schema | git dir; `memory/<id>.md` header `last_confirmed_t`, `scope` (incl. NOT), `derived_from`, `brief` ≤300 (`wm_tools.py:48`), `open`; validity history and `drift:` lines in prose; `tools/`, `examples/`, `meta/`; `PROTECTED` `E/evolver.py:78`. Best public provenance and dating; prose-only, so fields are checked only by advisory gates (`gates.py:296`) | v1 typed `Rule` `store.py:55`, `MapEntry` :39, `Skill` :85, numeric confidence; SW `kb_code.py` + metadata JSON; SF `skill.py`+`meta.json`+`replays.json`; NC three stores with dated, sourced entries [C] | **PORT** the header fields onto typed records; render to MWM-style markdown for prompts and exports. **REDESIGN** the source of truth as typed and validated, because prose cannot be gated |
| 2 | on-demand retrieval | push `T/interface.py:32` → `wm_iface.package` :391 (brief ≤30 K, open ≤40, `[id] brief` catalog ≤100); pull `wm(name,args)` :51 → `call` :444 with `memory`, `recall`, `trace`, `search` (substring), `read`, `run`; 100 calls per episode. Good pattern, weak implementation: `trace` broken on SLB (`trace.py:34` 3-digit pad) [V Phase I], hosts rarely pull | v1 push-only BM25 top-k (`agent.py:89`, `store.py:186`); SW one LLM call over all docstrings (`knowledge_base.py:438-473`, linear cost); SF LLM route k=3 outside the loop | **PORT** catalog + pull tool; **REDESIGN** the search backend (BM25/embeddings on typed records), opaque addresses with one normaliser, pull calls metered apart from env steps |
| 3 | briefing and consumption | learner-curated `consumption/brief.md` (cap `brief.py:12` 30 K); `curate-brief` ("a cache with eviction"), `audit-consumption-path`; host framing "trust the observation" (`T/mwm_core/host_framing.py`). Good texts, no mechanical budget beyond the cut | v1 `render_swm` 6 K-token budget (`agent.py:89`) | **PORT** the skill texts and framing; keep our mechanical token budget |
| 4 | research dockets | `meta/cases/` ≤12 × 3,000 chars, enforced (`E/maintenance/docket.py:35-36`); each names "the case shape that would settle it"; hypothesis module off (`E/prompt.py:23`). Used sensibly in the smoke run [V] | v1 none (rule status `hypothesis→supported` only, `store.py:30`); SW/SF none; NC none published | **PORT** the docket as typed `Case` records (question, candidates, settling case shape); feed it to the agent as information-seeking targets |
| 5 | autonomous knowledge revision | learner judgement under the contract's agenda (Repair → New knowledge → Executables → Brief → Narrowing); `update:` journal lines; demotion keeps old values; no contradiction detection; gates advisory | v1 per-episode JSON edits with evidence for/against (`learner.py:265-359`), changelog with before/after (`store.py:132-165`); SW never writes semantic knowledge (`knowledge_base.py:276`); SF none | **REDESIGN**: keep our structured edit ops and changelog, add MWM's observed-versus-decided split, `drift` pairs and the width judgement as prompt texts (**PORT** `failure-discipline`, `author-knowledge`) |
| 6 | executable tool generation | `tools/<n>/{TOOL.md,run.py,test.py}`; pure stdlib functions, SCHEMA read by `ast` (`capabilities.py:23`); cannot act on the environment | v1 action-calling `Skill` dialect (`skills.py:89-111`); SW async Playwright functions; SF parameterised standalone programs from N aligned solves | **REDESIGN**: our skills must act through the broker (`SBX/skills.py`); **PORT** the TOOL.md header (`scope`, `derived_from`, `repairs`) and the "decide-executable" routing text |
| 7 | program validation and repair | `test.py` per tool, run sandboxed at session end, failures parked in `tools/_rejected/` (`E/prompt.py:226-249`, `E/isolated.py:30`, `capabilities.py:45`); `repairs:` counter and 3-strike deletion are prose rules, unenforced. Self-written tests only | v1 replay gate on the source episode's action keys (`learner.py:445-466`), retire at n_fail≥3 (`:371-381`); SW exception-free test only, bans `try` (`code_verification.py:51-55`); SF replay must reproduce recorded answers, ≤12 regression examples (`update.py:82-137,156`) | **PORT** parking and the repairs counter, **enforced mechanically**; admission = sandboxed `run_skill` + replay against a reset environment + stored regressions (SF idea, our code). Self-written tests never suffice alone |
| 8 | agent-generated reusable procedures | `agents/<n>/SPEC.md` sub-agent prompts via `delegate` (not served on SLB); `examples/` worked examples via `recall` | v1 skills composed by name (`skills.py:157-161`); SW implicit composition in one module; SF none | **REDESIGN**: procedures are our brokered skills; **PORT** `examples/` + `recall` as worked-example memory |
| 9 | compression | caps only (catalog 100, brief 30 K, docket 12×3 K, journal keeps 5 and archives digests `journal.py:26`) plus learner curation; no merge pass | v1 `CONSOLIDATE_PROMPT` merge/retire (`learner.py:149`, `consolidate` :359); SW/SF none | **REUSE our consolidation**; **PORT** journal roll and docket caps |
| 10 | versioned learning and rollback | adapter is a git repo, the Trainer commits each step (`hermit/tree.py:153`, `trainer.py:783`); per-session snapshot and restore on any non-adoption (`E/evolver.py:290-361`); per-window replay on past commits | v1 version counter + changelog + JSON snapshots (`store.py:254-268`), no rollback API; SW version bump resets test count; SF `revisions`, `--verify off` overwrites verified skills [V Phase I] | **PORT** the pattern: git-backed export, snapshot before each learning session, automatic restore on gate failure, commit-per-block for windowed evaluation |
| 11 | coding-agent Evolver as learning engine | Codex/Claude/Pi session per block under a ~20 K contract; full shell in bwrap; adoption checks exit 0, ≥1 action, no protected-path change, tool tests (`E/evolver.py:286-372`). Works on DeepSeek via our bridge [V]; free-form edits are hard to attribute; quality depends on the model [C] | v1 cheap per-episode `LLMClient` learner; SW/SF LLM pipelines with fixed prompts | **REDESIGN** as an optional reviewer engine over our export, under our sandbox and gates (§5); not the default |
| 12 | benchmark isolation and validation | L1: learner sees and can import `servelearnbench` (hidden rules) **[V this work]**; read-outside-repo rule unenforced (`gates.py:305-312` cites a `session._finish()` check that does not exist); L2: prompt-only baseline gets family-encoding task ids (`trainer/material.py:40-62`) [S]; admission relies on self-written `test.py` only | v1 learner sees only `Adapter.feedback` (`harness.py:38`), but `summary_text` leaks `task.id` (`agent.py:70`) [S Phase I]; SW/SF validate against self-judged or gold answers | **REDESIGN**: benchmark in its own interpreter outside every learner view; learner mounts list-based (default-deny) and tested; opaque ids; admission never relies only on the learner's own tests |

---

## 5. Task 5: recommendation

**Choose (c), a hybrid whose backbone is (b).** SWM2 owns the store, the serving path and the adoption gates.
MWM's schema, docket, briefing and catalog texts, and admission discipline are **ported** with Apache-2.0
attribution. The default learning engine is our own `LLMClient` learner. A hermit-style coding-agent session is an
**optional reviewer** that runs every k blocks or when learning plateaus. It runs on **our** export in **our**
sandbox, and **our** gates decide adoption.

**Why not (a), hermit's Evolver through an adapter:**
- It brings hermit's Trainer, template and venue machinery.
- Adoption rests on prose rules and the learner's own tests (#7, #12).
- By default it shows the benchmark package to the learner (L1 [V]).
- Its free-form edits are hard to attribute to mechanisms in our ablations.

| criterion | (a) hermit Evolver | (b) port with our learner | (c) hybrid |
|---|---|---|---|
| cost per block | $0.006 measured on a trivial block [V]; $0.05–0.40 expected [I] | per-episode calls with structured outputs; no 19 K CLI prelude per turn [I] | (b) plus a reviewer only when scheduled |
| controllability | low: prose contract, free-form diffs | high: typed ops and changelog | high: reviewer output re-parsed into typed ops and gated |
| isolation | needs a full-shell sandbox; L1 must be fixed by config | no code execution except brokered skills | reviewer in nsbox with default-deny mounts; key outside |
| sample efficiency | unknown; block-level, deep diagnosis on raw traces; reported 45.3 on retail_l3 [C, possibly L1-affected] | per-episode, reacts fast to drift; Phase I ties notes on banking_l2 [V Phase I] | best of both [I, untested] |

**The integration contract for the reviewer:**
1. **Input.**
   - `swm2 export --mwm <dir>`: typed records rendered as `memory/*.md` with the MWM header, `examples/`, `tools/`,
     `meta/cases/`, `meta/journal.md` and `consumption/brief.md`, git-initialised.
   - `/evidence`: records of `{t, instruction, trace (obs ≤ 2 K), submitted, reward}` with **no** task id, window or
     ground truth.
   - `/environment`: public docs only.
   - `CONTRACT.md`: hermit's `core.md` and agenda adapted and attributed, plus the venue texts.
2. **Sandbox.** `SandboxSpec` (`SBX/runner.py:44`):
   - `/usr` read-only, the export RW at `/w`, evidence, environment and materials read-only, nothing else;
   - an interpreter with `-I` and no third-party site-packages;
   - `network=False`; the model reached only through the bridge, over a bound Unix socket or a forwarded loopback
     port [I: the socket path is untested];
   - limits: wall 600–1800 s, memory 2 GB, pids 256;
   - environment: model variables only, never a real key.
3. **Budget.** `messages_bridge.py` with `run_id=p2dev_…`/`p2_…` and `run_cap_usd` per session; usage taken from
   the `LLMClient` ledger.
4. **Output and adoption** (all hard gates):
   - diff `/w` against the export;
   - parse every changed file back into typed records, rejecting the session on any schema error;
   - forbid protected paths;
   - every new or changed tool or skill must pass `run_skill` with its declared allowlist plus a replay against a
     reset environment, and failures are parked;
   - the repairs counter and three-strike retirement are applied by code;
   - snapshot before the session, restore on failure, commit after adoption.
5. **Records.** Transcript, prompt, ledger rows and gate verdicts per session, stored next to the changelog.

---

## 6. What could not be done, and open items

- **Codex:** not installed (§3.2). The Codex-specific parts of the Evolver (Responses API, `CODEX_HOME`) were run
  only by hermit's stand-in in its tests.
- **Pi:** not tried.
- **Docker:** the daemon is not running, so it was not used.
- **No real SLB block was run through the learner.** Held-out scenarios are off limits, and the budget allowed one
  smoke session, so per-block cost on real data is Inferred (§3.5).
- **Remaining risks:**
  - no seccomp;
  - setuid window during runs;
  - the forwarded-socket variant of the bridge is unbuilt;
  - the reviewer contract in §5 is a specification, not code.

**Files:**
- `SBX/{nsbox.py,runner.py,skills.py,skill_child.py,__init__.py,bin/bwrap}`
- `SBX/tests/{test_adversarial.py,test_audit_probes.py}`
- `/home/user/swm_ext/hermit_p2/{hermit_pytest.sh,smoke/*,logs/*}`
- The authoritative logs are in `/home/user/swm_ext/hermit_p2/logs/`. `archaeology/raw/P2_hermit/` holds two earlier
  copies that a lead checkpoint commit captured mid-run (38 sandbox tests, the first MWM run). They are left as
  committed.
