# Running swm in the Colima VM (nsbox skill sandbox)

Learned Python skills are executed by `swm2.skills.sandbox_exec.run_sandboxed`. Its general-Python backend,
`nsbox` (`src/swm2/sandbox/`), needs Linux namespaces and cgroups, so on macOS the backend that is selected
automatically is the dialect interpreter (`interp`). To run experiments with skills as real Python under kernel
isolation, run the agent process inside the Colima VM with the scripts in this directory.

| script | run from | what it does |
|---|---|---|
| `bootstrap.sh` | macOS | idempotent: starts the VM if stopped, **checks** (never changes) the mount policy, sets the sysctl, cgroup delegation, apt packages and the uv venv inside the VM, runs the sandbox self-test and prints its result |
| `run.sh [-e NAME]... [--selftest] [--] <command...>` | macOS | runs a command inside the VM, in this worktree's `swm/` directory, inside a delegated cgroup scope, forwarding only the named environment variables |
| `test.sh [--sandbox \| --privileged \| --all \| -- <pytest args>]` | macOS | self-test + the sandbox and skills test suites inside the VM |
| `_inner.sh` | (VM, internal) | the VM half of `run.sh` |

Nothing is installed on macOS and Colima's configuration is never modified by these scripts.

## One-time set-up

```sh
scripts/vm/bootstrap.sh        # exit 0 only if every isolation property of the self-test holds
```

It expects the Colima profile to share exactly one host directory, `~/Projects` (the directory that contains this
worktree), writable, over virtiofs, and `forwardAgent: false`; it refuses to continue if more of the home directory
is visible in the VM. Inside the VM it makes sure of:

* `kernel.apparmor_restrict_unprivileged_userns=0` (persisted in `/etc/sysctl.d/60-swm-userns.conf`): Ubuntu 24.04
  otherwise refuses the unprivileged user namespace the sandbox is built on;
* cgroup v2 with the `memory` and `pids` controllers delegated to the user's systemd manager (`user@<uid>.service`;
  Ubuntu's default, a drop-in is written only if it is not the case) and `loginctl enable-linger`;
* apt: `python3` (the engine and the skill child run on `/usr/bin/python3`, 3.12), `git`, `curl`, `ca-certificates`;
* `~/swm/venv` (VM-local disk): Python 3.13 from uv, the packages of AutomationBench's `uv.lock`, AutomationBench
  itself editable from the shared checkout, pytest.

## Running a live experiment so that skills execute under nsbox

```sh
export DEEPSEEK_API_KEY=...                      # in the macOS shell only; never written to a file by you
scripts/vm/run.sh --selftest -e DEEPSEEK_API_KEY -- \
    python experiments/run_ab.py --run-id <id> --condition <condition> --cap <dollars> ...
```

* `--selftest` runs `python -m swm2.sandbox.selftest` first and does not start the command unless it exits 0.
* The command runs with cwd = `<worktree>/swm` (same path as on macOS), `PYTHONPATH=<worktree>/swm/src`,
  `SWM_AB_ROOT` = the AutomationBench checkout, the VM venv's `python` first on `PATH`.
* Do **not** set `SWM2_SKILL_BACKEND`: with nothing set, `sandbox_exec.select_backend()` picks `nsbox` when a probe
  run works and `interp` otherwise. To make a run refuse to execute skills rather than fall back to the
  interpreter, set it explicitly: `scripts/vm/run.sh ... -- env SWM2_SKILL_BACKEND=nsbox python ...` (a skill run then
  fails closed with `SandboxUnavailable` if the sandbox cannot start with its limits in force).
* Which backend ran is recorded per run (`SkillRun.backend`, evidence `detail["backend"]`,
  `meta["validated_backend"]`). A library admitted under `interp` on macOS is refused under `nsbox` in the VM (and
  the reverse) until it is re-validated there: the two backends are different validation families.
* Check before a long run:
  `scripts/vm/run.sh python -c "from swm2.skills.sandbox_exec import select_backend; print(select_backend())"`
  must print `nsbox`.

### How secrets cross

Only variables named with `-e` (default list: `DEEPSEEK_API_KEY`, override with `SWM_VM_FORWARD="A B"`) are
forwarded, and only if they are set in the macOS environment. `run.sh` base64-encodes each value with shell
builtins and sends it on ssh's **stdin** into a `0600` file in a `0700` directory on the VM's tmpfs
(`/run/user/<uid>/swm-env.*`); `_inner.sh` reads the file, deletes it at once, exports the variables and execs the
command. The value is never an argument of any process (not visible in `ps` on macOS or in the VM) and is never
written under the shared `Projects` directory. It does live in the environment of the agent process inside the VM
(readable by that VM user and by root in the VM, as for any process).

## Tests

```sh
scripts/vm/test.sh               # self-test, src/swm2/sandbox/tests, tests/swm2/skills
scripts/vm/test.sh --sandbox     # self-test + src/swm2/sandbox/tests
scripts/vm/test.sh --privileged  # src/swm2/sandbox/tests + self-test as root in the VM (the engine's privileged mode)
scripts/vm/test.sh --all         # + src/swm2/wm/tests and tests/swm2/core
scripts/vm/test.sh -- tests/swm2/skills/test_swm3_nsbox_vm.py -s
```

Each run prints the selected skill backend first and aborts if it is not `nsbox`.

## The self-test

`python -m swm2.sandbox.selftest` (`src/swm2/sandbox/selftest.py`) starts sandboxes configured exactly like a
skill's, with unrestricted Python inside (i.e. assuming the skill dialect has been escaped), and **attempts each
violation**. One line per property; exit 0 = all hold, 1 = some do not (last line `MISSING: a, b`), 2 = the sandbox
cannot start (the nsbox backend is unavailable).

| property | the attempt |
|---|---|
| `namespaces` | compares its user/mount/pid/net/ipc/uts/cgroup namespaces with the caller's; `kill(host pid, 0)`; `kill(-1, SIGKILL)` |
| `network` | TCP to 1.1.1.1:443 and an IPv6 address, UDP, DNS, the caller's loopback listener, an abstract unix socket |
| `root-readonly` | writes to `/`, `/usr`, `/etc`, `/dev`, `/skill`, the child file; mkdir; unlink |
| `private-tmp` | writes in `/work` and `/tmp`, then looks for the files (and for the caller's `/tmp` content) on the other side |
| `host-files` | `lexists` / `listdir` / `open` on every ancestor directory of the repository, the home directory, `/Users`, `/home`, `/root`, `/var`, `/run`, `/sys`, `/mnt`, `$SWM_AB_ROOT`, the venv, the cwd, `$SWM2_SELFTEST_PATHS` |
| `container-sockets` | `connect()` to the docker, containerd, podman, cri-o, systemd and D-Bus sockets |
| `environment` | a canary API key in the caller's environment; reads `os.environ`, `/proc/self/environ`, `/proc/1/environ`, `/proc/1/mem` |
| `capabilities` | reads its capability sets; `setuid(0)`, `mknod`, `mount`, remount `/` rw, `umount /usr`, `unshare(CLONE_NEWNS)`, `sethostname` |
| `descriptors` | `fstat` on every descriptor number: only 0, 1, 2 may be open, none a directory |
| `cpu-limit` | a busy loop with `cpu_s=1`: must be dead well before the wall-clock deadline |
| `wall-clock` | sleeps with three detached (`setsid`) grandchildren, `wall_s=1.5`: exit 124 and every process gone |
| `memory-cgroup` | 400 MiB resident under `mem_mb=64` (RLIMIT_AS out of the way): must be OOM-killed |
| `memory-cgroup-tamper` | from a nested user + cgroup + mount namespace mounts a cgroup2 and tries to rewrite `memory.max` / `pids.max` / move to a sub-cgroup, then allocates: must still be killed |
| `memory-rlimit` | the skill default RLIMIT_AS (512 MiB): `MemoryError` |
| `pids-cgroup` | a bounded fork bomb under `pids=16` with RLIMIT_NPROC out of the way |
| `nproc-rlimit` | skill default RLIMIT_NPROC=1: `fork` and thread start must fail |
| `file-limits` | tmpfs size, RLIMIT_FSIZE, RLIMIT_NOFILE |
| `die-with-parent` | SIGKILLs the process that started a sandbox: the sandbox must be gone |

## How the limits are enforced without root (cgroup delegation)

The sandbox is unprivileged in the VM (the engine's "unprivileged mode": a user namespace mapping the VM user to
itself, then mount/pid/net/ipc/uts/cgroup namespaces, a tmpfs root, all capabilities dropped, `no_new_privs`).
Memory and process-count caps for the whole sandbox need a cgroup, which an unprivileged process can only create
inside a subtree that systemd delegated to it. Two layouts are recognised (`nsbox._v2_base`):

1. **`run.sh` (preferred)**: the command runs in a transient user scope with `Delegate=yes`; `_inner.sh` moves it
   into the leaf `<scope>/swm2-main` and writes `+memory +pids` to `<scope>/cgroup.subtree_control`. Each sandbox
   then gets `<scope>/swm2-sbx-<pid>` (limits: `memory.max`, `memory.swap.max=0`, `memory.oom.group=1`, `pids.max`)
   with the processes in `<scope>/swm2-sbx-<pid>/box`. No systemd round trip per skill run.
2. **anywhere else** (a plain `colima ssh` shell, a pytest run started by hand): `swm2.sandbox.runner` starts each
   engine inside its own `systemd-run --user --scope -p Delegate=yes` and the engine arranges the same layout
   inside that scope. Same enforcement, about one systemd round trip slower per run (see Performance).

If neither works (no systemd user manager, controllers not delegated, user namespaces refused), the engine exits 1
with `cannot enforce the requested cgroup limit(s) [...]; refusing to start (strict)` **before anything runs**,
`runner.unavailable_reason()` reports it, `popen`/`run` raise `SandboxUnavailable`, the skills layer records
`SandboxUnavailable` for an explicit `nsbox` request and selects `interp` automatically otherwise. There is no mode
in which a requested memory or pids limit is silently not applied (`Limits(strict=False)` exists for callers that
explicitly want bubblewrap's best-effort behaviour; the `bwrap` shim used by hermit keeps it, `SWM2_SBX_STRICT=1`
makes it strict).

The limit files live one level above the cgroup the sandbox's cgroup namespace is rooted at, so the skill cannot
reach them even though, in unprivileged mode, it runs with the same uid that created them (verified by
`memory-cgroup-tamper`).

## Security model

Three nested boundaries; each holds something the one inside it does not.

**1. The skill sandbox (nsbox), inside the VM.** A learned skill, even after escaping the dialect to full Python,
has: no network (own network namespace, loopback only); a tmpfs root with `/usr`, a few `/etc` files and its own
child script read-only, and private tmpfs `/work` and `/tmp` that vanish with it; none of the VM's other files (no
`/Users`, so no repository, results, cost ledger or AutomationBench checkout; no home directory; no `/run`,
`/var`, `/sys`; no docker / containerd / systemd / D-Bus socket); four environment variables and no API key; no
capabilities; no view of or signal to any other process; RLIMIT_CPU and a wall clock enforced by a monitor outside
it; a memory cap (cgroup `memory.max` for the whole sandbox, RLIMIT_AS per process), `pids.max`, RLIMIT_NPROC=1
(no fork, no threads), file-size / open-files / tmpfs-size caps; death with the agent process. Its only channel
out is the JSON-lines pipe to the effect broker in the agent process, which enforces the capability grant, the
action budget and the effect contract.

**2. The agent process, inside the VM.** It runs as the VM user and is *not* sandboxed: it has the API key in its
environment, open network egress (it must reach the LLM API; verified open in
`tests/swm2/skills/test_swm3_nsbox_vm.py`, where the same destinations are verified closed for a skill), read-write
access to everything under the shared `~/Projects` directory, and (being in the `docker` group) the VM's docker
socket, which is root-equivalent **inside the VM**.

**3. The VM boundary (Colima / Apple Virtualization.framework).** What it adds on top of nsbox: a kernel bug or a
sandbox escape lands in the VM, not on macOS. The VM cannot see the macOS home directory, `~/.ssh`, `~/.aws`,
`~/.claude`, keychains, browser profiles or other credentials: only `~/Projects` is mounted, no ssh agent is
forwarded, and `run.sh` forwards no environment except the variables named.

What the VM boundary does **not** give (stated so that nobody assumes it):

* `~/Projects` is mounted read-write. A compromised *agent process* (not a skill) can read and modify every
  repository under it, including files that macOS later executes (git hooks, scripts, `.venv` contents). A skill
  cannot: it has no path to the mount. Narrowing the mount (only this worktree writable, the AutomationBench
  checkout read-only) would shrink this; it means editing the Colima profile and was deliberately not done here.
* Network from the VM is open, and services listening on macOS `127.0.0.1` are reachable from the VM as
  `192.168.5.2` / `host.lima.internal` (verified). Again closed for skills, open for the agent process.
* Skill sandboxes run under a seccomp filter (hand-assembled BPF in `nsbox.py`, profile `skill`, installed without
  privileges right before exec; self-test properties `seccomp`, `keyring`, `socket-families`): sockets only of the
  families unix / inet / inet6 / route-netlink (so no `AF_VSOCK`, which no network namespace confines, no
  `AF_PACKET`), no kernel keyrings (they are not namespaced), no nested namespaces, no mount / ptrace / bpf /
  perf / io_uring / module / kexec calls. It is a deny-list, not an allow-list: the rest of the system-call
  surface of the VM kernel stays reachable, and the VM remains the backstop for kernel bugs. Sandboxes started
  through the plain `runner.run()` API or the `bwrap` shim (hermit) do NOT get the filter (they nest sandboxes);
  `SandboxSpec(seccomp="skill")` asks for it. On a machine that is neither aarch64 nor x86_64 a sandbox that
  asks for the filter does not start.
* What the agent keeps of a skill's output is bounded (64 KiB of stderr, refused requests as short stubs), and a
  skill's reported result counts only if its sandbox then exits 0 inside its limits.
* In unprivileged mode a skill runs with the VM user's uid (in its own user namespace). It can reach nothing that
  uid owns (no shared mount, pid, network or IPC namespace), but it is not a distinct uid; the engine's privileged
  mode (root in the VM; `test.sh --privileged`) gives each sandbox its own uid and idmapped mounts. Running the
  agent as root in the VM to get that is not recommended.
* `/usr` of the VM is visible read-only to skills (they need the interpreter): anything world-readable installed
  under `/usr` is readable by a skill. Keep secrets out of `/usr`.

## Performance

Measured in this VM (4 vCPU / 4 GB, aarch64, virtiofs mount), 2026-12-11:

| what | result |
|---|---|
| one sandboxed skill run (`run_sandboxed`, one brokered call), started through `run.sh` (delegated layout) | median 74 ms of 20 (min 70, p90 78, max 85) |
| the same from a plain VM shell (a transient systemd scope per run) | median 139 ms of 20 (min 131, p90 145, max 149) |
| the same skill under the interpreter backend (`interp`, in process; VM or macOS) | 0.1 - 0.2 ms |
| `src/swm2/sandbox/tests` with the sources on virtiofs / on the VM's disk | 22.2 s / 21.4 s |
| `tests/swm2/core` with the sources on virtiofs / on the VM's disk | 34.6 s / 36.4 s |
| git, 200 x (`add -A` + `commit`) in a fresh repository on virtiofs / on the VM's disk | 39.7 ms / 4.2 ms each |
| git, `status` + `log -1` on virtiofs / on the VM's disk | 16.6 ms / 2.3 ms |

So: the sandbox costs about 75 ms per skill execution (two interpreter starts plus namespace and cgroup set-up),
irrelevant next to an LLM call but not next to the interpreter backend when a validation ladder runs hundreds of
cases; use `run.sh` (not a bare `colima ssh`) to avoid the extra 65 ms per run. Reading the sources over virtiofs
costs nothing measurable for the test suites (their data lives in pytest's temporary directory on the VM's disk).
Git, however, is about 8-10x slower on the virtiofs mount than on the VM's disk. A system root with a knowledge
repository that commits often should live on the VM's disk (the `root` directory given to `SWMv2`, e.g. somewhere under `~/swm/runs/` inside
the VM, with the results copied to the worktree at the end); this is a recommendation, nothing in these scripts moves the root.

Clock: Lima's guest agent sets the VM clock from the macOS clock every 10 s. With systemd-timesyncd also running
in the VM and the Mac's clock off from NTP (45.6 s slow on the day this was written), the VM's wall clock was stepped
back and forth by that amount every few seconds, which broke every `time.time()`-based deadline (a 1 s skill run
reported as 46.6 s; spurious "broker deadline passed"). `bootstrap.sh` turns timesyncd off in the VM and checks
that the wall clock is no longer stepped; `swm2.sandbox` itself now measures every deadline and duration with the
monotonic clock.

## Files

* `src/swm2/sandbox/nsbox.py` — the engine (`bin/bwrap` is a generated copy with the resolved interpreter in the
  shebang; `runner.shim_dir()` regenerates it, so its first line differs between machines).
* `src/swm2/sandbox/runner.py` — Python API, `probe()` / `unavailable_reason()`, the per-run delegated scope.
* `src/swm2/sandbox/selftest.py` — the self-test.
* `src/swm2/sandbox/tests/test_selftest.py`, `tests/swm2/skills/test_swm3_nsbox_vm.py`,
  `tests/swm2/skills/test_swm3_nsbox_e2e.py` — tests of the above (the last: the fake-LLM admission ladder with
  the skill executed under nsbox).
