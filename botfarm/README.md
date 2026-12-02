# Botfarm

Running several bots together on one PC, each in its own VirtualBox VM, with
services on the host (a noticeboard the bots report to, a page to watch and
control them), phone alerts and phone access. One level above a single bot
script: the engine runs a bot, the botfarm runs bots.

Everything here is generic. A **farm** is a folder in the bots' own repo
(e.g. `wizard-eyes-experiments/botfarm/herbitrage`) that says what to run:

| file | what | in git |
| --- | --- | --- |
| `farm.json` | roles (one bot each: VM, script, arguments), services, page, icon, checklists | yes |
| `farm.local.json` | this PC only: account names per role | no (`*.local.json` ignored) |
| an icon | for the desktop shortcut | yes |

**Step-by-step guide** (requirements, how long each part takes, troubleshooting): the Sphinx docs in
`docs/botfarm/`. Build them with `python -m pip install -r docs/requirements.txt` then
`python -m sphinx -b html docs docs/_build/html`.

## A new PC

In PowerShell (it asks for what only you can do: the GitHub key, accounts,
the Windows ISO, reboots, logins in the VMs, the Telegram token, Tailscale):

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/edi-spaghetti/wizard-eyes/main/botfarm/bootstrap.ps1))) `
    -FarmRepo git@github.com:OWNER/REPO.git -FarmFolder botfarm/FARM
```

Run `botfarm\setup.ps1` again at any time: done steps are skipped, `-Look`
says what's left.

## Scripts

| script | does |
| --- | --- |
| `bootstrap.ps1` | bare Windows PC: git, a GitHub SSH key, the engine + the farm's repo cloned, then `setup.ps1` (one-liner below) |
| `setup.ps1` | everything else, resumable, each step checks first: tools, engine setup, accounts, VMs built, by-hand checklists, hypervisor back on, services, Telegram, Tailscale phone page, bots started (`-Look` only reports, `-Skip 'vm:*'` leaves steps out) |
| `install.ps1` | default farm for this PC, services as scheduled tasks, desktop icon (`-Restart` restarts the services, `-Look` changes nothing) |
| `start-farm.ps1` | the desktop icon: services up, page open, bots that aren't working started |
| `bot-control.ps1` | start / restart / stop / status of one role, from any state (VM off, not logged in, stuck); the page's buttons and watchdog use it |
| `run-service.ps1` | a service's scheduled-task action |
| `vm/new-bot-vm.ps1` | build, clone (`-CloneFrom`) or refresh a bot VM: unattended Windows, no-updates lockdown, consent prompt off, unique machine name, a human user name of its own (new builds), repos, engine setup (`-Fixup` also does the prompt + name on a VM built before) |
| `vm/new-linux-vm.ps1` | a Linux bot VM (a bot's `vm_type` "linux" on the planner page; setup's `vm:` step runs it): Debian 13 + Xfce (X11), unattended (`vm/linux/debian-preseed.cfg`), then `vm/linux/guest-linux-setup.sh` (sudo without a password, auto-login, no screen lock, no automatic updates, the Bolt launcher from Flathub). `-Template` builds the Linux template (farm.json `"templates": {"linux": NAME}`, default `wizard-eyes-ltpl1`; generalized, powered off), `-CloneFrom` it makes a linked clone with its own machine name and person. VPN: `vm/linux/guest-linux-wireguard.sh` (wg-quick + an nftables lock, DNS through the tunnel only). Bot scripts don't run on Linux yet (the engine's window finding, screen grabs and input are Windows-only): Linux VMs are for hand play in Bolt |
| `vm/new-bot-vm.ps1 -Template` | a template to clone from: Windows, lockdown, VC++, WireGuard, Jagex Launcher (installer keys pressed from the host), no logins, then sysprep (`vm/guest-template.ps1`, `vm/guest-sysprep.ps1`); a clone of it gets its own computer name, Windows user and machine SID at first start from an answer-file CD |
| `secrets.ps1` | which secrets the farm needs in Credential Manager, whether each is there (never printed) |
| `vpn-config.ps1` | a VM's Proton VPN WireGuard config into Credential Manager (run it yourself) |
| `vm/deploy-vm.ps1` | committed code (HEAD) into the farm's running VMs |
| `vm/hypervisor.ps1` | Windows hypervisor off while VMs install, back on after (admin + reboot) |
| `vm/vm-mouse.ps1` | a VM window's mouse integration (off: the mouse over the window can't move the bot's) |
| `lib/BotFarm.psm1` | shared: farm settings, VirtualBox, guest control, CPU pinning |

Scripts take `-Farm <folder>`; without it they use `$env:WIZARD_EYES_FARM`
(services get it) and then this PC's default farm
(`%LOCALAPPDATA%\wizard-eyes\botfarm.json`, set by `install.ps1`).

## farm.json

```json
{
  "name": "Herbitrage",
  "state_dir": "data/planner",
  "page": "http://127.0.0.1:8766",
  "coordination": "http://127.0.0.1:8765",
  "icon": "herbitrage.ico",
  "deploy_paths": ["bots"],
  "vm_defaults": {"memory_mb": 6144, "cpus": 6, "disk_gb": 64, "width": 1920, "height": 1200},
  "roles": {
    "cleaner": {"vm": "wizard-eyes-vm1", "task": "WizardEyesHerbCleaner",
                "script": "bots\\herblore\\herb-cleaner.py",
                "args": ["--username", "{account:cleaner}", "--coordinator", "http://10.0.2.2:8765"]}
  },
  "services": [
    {"name": "coordination", "task": "WizardEyesCoordination", "module": "wizard_eyes.coordination",
     "args": ["serve", "--port", "8765"], "check": "http://127.0.0.1:8765/bots"}
  ],
  "checklist": {"all": ["..."], "cleaner": ["..."]}
}
```

- Strings may hold `{engine}`, `{farm}`, `{repo}`, `{control}` (path of
  `bot-control.ps1`) and `{account:ROLE}` (from `farm.local.json`).
- A role's bot runs in its VM as a scheduled task (`task`, made when missing)
  running `C:\wizard-eyes-provision\ROLE.cmd`, which `bot-control.ps1` writes
  from `script` + `args` at every start. Its log: `C:\wizard-eyes-provision\ROLE.log`.
- Rests: any bot takes `--sleep 23:00-07:00` (every night, start / end moved by up to
  `--rest-jitter` minutes, default 45) and `--breaks 50-130:3-15` (a 3-15 min break every
  50-130 min) in its `args` (see `wizard_eyes/rest.py`). The heartbeat says when it rests, so
  the watchdog leaves it alone. A login screen saying the account is banned stops the bot and
  the watchdog alerts (Telegram) instead of restarting it.
- VMs reach the host's 127.0.0.1 at `10.0.2.2`.
- Each new VM's Windows user has a human name of its own (`janet`, `gordon`, ...: made once per VM, kept in
  `%LOCALAPPDATA%\wizard-eyes\vm-users.json`, never repeated); a clone of a template gets its own at its
  first start (answer-file CD). The password is shared (Credential Manager `wizard-eyes/vm-user`). VMs from
  before 2026-11-27 keep `bot`.
- Admin work in a VM needs no one at it: guest control isn't elevated, so `Invoke-GuestElevated`
  (lib) starts it with RunAs on the VM's desktop. The UAC consent prompt is off in bot VMs
  (`ConsentPromptBehaviorAdmin=0`: set by the install's post-install command, the lockdown, or
  `Enable-GuestSilentAdmin`), so that is silent. Where a prompt still shows (VMs built before), the host
  presses Alt+Y through VirtualBox's virtual keyboard, which reaches the secure desktop.
- `vpn` (on a role, or for the whole farm; `false` on a role leaves it out):
  - `{"provider": "proton"}` (the only VPN since 2026-11-28; ExpressVPN was dropped): Proton VPN through WireGuard. Each VM has
    a WireGuard config of its own, made on account.protonvpn.com (Downloads > WireGuard configuration) and
    stored on the host with `vpn-config.ps1 -Vm <vm> -Path <file.conf>` (Credential Manager
    `wizard-eyes/vpn/<vm>`; run it in your own terminal). Before the bot starts, `bot-control.ps1` puts it
    into the VM (`vm/guest-wireguard.ps1`, elevated): a WireGuard tunnel service that starts with Windows
    and reconnects by itself, and a firewall lock: outbound traffic is blocked except through the tunnel,
    to the VPN server, to the host (10.0.2.2) and DHCP, so with the tunnel down the VM has no internet,
    never its real address. The config is kept in the VM for SYSTEM and administrators only. A bot never
    starts unless the tunnel is up, the lock is on and the exit address isn't the host's. WireGuard is in
    the template (`vm/guest-template.ps1`).
  `-Action status` adds `vpn` (state, exit address, `lock`).
- The ROLE.cmd also sets `WIZARD_EYES_ROLE` and `WIZARD_EYES_COORDINATOR`
  (`coordination` as the VM sees it): every engine `Application` then sends a
  heartbeat (`wizard_eyes.heartbeat`), so any script counts as working on the
  page and is watched, with no code of its own.
- The page (`page`) must answer `GET /control` and take
  `POST /control {"role", "action"}`; the coordination service is the
  engine's `wizard_eyes.coordination`. A farm with no page of its own runs the
  engine's (services entry `{"name": "page", "module": "wizard_eyes.botfarm.page",
  "args": ["--service", "http://127.0.0.1:8765", "--control", "{control}", "--watchdog"],
  "check": "http://127.0.0.1:8766/control", "after": "coordination"}`).
- `alerts` (`{"telegram": "wizard_eyes.botfarm.alerts", "credential": "..."}`,
  credential optional, default `wizard-eyes/telegram`) and `phone`
  (`{"port": 8767, "module": "wizard_eyes.botfarm.remote"}`): modules `setup.ps1`
  runs (`status`, `pair`, `test` / `host`, `key`) for those steps.

## Python: `wizard_eyes.botfarm`

For a farm's own page / services (the farm's code uses them; nothing in them
knows one farm's bots):

| module | what |
| --- | --- |
| `farm` | `Farm.load([folder])`: name, state folder, role -> VM, as `Get-Farm` finds it |
| `alerts` | Telegram, send only: `Telegram.for_farm`, `Alerts` (own thread, no repeats within 30 min), `Watch` (watchdog states + failed meetings -> texts); command `pair` / `test` / `status` |
| `remote` | the page from the phone through `tailscale serve`: key (hash only) + host name, login page and cookie named after the farm; command `host` / `key` / `off` / `status` |
| `live` | `Live(folder, farm.vms).picture(role)`: a VM's screen as a small JPEG, without touching the VM |
| `control` | `Control(script, folder, farm.roles)`: runs `bot-control.ps1` for the page's buttons, one job per role, `look` = `-Action status` |
| `watchdog` | `Watchdog(control, folder, roles, bots, inspect, meetings=, progress=, no_cure=)`: once a minute per wanted bot: heard from (report or heartbeat) and progress changing? else look, then wait / alert / restart (3 an hour, 8 a day). Progress default: the heartbeat's `progress` (`Application.progress`) |
| `page` | `FarmPage(name, roles, service, control, watchdog, live, html=, get=, post=)`: the farm page (`/`, `/control` with heartbeats + watchdog, `/live/ROLE`) plus the farm's routes; `python -m wizard_eyes.botfarm.page` runs it as it is (`page.html`) |

Commands: `python -m wizard_eyes.botfarm.alerts status [--farm DIR]`; state
(chat, remote settings) goes in the farm's `state_dir`.

## The planner: `wizard_eyes.planner` (in progress)

The farm's one central service (design: the "Botfarm planner: design" doc).
It **watches**, and runs **jobs** when asked through its API (build step 3);
the watchdog still does the restarting.

- Serves the coordination service's addresses unchanged (`/heartbeat`, `/state`,
  `/step`, `/commands`, `/bots`, `/shared`, `/meetings`), so it can take the
  coordination service's port; `--import-coordination STATE_JSON` takes over its
  state (shared values, meetings) once.
- Imports each `--farm` folder's farm.json at start: roles, accounts
  (farm.local.json), optional `groups`, rest windows (`--sleep`).
- Watches VirtualBox (VM state, template, computer name, Windows user), the bots
  (heard / silent, which VM a heartbeat comes from -> placement + account lock;
  the same account on two VMs is an `alarm` event) and Jagex's game status page
  (offline -> blackout).
- State: one SQLite file (default `<engine>\data\farm-planner\planner.sqlite`).
- API under `/api` (`/api/docs` lists it): `overview`, `roles`, `vms`, `hosts`,
  `locks`, `placements`, `events`, `blackouts` (POST / DELETE: by hand), `jobs`.
  A plain page at `/`.
- Jobs (`wizard_eyes.planner.jobs`), each run by the host's agent:
  `POST /api/vms {"name": vm}` (a clone of the farm's `template`, ~9 min; or
  `{"name": vm, "build_template": true}`), `POST /api/vms/VM/start|stop|provision|deploy`,
  `POST /api/roles/ROLE/start|restart|stop` (`{"vm": ...}`: on that VM; takes the
  account's lock first), `POST /api/roles/ROLE/vpn/up|down`. `GET /api/jobs/ID`
  has its output lines, `POST /api/jobs/ID/cancel` stops it. Refused (409) when a
  rule says no: a template is never started, an account is on one VM at a time, a
  VM isn't shut down under a bot still heard from, one job at a time per VM.

### Which code a VM runs (`wizard_eyes.planner.code`)

A VM gets a known commit of each repo, never just "the latest of a branch":
farm.json `"code": {"engine": REF, "farm": REF}` (commit, tag / semantic
version, or branch; default HEAD), or `-EngineRef` / `-FarmRef` on
`vm\deploy-vm.ps1` and `vm\new-bot-vm.ps1`, or `"code": {...}` in the
planner's `POST /api/vms` and `/api/vms/VM/deploy|provision`. Refs are resolved
to commits on the host; the VM keeps `code.local.json` in each repo, the
heartbeat reports what a bot runs, `GET /api/code` and the page show it. A bot
start on a VM without the farm's pin deploys it first.

### Host agent: `wizard_eyes.agent`

Runs on each PC with bot VMs, connects out to the planner (polls every 5 s, no
open port) and runs its jobs with the scripts here: `vm
ew-bot-vm.ps1`,
`vm-control.ps1` (VM start / shut down: bots, client and launcher closed
first), `vpn.ps1` (a role's VPN up / down / status), `bot-control.ps1 -Vm`
(one bot per VM: a start must name the role's own VM, and its bot's phase must
be `bot`). Output lines stream back as the
job's progress; the exit code says done or failed. `--vm PATTERN` limits the
VMs it may touch (give a work-branch agent test VMs only).

```
planner-venv\Scripts\python.exe -m wizard_eyes.planner add-agent motherbear --store   # token -> Credential Manager wizard-eyes/agent/motherbear
planner-venv\Scripts\python.exe -m wizard_eyes.agent --planner http://127.0.0.1:18765 --vm wizard-eyes-vm5
```

Its own venv on the newest Python (`botfarm\planner-venv.ps1`), then:

```
$env:PYTHONPATH = '<engine>\python'
planner-venv\Scripts\python.exe -m wizard_eyes.planner serve --farm <farm folder> --port 18765
```

## Rules learnt the hard way

- VMs start pinned to the fast cores (`Start-FarmVm`): unpinned they were ~6x slower.
- GUI bots run from scheduled tasks on the VM's logged-in desktop, never over guest control directly.
- Moving the mouse into a screen corner stops a bot (pyautogui fail-safe); a resized VM window breaks its bot.
- The same game account must never play in two places.
