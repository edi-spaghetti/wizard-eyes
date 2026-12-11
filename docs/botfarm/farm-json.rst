farm.json reference
===================

A farm is a folder in the bots' repo:

.. list-table::
   :header-rows: 1
   :widths: 25 55 20

   * - File
     - What
     - In git
   * - ``farm.json``
     - roles (one bot each: VM, script, arguments), services, page, icon, checklists
     - yes
   * - ``farm.local.json``
     - this PC only: account names per role
     - no (``*.local.json`` ignored)
   * - an icon
     - for the desktop shortcut
     - yes

Example
-------

.. code-block:: json

   {
     "name": "Herbitrage",
     "state_dir": "data/planner",
     "page": "http://127.0.0.1:8766",
     "coordination": "http://127.0.0.1:8765",
     "icon": "herbitrage.ico",
     "deploy_paths": ["bots"],
     "template": "wizard-eyes-tpl1",
     "vm_defaults": {"memory_mb": 4096, "cpus": 6, "disk_gb": 64, "width": 1920, "height": 1200},
     "vpn": {"provider": "proton"},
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

And ``farm.local.json``:

.. code-block:: json

   {"accounts": {"cleaner": "MyAccountName"}}

Keys
----

``name``, ``state_dir``
   The farm's name and its state folder (under the engine).
``page``, ``coordination``
   The farm's page and the coordination service the bots report to (on the host; VMs reach
   it at ``10.0.2.2``).
``template``
   The template VM to clone role VMs from (:doc:`vms`). Without it, VMs are built from the ISO.
``vm_defaults``
   Memory (MB), CPUs, disk (GB) and screen size of new VMs.
``vpn``
   ``{"provider": "proton"}`` for the whole farm, or on a role; ``"vpn": false`` on a role leaves
   it out (:doc:`vpn`).
``roles``
   One bot each: ``vm`` (its VirtualBox VM), ``task`` (its scheduled task in the VM),
   ``script`` (in the bots' repo) and ``args``. ``"diagnostic": true`` marks a role that only
   watches and reports (no game input, no login: no ``{account}`` / ``--username`` in its args):
   it may run in the bot's VM while a person plays there by hand, in any phase but retired /
   banned, takes no account lock and gets no input-lock cover; the group loop never starts it
   (start / stop it on the planner page). A plugin manifest's ``"diagnostic": true`` does the same.
``services``
   Host services, run as scheduled tasks by ``install.ps1``; ``check`` is a URL that answers
   when the service is up.
``alerts``, ``phone``
   Telegram alerts and the phone page (optional).
``deploy_paths``
   What ``deploy-vm.ps1`` copies of the bots' repo (default: all).
``code``
   Which code the farm's VMs get, per repo: ``{"engine": "v0.2.0", "farm": "3bf18f5"}``
   (``engine`` = this engine, ``farm`` = the repo the farm's folder is in; a commit, a tag such as
   a semantic version, or a branch). Without it: whatever this PC's checkout has (HEAD). Each
   ref is resolved to a commit when the code goes in (``deploy-vm.ps1``, ``new-bot-vm.ps1``, or
   ``-EngineRef`` / ``-FarmRef`` to override), the VM keeps what it got in each repo's
   ``code.local.json``, the bots' heartbeat reports what they run, and the planner shows both.
   The planner deploys the pin before it starts a bot on a VM that doesn't have it.
``checklist``
   Extra by-hand items: ``all`` for every role, or per role.

Placeholders in strings: ``{engine}``, ``{farm}``, ``{repo}``, ``{control}`` (the path of
``bot-control.ps1``), ``{account}`` (the role's own account) and ``{account:ROLE}`` (from
``farm.local.json``).

Roles are also a catalog. A role's optional ``requires`` (``{"members": true, "vm_types":
["windows"]}``) says what a bot needs to take it. A bot added on the planner page gets one with
``farm.local.json`` ``bots.<vm>.role`` (picked on the page); two bots may share a role. Such a bot
runs under its VM's name (task, log, heartbeat), ``{account:<its role>}`` is its own account and
``{account:<other role>}`` the account of the bot in its group with that role.

A bot's play hours are ``farm.local.json`` ``bots.<vm>.schedule``, edited on the planner page's
Schedule (a Gantt chart): blocks ``{"from": "07:00", "to": "12:30", "days": "daily" or [0-6],
"jitter": minutes}`` in the planner PC's local time; between them the bot rests. With none, a role's
``--sleep HH:MM-HH:MM`` gives the first one. See ``wizard_eyes.planner.schedule``.

The planner's group loop (``wizard_eyes.planner.loop``) keeps bots to their play hours and their
group's rules. It only watches (says what it would do) until a farm is switched to act on the
page (``farm.local.json`` ``"loop": {"act": true}``). A role with ``"loop": false`` (a test that
runs once) is left alone by it.

A role's bot runs in its VM as a scheduled task running ``C:\wizard-eyes-provision\ROLE.cmd``,
which ``bot-control.ps1`` writes from ``script`` and ``args`` at every start. Its log:
``C:\wizard-eyes-provision\ROLE.log``.
