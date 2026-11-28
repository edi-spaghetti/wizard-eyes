Running the farm day to day
===========================

The desktop icon
----------------

``install.ps1`` (the ``services`` step) puts the farm's icon on the desktop. It runs
``start-farm.ps1``, which gets everything going from any state:

1. the farm's services (``farm.json`` ``"services"``), if they're down
2. opens the farm's page, where the bots' progress shows
3. starts each bot that isn't working (its VM too, if it's off); leaves alone bots that are
   working, at a meeting, logging in or waiting for a game update

Safe to click again at any time. Log: ``<engine>\logs\start-farm.log``.
``start-farm.ps1 -Look`` says what it would do.

One bot: bot-control.ps1
------------------------

.. code-block:: powershell

   botfarm\bot-control.ps1 -Role ROLE -Action start|restart|stop|status [-Farm <folder>] [-Log <file>] [-Shot <file.png>]

- ``start``: from any state: starts the VM if it's off, waits for Windows, connects the VPN
  (roles with ``"vpn"``), writes the role's command into the VM and starts its scheduled task.
  The bot opens the launcher, logs in and gets going.
- ``restart``: stops and starts the bot (e.g. after ``deploy-vm.ps1``).
- ``stop``: stops the bot; the watchdog then leaves it alone.
- ``status``: changes nothing; one line of JSON: VM on, bot running, its log's age and last
  lines, the VPN. ``-Shot`` also saves a screenshot.

The farm's page uses the same script for its buttons, and its **watchdog** for restarting
bots that are stuck.

Rests
-----

Bots take ``--sleep 23:00-07:00`` (every night, start and end moved by up to
``--rest-jitter`` minutes, default 45) and ``--breaks 50-130:3-15`` (a 3–15 minute break
every 50–130 minutes) in their ``farm.json`` ``args``. The heartbeat says when a bot rests, so
the watchdog leaves it alone.

What a bot tells the farm
-------------------------

Every bot a farm starts talks to the farm's coordination service (later: the planner)
through ``wizard_eyes.planner_client``, with no code of its own:

- **heartbeat** every 30 s: script, uptime, the latest log line, rests, progress, the VM's name
- **status** when it changes: one of ``starting``, ``logging_in``, ``working``, ``resting``,
  ``waiting``, ``paused``, ``stopping``, ``stuck``, ``failed``, ``banned``, with a one-line
  reason and the farm's own numbers. The engine sets most of them; a bot adds ``waiting`` and
  ``stuck`` with ``self.report('waiting', 'on the mixer', herbs=28)``.
- **step**: ``self.step('bank: withdraw herbs', 3, 28)``, as often as you like
- **commands** back to the bot: ``stop``, ``pause``, ``resume``, ``rest_now`` (``minutes``);
  anything else goes to the bot's ``on_command(name, args)``. Queue one with
  ``POST /commands/ROLE`` ``{"name": "pause"}``; one not picked up within 10 minutes is dropped.

``GET /bots`` shows each bot's ``state``, ``step`` and ``heartbeat``. To check the protocol
from a VM without the game: the VMTest farm's ``check`` role (``bots\vmtest\planner_check.py``).

Through the planner (work in progress)
--------------------------------------

The planner (``wizard_eyes.planner``) can also do these things itself, as **jobs** run by the
host agent (``wizard_eyes.agent``) on the PC with the VMs. One-time token, then the agent:

.. code-block:: powershell

   $env:PYTHONPATH = "$PWD\python"
   planner-venv\Scripts\python.exe -m wizard_eyes.planner add-agent motherbear --store
   planner-venv\Scripts\python.exe -m wizard_eyes.agent --planner http://127.0.0.1:18765 --vm wizard-eyes-vm5

Then ask the planner (``/api/docs`` lists every call):

- ``POST /api/vms`` ``{"name": "wizard-eyes-vm6"}``: a new VM, cloned from the farm's template
- ``POST /api/vms/VM/start`` or ``/stop`` (bots, client and launcher closed before Windows shuts down)
- ``POST /api/roles/ROLE/start`` ``{"vm": "wizard-eyes-vm6"}``: the bot on that VM (its
  account is locked to that VM first: never one account in two places); ``/stop``, ``/restart``
- ``POST /api/roles/ROLE/vpn/up`` or ``/down``

``GET /api/jobs/ID`` shows a job's output as it runs; ``POST /api/jobs/ID/cancel`` stops it.
The agent's ``--vm`` keeps it to the VMs named (an agent from a work branch gets test VMs only).

New code
--------

Commit, then:

.. code-block:: powershell

   botfarm\vm\deploy-vm.ps1 [-Name <vm>]      # every running VM of the farm without -Name
   botfarm\bot-control.ps1 -Role ROLE -Action restart

Services after a change
-----------------------

``botfarm\install.ps1 -Restart`` re-registers changed service tasks and restarts them.
