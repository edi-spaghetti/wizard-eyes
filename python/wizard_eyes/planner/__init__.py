"""The farm's central planner: one service that knows every host, VM, role
and bot, and provisions VMs and starts bots through host agents.

Design: the "Botfarm planner: design" doc (see botfarm/README.md). Build
steps 2 and 3 so far: it

* serves the bot protocol and everything the coordination service did
  (heartbeat, status, steps, commands, shared values, meetings) at the same
  addresses, so bots and the herb planner talk to it unchanged
  (:mod:`.store`, :mod:`.app`)
* imports the farms' ``farm.json`` (roles, groups, VMs) into its SQLite
  state (:mod:`.farms`)
* watches VirtualBox, the game status page and the bots' heartbeats, and
  records VM states, placements, account locks, blackouts and events
  (:mod:`.watch`)
* answers the API under ``/api``
* serves the farm's setup page at ``/setup`` (credentials, setup steps with
  their progress; :mod:`.setup`): the planner is the first thing started,
  everything else follows from there (``botfarm\\planner.ps1``)
* build step 3: queues **jobs** (new VM, VM start / stop, bot start / stop
  on a chosen VM, VPN up / down) that host agents (:mod:`wizard_eyes.agent`)
  run with today's PowerShell scripts (:mod:`.jobs`)

The watchdog still does the restarting; the planner acts only when asked.

Runs on the latest Python with FastAPI, in its own venv (not the bots'
3.9 one)::

    python -m wizard_eyes.planner serve --farm <farm folder> --port 18765
"""
