"""The farm's central planner: one service that knows every host, VM, role
and bot, and (later) provisions VMs and starts bots through host agents.

Design: the "Botfarm planner: design" doc (see botfarm/README.md). This is
build step 2, **watch only**: it

* serves the bot protocol and everything the coordination service did
  (heartbeat, status, steps, commands, shared values, meetings) at the same
  addresses, so bots and the herb planner talk to it unchanged
  (:mod:`.store`, :mod:`.app`)
* imports the farms' ``farm.json`` (roles, groups, VMs) into its SQLite
  state (:mod:`.farms`)
* watches VirtualBox, the game status page and the bots' heartbeats, and
  records VM states, placements, account locks, blackouts and events
  (:mod:`.watch`)
* answers the API under ``/api`` (read-only except blackouts)

The old scripts (bot-control, watchdog) still act; the planner only looks.

Runs on the latest Python with FastAPI, in its own venv (not the bots'
3.9 one)::

    python -m wizard_eyes.planner serve --farm <farm folder> --port 18765
"""
