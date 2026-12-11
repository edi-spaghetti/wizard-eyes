"""``python -m wizard_eyes.agent --planner <url> [--vm PATTERN ...]``"""
import argparse
import logging
import os
import socket
import sys

from . import Agent, Planner, planner_of, token_target


def main(argv=None):
    p = argparse.ArgumentParser(
        prog='python -m wizard_eyes.agent',
        description="The host agent: runs the planner's VM and bot jobs on "
                    'this PC.')
    p.add_argument('--planner', default='http://127.0.0.1:8765',
                   help="the planner's address")
    p.add_argument('--host', default=socket.gethostname().lower(),
                   help='the name this PC has in the planner')
    p.add_argument('--vm', action='append', default=[],
                   help='a VM (or pattern, e.g. wizard-eyes-vm*) this agent '
                        'may touch; repeat for several. Default: any')
    p.add_argument('--slots', type=int, default=2,
                   help='jobs at once (one per VM in any case)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s %(message)s')
    token = os.environ.get('WIZARD_EYES_AGENT_TOKEN')
    # (started with the planner at logon: wait for it, its id picks the token)
    import time
    end = time.time() + 300
    planner = planner_of(args.planner)
    while planner is None and not token and time.time() < end:
        time.sleep(5)
        planner = planner_of(args.planner)
    if not token:
        from .. import wincred
        # this planner's own, else the old one per PC
        token = (planner and wincred.read(token_target(args.host, planner))) \
            or wincred.read(token_target(args.host))
    if not token:
        sys.exit(f'No agent token: make one with python -m '
                 f'wizard_eyes.planner add-agent {args.host} --store --db '
                 f"<the planner's database> (kept as "
                 f'{token_target(args.host, planner)})')
    agent = Agent(Planner(args.planner, token), args.host, args.vm,
                  args.slots, vpn_every=60)
    try:
        agent.run()
    except KeyboardInterrupt:
        agent.stop()


if __name__ == '__main__':
    main()
