"""Planner jobs (wizard_eyes.planner.jobs) and the host agent
(wizard_eyes.agent). Needs the planner's venv; skipped in the bots' 3.9
one."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib import request as urlrequest

try:
    import fastapi  # noqa: F401
except ImportError:
    raise unittest.SkipTest('no FastAPI here (the planner has its own venv)')

from wizard_eyes import agent as agent_mod
from wizard_eyes.agent import Agent, JobError, Planner
from wizard_eyes.planner import code as code_mod
from wizard_eyes.planner import farms
from wizard_eyes.planner.jobs import Jobs, Refused
from wizard_eyes.planner.store import PlannerStore

from .test_planner import Clock, Served, write_farm


def git(repo: Path, *args) -> str:
    return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t',
                           '-c', 'user.email=t@t', *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def herb_planner(root: Path, clock=None, code=None):
    """A planner with the Herbs farm, its folder a git repo (2 commits,
    the first tagged v0.1.0)."""
    store = PlannerStore(clock=clock or Clock())
    folder = write_farm(root / 'herbs')
    raw = json.loads((folder / 'farm.json').read_text())
    raw['template'] = 'tpl'
    if code:
        raw['code'] = code
    git(folder, 'init', '-q')
    (folder / 'bot.py').write_text('1')
    git(folder, 'add', 'bot.py')
    git(folder, 'commit', '-q', '-m', 'one')
    git(folder, 'tag', 'v0.1.0')
    (folder / 'farm.json').write_text(json.dumps(raw))
    git(folder, 'add', '-A')
    git(folder, 'commit', '-q', '-m', 'two')
    farms.import_farm(store, folder, engine=root)
    store.save_vm('vm1', host='pc', state='off')
    store.save_vm('vm2', host='pc', state='running')
    store.save_vm('tpl', host='pc', state='off', template=True)
    store.save_host('pc', 'agent', {'memory_free_gb': 9})
    return store, folder


class TestVpnLook(unittest.TestCase):
    def test_reported_with_its_age(self):
        from unittest import mock
        a = Agent(Planner('http://x', 't'), 'pc', ['vm*'], info=lambda: {})
        self.assertEqual(a.vpn_report(), {})
        done = subprocess.CompletedProcess([], 0, 'noise\n{"vm1":{"state":"none"}}\n', '')
        with mock.patch.object(agent_mod.subprocess, 'run', return_value=done) as run:
            a.look_at_vpns()
        self.assertEqual(run.call_args[0][0][-2:], ['-Vms', 'vm*'])
        r = a.vpn_report()['vpn']
        self.assertEqual(r['vms'], {'vm1': {'state': 'none'}})
        self.assertLess(r['age'], 5)
        # a failed look keeps the last one, getting older
        bad = subprocess.CompletedProcess([], 1, '', 'no VBoxManage')
        with mock.patch.object(agent_mod.subprocess, 'run', return_value=bad):
            with self.assertRaises(JobError):
                a.look_at_vpns()
        self.assertEqual(a.vpn_report()['vpn']['vms'], r['vms'])


class TestStoreJobs(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = PlannerStore(clock=self.clock)

    def test_one_job_per_vm_in_order(self):
        a = self.store.add_job('vm_start', {'vm': 'vm1'}, 'pc')
        b = self.store.add_job('bot_start', {'vm': 'vm1', 'role': 'x'}, 'pc')
        c = self.store.add_job('vm_start', {'vm': 'vm2'}, 'pc')
        self.store.add_job('vm_start', {'vm': 'vm3'}, 'other')
        got = self.store.take_jobs('pc', 5)
        self.assertEqual([j['id'] for j in got], [a['id'], c['id']])
        self.assertEqual(self.store.take_jobs('pc', 5), [])
        self.store.finish_job(a['id'], 'done')
        self.assertEqual([j['id'] for j in self.store.take_jobs('pc', 5)],
                         [b['id']])

    def test_slots(self):
        for vm in ('a', 'b', 'c'):
            self.store.add_job('vm_start', {'vm': vm}, 'pc')
        self.assertEqual(len(self.store.take_jobs('pc', 2)), 2)

    def test_lines_cancel_lost(self):
        j = self.store.add_job('vm_start', {'vm': 'vm1'}, 'pc')
        self.store.take_jobs('pc', 1)
        self.store.add_job_lines(j['id'], ['one', '', 'two'])
        self.assertEqual([x['text'] for x in self.store.job_lines(j['id'])],
                         ['one', 'two'])
        self.assertEqual(self.store.job(j['id'])['last'], 'two')
        self.assertEqual(self.store.cancel_job(j['id'])['state'],
                         'cancelling')
        # a failure while cancelling counts as cancelled
        self.assertEqual(self.store.finish_job(j['id'], 'failed')['state'],
                         'cancelled')
        k = self.store.add_job('vm_start', {'vm': 'vm1'}, 'pc')
        self.assertEqual(self.store.cancel_job(k['id'])['state'], 'cancelled')
        m = self.store.add_job('vm_start', {'vm': 'vm2'}, 'pc')
        self.store.take_jobs('pc', 1)
        (lost,) = self.store.lose_jobs('pc', [])
        self.assertEqual((lost['id'], lost['state']), (m['id'], 'lost'))
        # closed stays closed
        self.assertEqual(self.store.finish_job(m['id'], 'done')['state'],
                         'lost')

    def test_agent_tokens(self):
        t = self.store.new_agent_token('pc')
        self.assertEqual(self.store.agent_of(t), 'pc')
        self.assertIsNone(self.store.agent_of('nope'))
        self.assertNotIn(t, json.dumps(self.store._q(
            'select * from agent_tokens')))
        t2 = self.store.new_agent_token('pc')
        self.assertIsNone(self.store.agent_of(t))
        self.assertTrue(self.store.revoke_agent('pc'))
        self.assertIsNone(self.store.agent_of(t2))


class TestJobRules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        self.store, self.folder = herb_planner(Path(self.tmp.name),
                                               self.clock)
        self.jobs = Jobs(self.store)

    def test_clone(self):
        j = self.jobs.create_vm('vm6')
        self.assertEqual((j['kind'], j['host']), ('clone_vm', 'pc'))
        self.assertEqual(j['args'], {
            'vm': 'vm6', 'template': 'tpl',
            'farm': str(self.folder.resolve()),
            'engine_ref': code_mod.wanted(self.store.farms()[0])['engine'][
                'commit'],
            'farm_ref': git(self.folder, 'rev-parse', 'HEAD')})
        for bad in ({'name': 'vm1'}, {'name': 'x', 'template': 'vm1'},
                    {'name': 'bad name'}, {'name': 'x; rm'},
                    {'name': 'x', 'template': 'nope'}):
            with self.assertRaises(Refused):
                self.jobs.create_vm(bad['name'], bad.get('template'))
        self.store.finish_job(j['id'], 'done')
        self.jobs.finished(self.store.job(j['id']))
        self.assertEqual(self.store.vm('vm6')['host'], 'pc')

    def test_templates_are_never_started(self):
        for go in (lambda: self.jobs.power('tpl', 'start'),
                   lambda: self.jobs.provision_vm('tpl'),
                   lambda: self.jobs.bot('mixer', 'start', 'tpl')):
            with self.assertRaises(Refused):
                go()

    def test_no_agent(self):
        self.clock.t += 3600
        with self.assertRaises(Refused):
            self.jobs.build_template('tpl2')
        # (a VM's own host still gets the job: it waits for its agent)
        self.assertEqual(self.jobs.power('vm1', 'start')['host'], 'pc')

    def test_bot_start_takes_the_lock_and_places(self):
        j = self.jobs.bot('cleaner', 'start', 'vm1')
        self.assertEqual(j['args']['vm'], 'vm1')
        (lock,) = self.store.locks()
        self.assertEqual((lock['account'], lock['vm']), ('Afantii', 'vm1'))
        p = {p['role']: p['vm'] for p in self.store.placements()}
        self.assertEqual(p['cleaner'], 'vm1')
        # one bot per VM: never anywhere but its home
        with self.assertRaises(Refused):
            self.jobs.bot('cleaner', 'start', 'vm2')
        # a failed start lets go of it (the bot was never heard there)
        self.store.take_jobs('pc', 5)
        self.jobs.finished(self.store.finish_job(j['id'], 'failed'))
        self.assertEqual(self.store.locks(), [])

    def test_stop_releases_and_vm_stop_waits_for_bots(self):
        self.jobs.bot('mixer', 'start')
        self.store.beat('mixer', {'vm': 'x'})
        self.store.set_state('mixer', {'state': 'working'})
        with self.assertRaises(Refused):
            self.jobs.power('vm2', 'stop')
        self.assertEqual(self.jobs.power('vm2', 'stop', force=True)['kind'],
                         'vm_stop')
        s = self.jobs.bot('mixer', 'stop')
        self.assertEqual(s['args']['vm'], 'vm2')
        self.jobs.finished(self.store.finish_job(s['id'], 'done'))
        self.assertEqual(self.store.locks(), [])
        # a stopped bot doesn't hold its VM up
        self.assertEqual(self.store.bots()['mixer']['state']['state'],
                         'stopping')
        self.assertEqual(self.jobs.power('vm2', 'stop')['kind'], 'vm_stop')

    def test_running_elsewhere(self):
        self.store.place('mixer', 'vm2', observed=True)
        self.store.beat('mixer', {})
        self.store.set_state('mixer', {'state': 'working'})
        with self.assertRaises(Refused):
            self.jobs.bot('mixer', 'start', 'vm1')


class FakeAgent(Agent):
    """Runs a little Python script instead of PowerShell."""
    script = ("import sys, time\n"
              "print('step one', flush=True)\n"
              "print('RESULT {\"code\": {\"farm\": {\"commit\": \"c1\"}}}',"
              " flush=True)\n"
              "time.sleep(float(sys.argv[2]))\n"
              "print('FAILED it broke' if sys.argv[1] == 'fail' else 'OK',"
              " flush=True)\n"
              "sys.exit(1 if sys.argv[1] == 'fail' else 0)\n")

    def command(self, kind, args):
        super().command(kind, args)         # (its checks)
        how = args.get('vm', '')
        return [sys.executable, '-c', self.script,
                'fail' if how.endswith('fail') else 'ok',
                '5' if how.endswith('slow') else '0', 'x', 'y']


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.store, self.folder = herb_planner(root, clock=time.time)
        token = self.store.new_agent_token('pc')
        self.served = Served(self.store, token='page-token')
        self.addCleanup(self.served.stop)
        engine = root / 'engine'
        for s in ('vm/new-bot-vm.ps1', 'vm-control.ps1', 'bot-control.ps1'):
            (engine / 'botfarm' / s).parent.mkdir(parents=True, exist_ok=True)
            (engine / 'botfarm' / s).write_text('')
        self.agent = FakeAgent(Planner(self.served.url, token), 'pc',
                               vms=['vm*'], engine=engine,
                               info=lambda: {'memory_free_gb': 5})

    def api(self, method, path, body=None):
        req = urlrequest.Request(
            self.served.url + path, method=method,
            headers={'X-Token': 'page-token'},
            data=None if body is None else json.dumps(body).encode())
        with urlrequest.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def wait(self, job_id, states=('done', 'failed', 'cancelled'), t=10):
        end = time.time() + t
        while time.time() < end:
            self.agent.poll()
            job = self.api('GET', f'/api/jobs/{job_id}')
            if job['state'] in states:
                return job
            time.sleep(0.2)
        self.fail(f'job {job_id} still {job["state"]}')

    def test_clone_round_trip(self):
        j = self.api('POST', '/api/vms', {'name': 'vm6'})
        self.assertEqual(j['state'], 'queued')
        job = self.wait(j['id'])
        self.assertEqual(job['state'], 'done')
        self.assertEqual([x['text'] for x in job['lines']][1:],
                         ['step one', 'OK'])
        self.assertEqual(self.store.vm('vm6')['host'], 'pc')
        # (the RESULT line is the job's result, not output)
        self.assertEqual(job['result']['code'], {'farm': {'commit': 'c1'}})
        self.assertEqual(self.store.vm('vm6')['info']['code'],
                         {'farm': {'commit': 'c1'}})
        self.assertEqual(self.store.hosts()[0]['info']['agent']['vms'],
                         ['vm*'])

    def test_failure_and_bot_lock(self):
        self.store.save_vm('vm-fail', host='pc', state='running')
        raw = json.loads((self.folder / 'farm.json').read_text())
        raw['roles']['cleaner']['vm'] = 'vm-fail'
        (self.folder / 'farm.json').write_text(json.dumps(raw))
        farms.import_farm(self.store, self.folder)
        j = self.api('POST', '/api/roles/cleaner/start', {})
        self.assertEqual(self.store.locks()[0]['vm'], 'vm-fail')
        job = self.wait(j['id'])
        self.assertEqual(job['state'], 'failed')
        self.assertEqual(job['result']['error'], 'FAILED it broke')
        self.assertEqual(self.store.locks(), [])

    def test_cancel(self):
        self.store.save_vm('vm-slow', host='pc', state='off')
        j = self.api('POST', '/api/vms/vm-slow/start')
        self.wait(j['id'], states=('running',))
        self.api('POST', f"/api/jobs/{j['id']}/cancel")
        job = self.wait(j['id'])
        self.assertEqual(job['state'], 'cancelled')

    def test_vms_outside_the_agents_are_refused_by_it(self):
        self.store.save_vm('other', host='pc', state='off')
        j = self.api('POST', '/api/vms/other/start')
        job = self.wait(j['id'])
        self.assertEqual(job['state'], 'failed')
        self.assertIn("not one of this agent's VMs", job['result']['error'])

    def test_tokens(self):
        bad = Planner(self.served.url, 'wrong')
        with self.assertRaises(JobError):
            bad.post('/api/agent/poll', {})
        with self.assertRaises(urlrequest.HTTPError) as e:
            urlrequest.urlopen(self.served.url + '/api/jobs', timeout=5)
        self.assertEqual(e.exception.code, 403)
        e.exception.close()

    def test_lost_when_the_agent_forgets(self):
        self.store.save_vm('vm-slow', host='pc', state='off')
        j = self.api('POST', '/api/vms/vm-slow/start')
        self.wait(j['id'], states=('running',))
        fresh = FakeAgent(self.agent.planner, 'pc', vms=['vm*'],
                          engine=self.agent.engine, info=lambda: {})
        fresh.poll()
        self.assertEqual(self.api('GET', f"/api/jobs/{j['id']}")['state'],
                         'lost')
        self.agent.jobs[j['id']].cancel()


class TestCode(unittest.TestCase):
    """Which code a VM gets: a commit / tag / branch, resolved once."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def planner(self, code=None):
        self.store, self.folder = herb_planner(self.root, code=code)
        self.jobs = Jobs(self.store)
        self.farm = self.store.farms()[0]

    def test_refs_resolve_to_commits(self):
        self.planner()
        one = git(self.folder, 'rev-parse', 'v0.1.0')
        head = git(self.folder, 'rev-parse', 'HEAD')
        w = code_mod.wanted(self.farm, {'farm': 'v0.1.0'})
        self.assertEqual((w['farm']['commit'], w['farm']['version']),
                         (one, 'v0.1.0'))
        self.assertEqual(code_mod.wanted(self.farm)['farm']['commit'], head)
        self.assertEqual(code_mod.wanted(self.farm)['engine']['repo'],
                         Path(code_mod.get_root()).name)
        j = self.jobs.deploy('vm2', code={'farm': one[:7]})
        self.assertEqual(j['args']['farm_ref'], one)
        for bad in ('nope', '--upload-pack=x', 'a..b'):
            with self.assertRaises(Refused):
                self.jobs.deploy('vm1', code={'farm': bad})

    def test_pin_deploys_before_a_bot_starts(self):
        self.planner(code={'farm': 'v0.1.0'})
        one = git(self.folder, 'rev-parse', 'v0.1.0')
        start = self.jobs.bot('mixer', 'start')
        (deploy,) = [j for j in self.store.jobs() if j['kind'] == 'deploy_vm']
        self.assertEqual(deploy['args']['farm_ref'], one)
        self.assertEqual(start['args']['after'], deploy['id'])
        # the start waits for the deploy, on the same VM
        self.assertEqual([j['id'] for j in self.store.take_jobs('pc', 5)],
                         [deploy['id']])
        self.assertEqual(self.store.take_jobs('pc', 5), [])
        self.jobs.finished(self.store.finish_job(deploy['id'], 'done', {
            'code': code_mod.wanted(self.farm)}))
        self.assertEqual(
            self.store.vm('vm2')['info']['code']['farm']['commit'], one)
        self.assertEqual([j['id'] for j in self.jobs.take('pc', 5)],
                         [start['id']])
        # the VM has the pin now: the next start needs no deploy
        self.store.finish_job(start['id'], 'done')
        again = self.jobs.bot('mixer', 'restart')
        self.assertNotIn('after', again['args'])

    def test_a_failed_deploy_fails_the_start(self):
        self.planner(code={'farm': 'v0.1.0'})
        start = self.jobs.bot('mixer', 'start')
        deploy = self.store.job(start['args']['after'])
        self.store.take_jobs('pc', 5)
        self.jobs.finished(self.store.finish_job(deploy['id'], 'failed'))
        self.assertEqual(self.jobs.take('pc', 5), [])
        self.assertEqual(self.store.job(start['id'])['state'], 'failed')
        self.assertEqual(self.store.locks(), [])     # (undone)

    def test_heartbeat_reports_the_code(self):
        from wizard_eyes import heartbeat
        repo = self.root / 'bots'
        (repo / 'herbs').mkdir(parents=True)
        (repo / '.git').mkdir()
        (repo / 'code.local.json').write_text(json.dumps(
            {'repo': 'bots', 'commit': 'abc', 'short': 'abc',
             'version': 'v1.0.0', 'ref': 'v1.0.0', 'extra': 1}))
        self.assertEqual(heartbeat._code_in(repo / 'herbs')['version'],
                         'v1.0.0')
        self.assertNotIn('extra', heartbeat._code_in(repo / 'herbs'))
        self.assertIsNone(heartbeat._code_in(self.root))
        self.assertEqual(code_mod.label({'engine': {'short': 'abc'},
                                         'farm': {'version': 'v1'}}),
                         'engine abc · farm v1')


class TestCommands(unittest.TestCase):
    def test_every_kind_has_a_command(self):
        from wizard_eyes.planner.jobs import KINDS
        self.assertEqual(set(KINDS), set(agent_mod.COMMANDS))
        engine = Path(__file__).resolve().parents[2]
        a = Agent(Planner('http://x', 't'), 'pc', engine=engine)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'farm.json').write_text('{}')
            for kind, needs in KINDS.items():
                args = {k: d if k == 'farm' else 'wizard-eyes-vm5'
                        for k in needs}
                argv = a.command(kind, args)
                self.assertTrue(Path(argv[5]).is_file(), argv[5])
        with self.assertRaises(JobError):
            a.command('format_disk', {})


if __name__ == '__main__':
    unittest.main()
