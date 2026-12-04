"""A host's room for more VMs (planner.capacity.room) and the meter's
measurements (no Windows API, no VirtualBox: faked)."""
import sys
import unittest

from wizard_eyes.planner import capacity


def host(**load):
    info = {'cpus': 20, 'memory_gb': 32.0, 'memory_free_gb': 20.0,
            'disk_free_gb': 100.0}
    info['load'] = {'cpu_pct': 30.0, 'vm_cpu_pct': 20.0,
                    'vms': [{'name': 'a', 'cpus': 4, 'memory_mb': 4096,
                             'disk_gb': 10.0},
                            {'name': 'b', 'cpus': 4, 'memory_mb': 4096,
                             'disk_gb': 10.0}], **load}
    return info


class TestRoom(unittest.TestCase):
    def test_what_runs_out_first(self):
        r = capacity.room(host())
        # memory: (20 - 3) / (4 + 0.4) = 3; CPU: (85 - 30) / 10 = 5;
        # disk: (100 - 20) / 10 = 8
        self.assertEqual(r['by'], {'memory': 3, 'cpu': 5, 'disk': 8})
        self.assertEqual((r['more'], r['limit']), (3, 'memory'))
        self.assertEqual(r['per_vm'], {'memory_gb': 4.4, 'cpu_pct': 10.0,
                                       'disk_gb': 10.0})
        self.assertEqual((r['running'], r['vm_memory_gb'], r['vm_cpus']),
                         (2, 8.0, 8))

    def test_cpu_bound(self):
        r = capacity.room(host(cpu_pct=80.0))
        self.assertEqual((r['more'], r['limit']), (0, 'cpu'))

    def test_never_below_none(self):
        info = host()
        info['memory_free_gb'] = 1.0
        r = capacity.room(info)
        self.assertEqual((r['by']['memory'], r['more']), (0, 0))

    def test_the_vms_drive(self):
        r = capacity.room(host(disk_free_gb=40.0, disk_gb=500.0))
        self.assertEqual((r['by']['disk'], r['disk_gb']), (2, 500.0))

    def test_no_vm_running_defaults(self):
        r = capacity.room(host(vms=[], vm_cpu_pct=0.0))
        self.assertEqual(r['per_vm'], capacity.DEFAULT_VM)
        self.assertFalse(any(r['measured'].values()))
        self.assertEqual(r['by']['cpu'], 5)     # (85 - 30) / 10

    def test_cpu_not_measured_yet(self):
        info = host()
        del info['load']['cpu_pct'], info['load']['vm_cpu_pct']
        r = capacity.room(info)
        self.assertNotIn('cpu', r['by'])
        self.assertEqual(r['limit'], 'memory')

    def test_no_load(self):
        self.assertIsNone(capacity.room({'cpus': 4}))
        self.assertIsNone(capacity.room(None))
        self.assertIsNone(capacity.room(host(vms=None)))


class FakeWin:
    def __init__(self):
        self.sys = (0, 0)
        self.vm = {1: 0, 2: 0, 3: 0}
        # 2 starts 3 (the VM's own, in its log): vm1's time; 1 is another
        # VM's the log didn't name
        self.parents = {1: 50, 2: 60, 3: 2}

    def system(self):
        return self.sys

    def pids(self, names):
        return dict(self.parents)

    def cpu(self, pid):
        return self.vm[pid]


class FakeVbox:
    def __init__(self, folder='C:\\\\nowhere\\\\vm1'):
        self.folder = folder

    def running(self):
        return ['wizard-eyes-vm1']

    def _run(self, *args):
        return ('cpus=4\nmemory=4096\n'
                f'CfgFile="{self.folder}\\\\vm1.vbox"\n')


class TestOwners(unittest.TestCase):
    def test_the_stubs_and_children_of_a_logged_process(self):
        parents = {10: 1, 11: 10, 12: 11, 20: 1, 21: 20, 22: 21, 30: 1}
        self.assertEqual(capacity._owners(parents, {12: 'a', 22: 'b'}),
                         {10: 'a', 11: 'a', 12: 'a',
                          20: 'b', 21: 'b', 22: 'b'})

    def test_log_pid(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'Logs').mkdir()
            (Path(d) / 'Logs' / 'VBox.log').write_text(
                '00:00:00.4 VirtualBox VM 7.2\n00:00:00.467338 Process ID: '
                '9860\n00:00:23.4 VMMDev: Guest Log: 15:22 main     '
                'Process ID: 959\n')
            self.assertEqual(capacity._log_pid(d), 9860)
            self.assertIsNone(capacity._log_pid(d + 'x'))
            self.assertIsNone(capacity._log_pid(None))


@unittest.skipUnless(sys.platform == 'win32', 'measures on Windows only')
class TestMeter(unittest.TestCase):
    def test_cpu_over_time(self):
        import tempfile
        from pathlib import Path
        d = tempfile.mkdtemp()
        (Path(d) / 'Logs').mkdir()
        (Path(d) / 'Logs' / 'VBox.log').write_text(
            '00:00:00.515328 Process ID: 3\n')
        m = capacity.Meter(FakeVbox(d.replace('\\', '\\\\')))
        m.win = FakeWin()
        first = m.measure()
        self.assertNotIn('cpu_pct', first)
        self.assertEqual(first['vms'], [{'name': 'wizard-eyes-vm1', 'cpus': 4,
                                         'memory_mb': 4096, 'disk_gb': 0}])
        self.assertIs(m.measure(), first)       # (not again so soon)
        # 1000 ticks over all CPUs, 600 idle: 40 % busy; the VM processes
        # 100 + 50 + 30, vm1's (2 and 3) 80
        m.win.sys, m.win.vm = (600, 1000), {1: 100, 2: 50, 3: 30}
        m.at = 0
        second = m.measure()
        self.assertAlmostEqual(second['cpu_pct'], 40.0)
        self.assertAlmostEqual(second['vm_cpu_pct'], 18.0)
        self.assertAlmostEqual(second['vms'][0]['cpu_pct'], 8.0)
        r = capacity.room({'load': second, 'memory_gb': 32.0})
        self.assertEqual(r['vms'], [{'name': 'wizard-eyes-vm1', 'cpus': 4,
                                     'cpu_pct': 8.0, 'memory_gb': 4.0,
                                     'disk_gb': 0.0}])
        # then smoothed: 40 -> 0 % busy moves it part of the way
        m.win.sys = (1600, 2000)
        m.at = 0
        self.assertAlmostEqual(m.measure()['cpu_pct'],
                               round(40 * (1 - capacity.SMOOTH), 1))


if __name__ == '__main__':
    unittest.main()
