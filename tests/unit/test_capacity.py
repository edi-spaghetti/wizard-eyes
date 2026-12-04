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
        self.vm = {1: 0, 2: 0}

    def system(self):
        return self.sys

    def pids(self, names):
        return list(self.vm)

    def cpu(self, pid):
        return self.vm[pid]


class FakeVbox:
    def running(self):
        return ['wizard-eyes-vm1']

    def _run(self, *args):
        return ('cpus=4\nmemory=4096\n'
                'CfgFile="C:\\\\nowhere\\\\vm1\\\\vm1.vbox"\n')


@unittest.skipUnless(sys.platform == 'win32', 'measures on Windows only')
class TestMeter(unittest.TestCase):
    def test_cpu_over_time(self):
        m = capacity.Meter(FakeVbox())
        m.win = FakeWin()
        first = m.measure()
        self.assertNotIn('cpu_pct', first)
        self.assertEqual(first['vms'], [{'name': 'wizard-eyes-vm1', 'cpus': 4,
                                         'memory_mb': 4096, 'disk_gb': 0}])
        self.assertIs(m.measure(), first)       # (not again so soon)
        # 1000 ticks over all CPUs, 600 idle: 40 % busy; the VMs 100 + 50
        m.win.sys, m.win.vm = (600, 1000), {1: 100, 2: 50}
        m.at = 0
        second = m.measure()
        self.assertAlmostEqual(second['cpu_pct'], 40.0)
        self.assertAlmostEqual(second['vm_cpu_pct'], 15.0)
        # then smoothed: 40 -> 0 % busy moves it part of the way
        m.win.sys = (1600, 2000)
        m.at = 0
        self.assertAlmostEqual(m.measure()['cpu_pct'],
                               round(40 * (1 - capacity.SMOOTH), 1))


if __name__ == '__main__':
    unittest.main()
