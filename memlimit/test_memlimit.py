"""Offline checks. No NPU allocation or CANN installation required."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

m = runpy.run_path(str(Path(__file__).with_name('memlimit')))
G = m['GIB']
M = m['MIB']
plan = m['plan']


class Tests(unittest.TestCase):
    def test_devices(self):
        self.assertEqual(m['devices']('4-6,5,7'), [4, 5, 6, 7])
        for bad in ('', '-1', '1,2,', '7-5', '1-2-3'):
            self.assertRaises(ValueError, m['devices'], bad)

    def test_target(self):
        for before in (91*G, 91*G+12345678, 75*G):
            n = plan(before, 64*G, None)
            self.assertEqual(n % (2*M), 0)
            self.assertTrue(64*G <= before-n < 64*G+6*M)

    def test_fixed(self):
        self.assertEqual(plan(91*G, None, 32*G), 32*G)
        self.assertEqual(plan(91*G, None, 3*M), 4*M)

    def test_impossible(self):
        self.assertRaises(ValueError, plan, 63*G, 64*G, None)
        self.assertRaises(ValueError, plan, 64*G, 64*G, None)
        self.assertRaises(ValueError, plan, 64*G, None, 64*G)

    def test_busy(self):
        check = m['check_idle']
        for info in ('', 'Process id:432', 'Device not found'):
            with patch.dict(check.__globals__, smi=lambda *a: info):
                self.assertRaises(RuntimeError, check, 6)

    def test_query(self):
        query = m['host_memory']
        smi = '| 6  | Ascend950DT  | OK | 0 / 0 |\n|   |  | NA  | 0   0 / 0   4794 / 98304  |'
        with patch.dict(query.__globals__, smi=lambda: smi):
            self.assertEqual(query(), {6: ((98304-4794)*M, 96*G)})


if __name__ == '__main__':
    unittest.main()
