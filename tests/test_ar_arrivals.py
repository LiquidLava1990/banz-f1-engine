import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ar_arrivals import windows


class ArrivalTest(unittest.TestCase):
    first = "BANZ_AR_US 0 0 0 1 3 8 12 1"
    second = "BANZ_AR_US 1 0 0 2 7 9 13 0"
    footer = 'BANZ_BENCH_JSON {"tp":2,"steps":1,"ar_calls":1,"ar_bar1_us":6}'

    def test_alignment(self):
        lines = [self.second, self.first, self.footer]
        for _, groups in windows(lines * 2, 1):
            self.assertEqual(groups[0, 0], [(1, 2, 4, 1, 1, 11, 0)])
            self.assertEqual(groups[0, 1], [(2, 5, 0, 2, 0, 11, 1)])

    def test_timeline(self):
        # The last arrival and last completion can change ranks across slots.
        lines = [self.first, self.second, "BANZ_AR_US 0 0 1 14 18 20 24 0",
                 "BANZ_AR_US 1 0 1 15 16 19 22 1",
                 'BANZ_BENCH_JSON {"tp":2,"steps":1,"ar_calls":2,"ar_bar1_us":4}']
        for _, _, slots in windows(lines * 2, 2, timeline=True):
            self.assertEqual(slots[0], [(7, 6, 4)])
            self.assertEqual(slots[1], [(5, 6, 2)])
            self.assertEqual(sum(sum(slot[0][:2]) for slot in slots.values()), 24)

    def test_bad_capture(self):
        for lines in ([self.first], [self.first, self.footer],
                      [self.first, self.first, self.footer],
                      [self.first.replace("3 8", "3 6"), self.second, self.footer],
                      [self.first, self.second, self.footer.replace(":6", ":3")],
                      [self.first, self.second.replace(" 7 ", " nan "), self.footer]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                list(windows(lines, 1))


if __name__ == "__main__":
    unittest.main()
