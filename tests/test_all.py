import datetime as dt
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np

import data
import model
import wikipedia

TODAY = dt.date(2026, 12, 28)
HEAD = "".join(f"<th>{h}</th>" for h in "ND SYRIZA PASOK KKE SP EL NIKI PE M25 FL NA SE DPK ELPIDA ELAS Lead".split())


def page(head=HEAD, extra=""):
    """Φτιαχτός πίνακας με τη σειρά στηλών και τις ιδιοτροπίες της Wikipedia."""
    return f"""<h3>Voting intention estimates</h3><h4>2026</h4><table class="wikitable"><tr><th rowspan="2">Polling firm/Commissioner</th>
    <th rowspan="2">Fieldwork date</th><th rowspan="2">Sample size</th>{head}</tr><tr>{'<td></td>' * 16}</tr>
    <tr><td>Metron Analysis/Mega<sup>[1]</sup></td><td>9–15 Dec 2026</td><td>1,307</td><td><b>27.7</b><br><small>112</small></td><td>1.7</td><td>13.8</td>
    <td>5.7</td><td>–</td><td>6.0</td><td>1.1</td><td>6.0</td><td>3.1</td><td>5.7</td><td>–</td><td>3.4</td><td>–</td><td>4.0</td><td>15.7</td><td>12.0</td></tr>
    <tr><td>New Party founded</td><td colspan="18">26 May 2026</td></tr>
    <tr><td>Pulse RC/Skai</td><td>28 Nov – 2 Dec</td><td>1,084</td><td>28.5</td><td>2.5</td><td>13.5</td><td>6</td><td>–</td><td>7</td><td>–</td>
    <td>6</td><td>3</td><td>4</td><td>–</td><td>4</td><td>–</td><td>4</td><td>16</td><td>12.5</td></tr>
    <tr><td>June 2023 election</td><td>25 Jun 2023</td><td>–</td>{'<td>1</td>' * 16}</tr></table>{extra}"""


def poll(firm="Pulse", end=dt.date(2026, 12, 16), nd=28.5):
    v = dict.fromkeys(data.PARTIES, 5.0)
    v["ND"] = nd
    return dict(firm=firm, end=end, sample=1000, votes=v, source="")


class Wikipedia(unittest.TestCase):
    def test_reads_rows(self):
        got = wikipedia.parse(page(), dt.date(2026, 6, 1), TODAY)
        self.assertEqual([(p["firm"], p["end"], p["sample"], p["ND"], p["ELAS"], p["SYM"]) for p in got],
                         [("Metron", "2026-12-15", "1307", "27.7", "15.7", "3.4"), ("Pulse", "2026-12-02", "1084", "28.5", "16", "4")])
        self.assertEqual(got[1]["NIKI"], "")

    def test_ignores_scenarios(self):
        extra = "<h3>Hypothetical scenarios</h3>" + page().split("</h4>")[1]
        self.assertEqual(len(wikipedia.parse(page(extra=extra), dt.date(2026, 6, 1), TODAY)), 2)

    def test_stops_when_a_column_is_unknown(self):
        with self.assertRaises(wikipedia.LayoutChanged):
            wikipedia.parse(page(HEAD.replace(">PASOK<", ">???<")), dt.date(2026, 6, 1), TODAY)


class Data(unittest.TestCase):
    def test_manual_file_is_valid(self):
        polls, _ = data.load(data.ROOT / "data" / "polls.csv", dt.date.today() if dt.date.today() > TODAY else TODAY, strict=True)
        self.assertGreater(len(polls), 60)

    def test_merge(self):
        mine = [poll()]
        merged, added, diff = data.merge(mine, [poll(end=dt.date(2026, 12, 17), nd=29.5), poll("GPO")])
        self.assertEqual((len(merged), len(added), len(diff)), (2, 1, 1))
        self.assertEqual([p["votes"]["ND"] for p in merged if p["firm"] == "Pulse"], [28.5])

    def test_checked_difference_is_silent_until_wikipedia_changes(self):
        ok = {("pulse", "2026-12-16", "ND", "29.5")}
        self.assertEqual(data.merge([poll()], [poll(nd=29.5)], ok)[2], [])
        self.assertEqual(len(data.merge([poll()], [poll(nd=30.0)], ok)[2]), 1)

    def test_bad_row(self):
        row = dict.fromkeys(data.FIELDS, "5") | dict(firm="X", end="2026-12-01", sample="1000", kind="estimate", ND="285")
        with self.assertRaises(data.BadPoll):
            data.parse_row(row, TODAY)


class Seats(unittest.TestCase):
    def test_june_2023(self):
        """Πραγματικά ποσοστά Ιουνίου 2023: η ΝΔ πήρε 158 έδρες."""
        x = np.array([[40.56, 17.83, 11.84, 7.69, 4.68, 4.44, 3.70, 3.17, 2.50, 0, 0, 0]])
        s = model.seats(x, 3)[0]
        self.assertEqual(s.sum(), 300)
        self.assertEqual(list(s[:8]), [158, 47, 32, 21, 12, 12, 10, 8])

    def test_no_bonus_under_25(self):
        s = model.seats(np.array([[24.9, 24.0, 20.0]]), 3)[0]
        self.assertLess(s[0], 115)


class Errors(unittest.TestCase):
    def test_bigger_and_further_means_less_certain(self):
        cfg = dict(drift_per_month=[0, 2, 3], drift_multiplier=2)
        fit = model.fit_errors(model.past_errors())
        self.assertGreater(model.final_sd(28, fit), model.final_sd(5, fit))
        self.assertGreater(model.total_sd(28, 60, fit, cfg), model.total_sd(28, 0, fit, cfg))


if __name__ == "__main__":
    unittest.main()
