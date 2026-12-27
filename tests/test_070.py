"""0.7.0: Game Center id, no scoreboard, proposals without a network, Game Center site, ball labels.
Synthetic data only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcs.core.config import Config  # noqa: E402
from gcs.core.layout import create_game  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = Config(self.root / "config")
        self.cfg.data["media_dir"] = str(self.root / "media")
        self.cfg.data["models_dir"] = str(self.root / "models")
        self.g = create_game(self.root / "games" / "g1", {
            "date": "2026-11-15", "fps": 25,
            "opponent": {"name": "Test", "short": "TST", "color": "#123456"}}, self.cfg)

    def tearDown(self):
        self.tmp.cleanup()


class TestGameCenterId(Base):
    def test_default_and_pinned(self):
        from gcs.publish.gamecenter import gc_id
        self.assertEqual(gc_id(self.g), "ibkw_tst_20261115")
        self.g.update_settings({"us": {"name": "FC Ölpe", "short": "FCÖ", "color": None}})
        self.assertEqual(gc_id(self.g), "fcoe_tst_20261115")
        self.g.update_settings({"gamecenter_id": "ibk_old"})
        self.assertEqual(gc_id(self.g), "ibk_old")


class TestNoBoard(Base):
    def test_clock_runs_through_each_period(self):
        from gcs.clock.gameclock import no_board
        periods = [{"start_frame": 100, "end_frame": 100 + 25 * 1300},
                   {"start_frame": 40000, "end_frame": 40000 + 25 * 1250}]
        res = no_board(self.g, periods, 1200, lambda *a: None)
        self.assertEqual(res["reader"], "none")
        self.assertFalse(res["reviewed"])
        self.assertEqual(len(res["periods"]), 2)
        p = res["periods"][0]
        self.assertEqual(p["running"][0][0], 100)
        # stops by itself after 20 minutes of clock
        self.assertEqual(p["running"][-1][1], 100 + 25 * 1200)


class TestReadingsOnly(Base):
    def test_proposals_from_readings_and_pseudo(self):
        from gcs.ids import identify
        self.g.write_json("lineup", {"lines": [{"G": "1", "LW": "7", "C": "10", "RW": "22", "LD": "3", "RD": "4"}]})
        idx = pd.DataFrame({"track_id": [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4, "frame": range(16), "row": range(16)})
        pd.DataFrame({"track_id": [1, 1, 1, 2], "read": ["10", "10", "10", "4"], "conf": [0.9, 0.9, 0.8, 0.6]}).to_csv(
            self.g.out("reads"), index=False)
        pd.DataFrame({"track_id": [3], "team": ["them"], "pseudo": ["00"]}).to_csv(self.g.out("pseudo"), index=False)
        identify._readings_only(self.g, idx, 25, False, lambda *a: None, 0)
        d = pd.read_csv(self.g.path("pred"), dtype={"pred": str}).set_index("track_id")
        self.assertEqual(d.pred[1], "10")
        self.assertGreater(d.conf[1], 0.5)
        self.assertEqual(d.pred[3], "00")
        self.assertLess(d.conf[4], 0.5)            # nothing known: unsure
        pp = np.load(self.g.path("pred_probs"))
        self.assertEqual(list(pp["classes"]), ["1", "7", "10", "22", "3", "4", "00", "rr"])
        side = json.loads(self.g.path("crop_lp").with_suffix(".json").read_text())
        self.assertTrue(side["readings_only"])


class TestSite(unittest.TestCase):
    def up(self, gid, date, comp="Liga"):
        d = {"game": gid, "title": "A – B", "date": date, "score": "3:2", "us": "FCO", "us_color": None,
             "them": "TST", "them_color": "#123456", "youtube": "abcdefghijk", "flash": {"competition": comp},
             "events": [{"type": "shot", "team": "own"}, {"type": "shot", "team": "opp"}, {"type": "goal", "team": "own"}]}
        return {"data": d, "summary": {"game": gid, "players": {}}}

    def test_add_replace_and_comp(self):
        from gcs.publish import site
        self.assertEqual(site.season_of("2026-12-19"), "2026/27")
        self.assertEqual(site.season_of("2027-03-01"), "2026/27")
        with tempfile.TemporaryDirectory() as t:
            site.add_game(t, self.up("fco_tst_20261219", "2026-12-19"))
            site.add_game(t, self.up("fco_abc_20261101", "2026-11-01"))
            site.add_game(t, self.up("fco_tst_20261219", "2026-12-19"))      # again: replaced
            games = json.loads((Path(t) / "data/games.json").read_text())
            self.assertEqual([q["game"] for q in games], ["fco_abc_20261101", "fco_tst_20261219"])
            self.assertEqual(games[0]["shots"], [1, 1])
            comps = json.loads((Path(t) / "data/competitions.json").read_text())
            self.assertEqual(comps, [{"id": "liga_2026_27", "name": "Liga", "season": "2026/27"}])
            self.assertEqual(games[0]["comp"], "liga_2026_27")
            for f in ("index.html", "app.js", "data/fco_tst_20261219.json", "data/fco_tst_20261219_summary.json"):
                self.assertTrue((Path(t) / f).exists(), f)
            page = (Path(t) / "index.html").read_text() + (Path(t) / "app.js").read_text()
            for word in ("IBKW", "LeagueSpartan", "#4a1d71", "api/me", "logo.png"):
                self.assertNotIn(word, page)
            with self.assertRaises(ValueError):
                site.add_game(t, self.up("Bad Id", "2026-12-19"))


class TestBallLabels(Base):
    def test_segments_labels_holdout(self):
        from gcs.ball import train as BT
        self.g.write_json("periods", {"periods": [{"start_frame": 0, "end_frame": 25 * 1200},
                                                  {"start_frame": 40000, "end_frame": 40000 + 25 * 1200}]})
        new = BT.add_segments(self.g, 20, "spread")
        self.assertEqual(len(new), 20)
        d = BT.load(self.g)
        self.assertTrue(all(s["n"] == 50 for s in d["segments"]))
        f0 = sorted(s["f0"] for s in d["segments"])
        self.assertTrue(all(b - a >= 50 for a, b in zip(f0, f0[1:])))          # no overlaps
        more = BT.add_segments(self.g, 5, "struggles")                          # no detections: spread
        self.assertEqual(len(more), 5)
        self.assertEqual(sorted(s["id"] for s in BT.load(self.g)["segments"]), list(range(25)))
        s0 = BT.load(self.g)["segments"][0]
        labels = {str(s0["f0"]): [100.04, 200], str(s0["f0"] + 1): "hidden", str(s0["f0"] + 2): {"at": [5, 6]},
                  str(s0["f0"] + 3): "unsure", "999999999": [1, 1], str(s0["f0"] + 4): "junk"}
        c = BT.save_labels(self.g, labels)
        self.assertEqual((c["labeled"], c["ball"], c["usable"]), (4, 1, 3))   # outside a segment + junk dropped
        self.assertEqual(BT.load(self.g)["labels"][str(s0["f0"])], [100.0, 200.0])
        d = {"segments": [{"id": k, "f0": k * 100, "n": 2} for k in range(12)],
             "labels": {str(k * 100): "hidden" for k in range(12)}}
        self.assertEqual(BT.held_out(d), {9})
        d["segments"], d["labels"] = d["segments"][:3], {"0": "hidden", "100": "hidden", "200": "hidden"}
        self.assertEqual(BT.held_out(d), {2})
        # best threshold: a network with lower scores but the same ranking gets the same F1
        R = np.array([[.9, 1, 1], [.8, 1, 1], [.6, 0, 0], [.4, 1, 1], [.2, 0, 0]], float)
        low = R.copy()
        low[:, 0] *= .5
        self.assertAlmostEqual(BT.best_f1(R)[0], BT.best_f1(low)[0])
        self.assertLess(BT.best_f1(low)[1], BT.best_f1(R)[1])
        self.assertTrue(BT.better({"new": {"hits": 10, "false_alarms": 0}, "current": {"hits": 9, "false_alarms": 0}}))
        self.assertFalse(BT.better({"new": {"hits": 10, "false_alarms": 4}, "current": {"hits": 9, "false_alarms": 0}}))
        S = BT.summary(R, 0.5)      # hits .9 .8, false alarm .6, missed .4
        self.assertEqual((S["visible"], S["hits"], S["detections"], S["false_alarms"]), (3, 2, 3, 1))
        self.assertAlmostEqual(S["f1"], round(4 / 6, 3))
        self.assertTrue(BT.better({"new": {"hits": 9, "false_alarms": 0, "f1": .7}, "current": {"hits": 10, "false_alarms": 0, "f1": .6}}))


if __name__ == "__main__":
    unittest.main()
