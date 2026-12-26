"""Ready for other teams (0.6.0): rink size, mode of play, main camera behind a goal, game data by
hand, choosing our side on Floorballflash. Synthetic data only.

    cd ibkwgcs && python3 -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcs.core import geometry, settings  # noqa: E402
from gcs.core.config import Config  # noqa: E402
from gcs.core.layout import create_game  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = Config(self.root / "config")
        self.cfg.data["media_dir"] = str(self.root / "media")
        self.g = create_game(self.root / "games" / "g", {
            "date": "2026-12-26", "opponent": {"name": "Test", "short": "TST", "color": "#123456"}}, self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def set(self, **ch):
        self.g.update_settings(ch)
        return self.g.settings()


class TestRink(Base):
    def test_large_is_the_old_rink(self):
        D = geometry.dims(self.g)
        self.assertTrue(D.large)
        self.assertEqual((D.L, D.W, D.GX, D.GY), (40.0, 20.0, (3.5, 36.5), 10.0))
        self.assertEqual(D.area(True), (2.85, 7.5, 6.85, 12.5))
        self.assertEqual(D.area(False), (33.15, 7.5, 37.15, 12.5))
        self.assertEqual(D.crease(True), (3.5, 8.75, 4.5, 11.25))
        self.assertEqual(D.goal_w, 1.6)

    def test_small_and_custom(self):
        s = self.set(rink={"preset": "small"})
        D = geometry.dims(s)
        self.assertEqual((D.L, D.W, D.goal_line), (24.0, 14.0, 2.85))
        self.assertFalse(D.large)
        self.assertEqual(settings.attack_x(s), 2.85)
        self.assertEqual(list(settings.mirror_x({**s, "periods": {**s["periods"], "we_defend": ["left", "left"]}},
                                                [4.0], [1])), [20.0])
        s = self.set(rink={"preset": "custom", "length": 30, "width": 15})
        D = geometry.dims(s)
        self.assertEqual((D.L, D.W, D.goal_line), (30.0, 15.0, 3.5))       # empty values: the large preset's
        with self.assertRaises(settings.SettingsError):
            self.set(rink={"length": 80})

    def test_corner_targets(self):
        D = geometry.Dims(24, 14, 2.85)
        n, m = geometry.corner_targets(D)
        self.assertEqual(n[0], "back-left")
        self.assertEqual(m, [[0, 14], [0, 0], [24, 0], [24, 14]])
        # behind a goal: the benches always end up at y = 0
        n, m = geometry.corner_targets(D, "behind", "right")
        self.assertEqual(n, ["near-left", "far-left", "far-right", "near-right"])
        self.assertEqual(m[3], [0, 0])          # near-right corner = bench side, near goal at x = 0
        n, m = geometry.corner_targets(D, "behind", "left")
        self.assertEqual(m[0], [24, 0])         # near-left corner = bench side, near goal at x = L

    def test_behind_camera_homography_keeps_handedness(self):
        """corners clicked behind the goal: a point on the bench side maps to small y, the near
        goal to the near end; the mapping is a proper (not mirrored) one"""
        import cv2
        D = geometry.Dims(24, 14, 2.85)
        for bench in ("right", "left"):
            _, dst = geometry.corner_targets(D, "behind", bench)
            # picture: near corners at the bottom (wide), far corners at the top (narrow)
            px = np.float32([[100, 1000], [700, 300], [1200, 300], [1800, 1000]])     # near-l, far-l, far-r, near-r
            H = cv2.getPerspectiveTransform(px, np.float32(dst))
            q = cv2.perspectiveTransform(np.float32([[[1700, 950]], [[200, 950]]]), H).reshape(-1, 2)
            right_side, left_side = q
            if bench == "right":
                self.assertLess(right_side[1], left_side[1])        # the camera's right = bench side = y 0
                self.assertLess(right_side[0], 3)                    # near end = x 0
            else:
                self.assertLess(left_side[1], right_side[1])
                self.assertGreater(left_side[0], 21)                 # near end = x L
            self.assertEqual(settings.near_goal({"main_camera": {"place": "behind", "bench": bench}}),
                             "left" if bench == "right" else "right")

    def test_rink_fit_scales(self):
        from gcs.data import rink_fit as R
        D = geometry.Dims(24, 14, 2.85, 3, 4)
        P = {n: (x, y) for n, x, y in R.all_points(D)}
        self.assertEqual(P["center spot"], (12.0, 7.0))
        self.assertEqual(P["right crease, center-side corner, front side"], (24 - 5.2, 5.0))
        self.assertEqual(len(R.points(D)), len(R.points()))           # same names, same indices
        self.assertEqual(R.display_name("left crease, back corner, front side", "left"),
                         "near-goal goal area, back corner, bench side")
        # a fit with exact clicks recovers the homography
        H = R.homography4(R.corners_m(D), np.array([[200, 100], [100, 900], [1800, 900], [1700, 100]], float))
        clicks = {k: R.to_px(H, [[x, y]])[0].tolist() for k, (_, x, y) in enumerate(R.points(D)[:8])}
        H2, res = R.fit(H, clicks, D)
        self.assertLess(max(res.values()), 1e-6)

    def test_graphics_scale(self):
        from gcs.graphics import card
        card.set_rink(geometry.Dims(24, 14, 2.85, 3, 4, 0.9))
        x, y = card.lg([24.0, 12.0], [14.0, 7.0])
        self.assertEqual(list(x), [40.0, 20.0])
        self.assertEqual(list(y), [20.0, 10.0])
        hm = card.half_marks()
        self.assertAlmostEqual(hm["goal"][2] - hm["goal"][0], 0.9 * 20 / 14)
        card.set_rink(None)
        self.assertEqual(card.half_marks()["area"], (7.5, 2.85, 12.5, 6.85))

    def test_xg_geometry(self):
        from gcs.shots import xg
        d1, a1, _ = xg.geometry([8.5], [10.0])
        d2, a2, _ = xg.geometry([7.85], [7.0], geometry.Dims(24, 14, 2.85, goal_w=0.9))
        self.assertAlmostEqual(float(d1[0]), 5.0)
        self.assertAlmostEqual(float(d2[0]), 5.0)
        self.assertLess(float(a2[0]), float(a1[0]))        # a small goal looks narrower


class TestModes(Base):
    def test_play(self):
        self.assertEqual(settings.play(self.g)["on_floor"], 6)
        s = self.set(mode="4v4")
        p = settings.play(s)
        self.assertEqual((p["field"], p["goalie"], p["on_floor"], p["small_goals"]), (4, False, 4, True))
        self.assertEqual(geometry.dims(s).goal_w, 0.9)
        s = self.set(mode="3+1")
        self.assertEqual(settings.play(s)["on_floor"], 4)
        with self.assertRaises(settings.SettingsError):
            self.set(mode="6v6")

    def test_steps_off_without_goalie(self):
        from gcs.core import runner
        from gcs.core.steps import BY_ID as STEP
        self.set(mode="4v4")
        self.assertEqual(runner.state(self.g, STEP["xg"]).status, "off")
        self.set(mode="3+1")
        self.assertNotEqual(runner.state(self.g, STEP["xg"]).status, "off")

    def test_ball_from_second_camera(self):
        """old October games: ball made on the second camera -> the main-camera ball steps are off
        and refuse to run (they would replace the data)"""
        from gcs.core import runner
        from gcs.core.steps import BY_ID as STEP
        self.assertNotEqual(runner.state(self.g, STEP["ball_finish"]).status, "off")
        self.set(ball_camera="alt")
        st = runner.state(self.g, STEP["ball_finish"])
        self.assertEqual(st.status, "off")
        self.assertIn("second camera", st.reason)
        self.assertEqual(runner.state(self.g, STEP["ball_detect"]).status, "off")
        with self.assertRaises(runner.StepRefused):
            runner.run(self.g, "ball_finish", log=lambda *a: None)
        self.set(ball_camera="main", ball=False)
        self.assertIn("ball", runner.state(self.g, STEP["ball_finish"]).reason)
        with self.assertRaises(settings.SettingsError):
            self.set(ball_camera="side")

    def test_lineup_slots(self):
        from gcs.data.lineup import mode_slots
        self.assertEqual(mode_slots("4v4"), ["LW", "RW", "LD", "RD"])
        self.assertEqual(mode_slots("3+1"), ["G", "C", "LD", "RD"])
        self.assertEqual(mode_slots("4v4", [{"G": "1"}]), ["G", "LW", "RW", "LD", "RD"])

    def test_rinkcount_expected(self):
        from gcs.ids import rinkcount

        class C:
            goals = []
        self.g.write_json("flash", {"penalties": [{"team": "own", "period": 1, "game_s": 60, "minutes": 2}]})
        self.set(mode="3+1")
        e = rinkcount.expected(self.g, C(), np.array([1, 1]), np.array([30.0, 90.0]))
        self.assertEqual(list(e), [4, 3])

    def test_strength_in_shot_table(self):
        from gcs.shots.table import game_table

        class Clock:
            fps = 25
            periods = [{"running": [(0, 30000, 0.0)]}]
            goals = []
            period_length = 1200.0

            def display(self, f):
                f = np.asarray(f)
                return f / 25.0, np.ones(len(f), int)

            def game_time(self, f):
                f = np.asarray(f)
                return np.ones(len(f), int), f / 25.0
        s = self.set(mode="4v4", rink={"preset": "small"})
        shots = [{"frame": 2500, "team": "own", "period": 1, "game_s": 100.0, "outcome": "saved",
                  "x_m": 6.0, "y_m": 7.0, "shooter": "9"}]
        pl = pd.DataFrame({"frame": [2500], "player": ["9"], "x_m": [6.0], "y_m": [7.0]})
        pens = [{"team": "opp", "period": 1, "game_s": 50.0, "minutes": 2}]
        df = game_table("g", shots, pl, Clock(), s, None, None, [], pens)
        r = df.iloc[0]
        self.assertEqual(r.strength, "4v3")
        self.assertEqual(r.situation, "powerplay")
        self.assertAlmostEqual(r.dist_m, np.hypot(6.0 - 2.85, 0.0))


class TestGameData(Base):
    DATA = {"us": {"name": "FC Example", "short": "FCE", "color": "#ffcc00"},
            "them": {"name": "SV Other", "short": "SVO", "color": "#003366"},
            "side": "away", "date": "2026-12-20", "venue": "Hall", "periods": 3, "minutes": 15,
            "goals": [{"team": "own", "period": 2, "time": "03:10", "scorer": "#9", "assist": "14"},
                      {"team": "opp", "period": 1, "time": "12:00", "scorer": "5"}],
            "penalties": [{"team": "opp", "period": 2, "time": "01:00", "player": "5", "minutes": 2}],
            "roster": [{"num": "9", "name": "Ana A"}, {"num": "1", "name": "Bo B", "type": "G"}],
            "roster_them": [{"num": "5", "name": "Cy C"}]}

    def test_manual_round_trip(self):
        from gcs.publish import manual
        out = manual.save(self.g, self.DATA)
        self.assertEqual(out["source"], "manual")
        self.assertEqual(out["score"], "1:1")
        self.assertEqual((out["home"], out["away"], out["us"]), ("SV Other", "FC Example", "away"))
        self.assertEqual(out["goals"][0]["team"], "opp")              # sorted by period and time
        self.assertEqual(out["goals"][1]["scorer"], "9")
        self.assertEqual(out["goals"][1]["game_s"], 190.0)
        self.assertEqual(out["roster"][1]["type"], "G")
        self.assertTrue(all(g["edited"] for g in out["goals"]))       # kept by a later Floorballflash fetch
        s = self.g.settings()
        self.assertEqual((s["periods"]["count"], s["periods"]["minutes"]), (3, 15))
        self.assertEqual(s["us"], {"name": "FC Example", "short": "FCE", "color": "#ffcc00"})
        self.assertEqual(s["opponent"]["short"], "SVO")
        self.assertEqual(settings.us(s), ("FC Example", "FCE"))
        self.assertEqual(settings.output_style(s)["color"], "#ffcc00")
        self.assertEqual(settings.output_style(s)["text_color"], "#1a1a1a")     # dark text on yellow
        back = manual.load(self.g)
        self.assertEqual(back["goals"][1]["time"], "03:10")
        self.assertEqual(back["side"], "away")
        # readers of flash.json see the same structure as from Floorballflash
        from gcs.render.state import GameState
        self.assertTrue(hasattr(GameState, "_powerplays"))

    def test_manual_errors(self):
        from gcs.publish import manual
        bad = dict(self.DATA, goals=[{"team": "own", "period": 4, "time": "01:00"}])
        with self.assertRaises(manual.ManualError):
            manual.save(self.g, bad)
        with self.assertRaises(manual.ManualError):
            manual.save(self.g, dict(self.DATA, goals=[{"team": "own", "period": 1, "time": "1.00"}]))
        with self.assertRaises(manual.ManualError):
            manual.save(self.g, dict(self.DATA, roster=[{"num": "9"}, {"num": "9"}]))
        with self.assertRaises(manual.ManualError):
            manual.save(self.g, dict(self.DATA, us={"name": ""}))

    def test_flash_side(self):
        from gcs.publish import flash
        raw = {"id": 7, "home": {"name": "A Team", "score": 2, "fieldplayers": [{"id": 1, "num": 9, "name": "X", "surname": "Y"}],
                                 "goalies": []},
               "away": {"name": "B Team", "score": 3, "fieldplayers": [{"id": 2, "num": 4, "name": "Z", "surname": "W"}],
                        "goalies": []},
               "gameType": {"periods": 2, "periodDuration": 20},
               "events": {"goals": [{"team": "away", "time": 65000, "period": 1, "scorer": 2, "assist": None}],
                          "penalties": []}}
        with self.assertRaises(flash.FlashSideError) as e:
            flash.convert(raw, "Our Club")
        self.assertEqual((e.exception.home, e.exception.away), ("A Team", "B Team"))
        out = flash.convert(raw, "Our Club", "away")
        self.assertEqual((out["us"], out["score"], out["team"]), ("away", "3:2", "B Team"))
        self.assertEqual(out["goals"][0]["team"], "own")
        self.assertEqual(out["roster"][0]["num"], "4")
        self.assertEqual(out["roster_them"][0]["num"], "9")
        # the person's choice: saved per game, the team name remembered on this computer
        self.g.write_json("flash_sides", {"game_id": 7, "home": "A Team", "away": "B Team"})
        self.assertEqual(flash.choose_side(self.g, "away"), "B Team")
        self.assertEqual(self.g.settings()["flash_us"], "away")
        self.assertEqual(self.cfg.data["us"]["flash_team"], "B Team")
        out = flash.convert(raw, self.cfg.data["us"]["flash_team"])           # the next game finds it by name
        self.assertEqual(out["us"], "away")


if __name__ == "__main__":
    unittest.main()
