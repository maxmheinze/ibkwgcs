"""Foundation: settings, layout, packages, runner. Synthetic data only.

    cd ibkwgcs && python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcs.core import catalog, packages, runner, settings, steps  # noqa: E402
from gcs.core.config import Config  # noqa: E402
from gcs.core.layout import create_game  # noqa: E402
from gcs.video import lens  # noqa: E402


def touch(p, text="x", t=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if t:
        os.utime(p, (t, t))
    return p


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = Config(self.root / "config")
        self.cfg.data["media_dir"] = str(self.root / "media")
        self.g = create_game(self.root / "games" / "ibk_test", {
            "date": "2026-11-15", "opponent": {"name": "Test", "short": "TST", "color": "#123456"}}, self.cfg)

    def tearDown(self):
        self.tmp.cleanup()


class TestSettings(Base):
    def test_defaults_and_checks(self):
        s = self.g.settings()
        self.assertEqual(s["periods"]["we_defend"], ["right", "right"])
        self.assertEqual(settings.attack_x(s), 3.5)
        self.assertEqual(settings.us(s), ("IBK Währing", "IBKW"))
        # three periods of 15 min, sides switching; an old single we_defend still loads
        s = settings.save_game(self.g.settings_file, {**s, "us": {"name": "FC Other", "short": "FCO"},
                               "periods": {"count": 3, "minutes": 15, "we_defend": ["right", "left"]}})
        self.assertEqual(s["periods"]["we_defend"], ["right", "left", "left"])
        self.assertEqual(settings.period_seconds(s), 900)
        self.assertEqual([settings.attack_x(s, k) for k in (1, 2, 3)], [3.5, 36.5, 36.5])
        self.assertEqual(list(settings.mirror_x(s, [10, 10, 10], [1, 2, 3])), [10, 30, 30])
        self.assertEqual(settings.us(s), ("FC Other", "FCO"))
        old = settings._normalise({"we_defend": "left"})
        self.assertEqual(old["periods"]["we_defend"], ["left", "left"])
        with self.assertRaises(settings.SettingsError):
            settings.save_game(self.g.settings_file, {**s, "periods": {"count": 4, "minutes": 20}})
        with self.assertRaises(settings.SettingsError):
            settings.save_game(self.g.settings_file, {"date": "15.11.2026"})
        with self.assertRaises(settings.SettingsError):
            settings.save_game(self.g.settings_file, {"opponent": {"short": "x", "color": "red"}})

    def test_registry(self):
        self.assertEqual(steps.check_registry(), [])
        self.assertEqual(catalog.check_catalog(), [])

    def test_output_style(self):
        s = self.g.settings()
        self.assertEqual(settings.output_style(s)["color"], "#4a1d71")
        self.assertTrue(settings.output_style(s)["logo"].exists())
        s["output"] = {"logo": False, "palette": "neutral"}
        st = settings.output_style(s)
        self.assertIsNone(st["logo"])
        self.assertEqual(st["color"], "#3c3c3c")


class TestLayout(Base):
    def test_zones_and_links(self):
        self.assertEqual(self.g.path("tracks"), self.g.dir / "tracking" / "tracks.csv.gz")
        # videos and caches never in the game folder
        self.assertEqual(self.g.path("video"), self.root / "media" / self.g.uid / "game.mp4")
        self.assertEqual(self.g.path("crops"), self.root / "media" / self.g.uid / "cache" / "crops.npy")
        ext = touch(self.root / "elsewhere" / "big.mp4")
        self.g.link("video", ext)
        self.assertEqual(self.g.path("video"), ext.resolve())
        self.assertTrue(self.g.exists("video"))
        self.assertNotIn("game.json", json.dumps(self.cfg.data["links"]))
        self.g.link("video", None)
        self.assertFalse(self.g.exists("video"))
        with self.assertRaises(ValueError):
            self.g.link("tracks", ext)
        self.assertEqual([g.id for g in Config(self.root / "config").games()], ["ibk_test"])


class TestPackages(Base):
    def test_export_open_delta(self):
        touch(self.g.path("shots"), '{"shots": [1]}')
        touch(self.g.path("lineup"), '{"lines": []}')
        touch(self.g.out("video"), "a big video")
        touch(self.g.dir / "backup" / "old" / "x.json", "{}")
        z = packages.export(self.g, self.root)
        m = packages.Source(z).files
        self.assertIn("shots/shots.json", m)
        self.assertNotIn("backup/old/x.json", m)
        self.assertFalse(any(k.endswith(".mp4") for k in m))
        # someone else opens it as a new game: same uid, their own folder
        cfg2 = Config(self.root / "config2")
        g2 = packages.open_new(z, self.root / "theirs" / "drh", cfg2)
        self.assertEqual(g2.uid, self.g.uid)
        # they change the lineup and tag shots; we import only what is new
        t = time.time()
        touch(g2.path("lineup"), '{"lines": [{"LW": "9"}]}', t + 10)
        touch(g2.path("xg"), "x", t + 10)
        touch(self.g.path("shots"), '{"shots": [1, 2]}', t + 20)       # ours is newer
        plan = packages.delta(self.g, g2.dir)
        self.assertEqual(plan["setup/lineup.json"][0], "newer")
        self.assertEqual(plan["shots/xg.csv"][0], "new")
        self.assertEqual(plan["shots/shots.json"][0], "older")
        rep = packages.import_delta(self.g, g2.dir)
        self.assertIn("LW", self.g.path("lineup").read_text())
        self.assertIn("2", self.g.path("shots").read_text())            # kept
        self.assertTrue((Path(rep["backup"]) / "setup/lineup.json").exists())
        rep = packages.import_delta(self.g, g2.dir, force=["shots/shots.json"])
        self.assertEqual(rep["forced"], ["shots/shots.json"])
        self.assertEqual(packages.import_delta(self.g, g2.dir)["new"], [])
        # another game is refused
        other = create_game(self.root / "games" / "other", {}, self.cfg)
        with self.assertRaises(packages.ImportRefused):
            packages.delta(other, g2.dir)


class TestLens(unittest.TestCase):
    def test_db_label_import(self):
        p = lens.get(lens.DEFAULT_ID)
        self.assertIn("Osmo Action 6 · Wide · RockSteady off · 3840×2160 (16:9)", lens.label(p))
        self.assertGreater(len(lens.shipped()), 1000)
        with tempfile.TemporaryDirectory() as d:
            cfg = Config(d)
            f = touch(Path(d) / "gf.json", json.dumps({
                "camera_brand": "Acme", "camera_model": "Cam 1", "lens_model": "Wide", "camera_setting": "",
                "calib_dimension": {"w": 1920, "h": 1080}, "fps": 50,
                "fisheye_params": {"camera_matrix": [[900, 0, 960], [0, 900, 540], [0, 0, 1]],
                                   "distortion_coeffs": [0.1, 0, 0, 0]}}))
            q = lens.import_profile(f, cfg)
            self.assertEqual(lens.get(q["id"], cfg)["source"], "imported")
            K, _ = lens.model(q, 3840, 2160)
            self.assertEqual(K[0, 0], 1800)
            with self.assertRaises(lens.LensError):
                lens.model(q, 1440, 1080)


class TestRunner(Base):
    def setUp(self):
        super().setUp()
        # a fake step module the registry can call
        mod = types.ModuleType("gcs_fake_steps")
        mod.calls = []

        def make_players(game, log=print, **kw):
            mod.calls.append("players")
            touch(game.out("players"), "p")
        mod.make_players = make_players
        sys.modules["gcs_fake_steps"] = mod
        self.mod = mod
        self._orig = steps.BY_ID["players"]
        fake = steps.Step(**{**self._orig.__dict__, "func": "gcs_fake_steps:make_players"})
        steps.BY_ID["players"] = fake
        runner.BY_ID["players"] = fake
        runner.STEPS[:] = [fake if s.id == "players" else s for s in runner.STEPS]

    def tearDown(self):
        runner.STEPS[:] = [self._orig if s.id == "players" else s for s in runner.STEPS]
        steps.BY_ID["players"] = runner.BY_ID["players"] = self._orig
        super().tearDown()

    def st(self, sid):
        return runner.state(self.g, steps.BY_ID[sid]).status

    def test_status_run_stale(self):
        t = time.time() - 100
        self.assertEqual(self.st("players"), "waiting")
        for k in ("tracks", "labels", "rink_precise", "periods", "clock"):
            touch(self.g.path(k), "x", t)
        self.assertEqual(self.st("players"), "ready")
        self.assertIn("players", runner.plan(self.g))
        runner.run(self.g, "players", log=lambda *_: None)
        self.assertEqual(self.st("players"), "done")
        os.utime(self.g.path("players"), (t + 10, t + 10))
        touch(self.g.path("labels"), "y")                       # someone fixed labels later
        self.assertEqual(self.st("players"), "stale")
        self.assertEqual(self.st("review_ids"), "waiting")      # person step

    def test_protection(self):
        t = time.time() - 100
        for k in ("review", "assign", "tracks"):
            touch(self.g.path(k), "x", t)
        touch(self.g.path("labels"), "checked labels")
        touch(self.g.path("labels_rows"), "rows")
        runner.mark_done(self.g, "label_check")
        prot = runner.protected(self.g, steps.BY_ID["apply_review"])
        self.assertEqual(prot, [("labels", "label_check")])
        with self.assertRaises(runner.StepRefused):
            runner.run(self.g, "apply_review", log=lambda *_: None)

    def test_person_step_refused(self):
        with self.assertRaises(runner.StepRefused):
            runner.run(self.g, "shot_tag")


class TestClipFile(Base):
    """0.4.0 low data mode: one clip list, data files, video sizes without the videos"""
    def test_list_file_find(self):
        from gcs.core import clipfile
        from gcs.render import reel
        ed = self.g.dir / "edit"
        ed.mkdir(exist_ok=True)
        (ed / "reel.json").write_text(json.dumps({"clips": [
            {"start": 10, "end": 20, "replay": [14, 16], "speed": 0.5, "goal": 0},
            {"start": 30, "end": 40, "replay": None, "speed": 0.5, "goal": None, "reel": False, "name": "solo"}]}))
        (ed / "clips.json").write_text(json.dumps({"clips": [{"start": 10, "end": 20}, {"start": 50, "end": 60}]}))
        cl = reel.all_clips(self.g)
        self.assertEqual([c["start"] for c in cl], [10, 30, 50])           # old single clips join once
        self.assertEqual(len(reel.in_reel(cl)), 1)
        self.assertEqual([reel.clip_name(c, i) for i, c in enumerate(cl)], ["goal 1", "solo", "clip 3"])
        d = clipfile.make(self.g, "clip", {"scoreboard": True, "index": 1}, index=1)
        self.assertEqual((d["name"], d["options"]), ("solo", {"scoreboard": True}))
        f = clipfile.write(d, self.root / "out" / "solo")
        self.assertEqual(f.suffix, ".json")
        back = clipfile.read(f)
        self.assertEqual(back["spec"]["clip"]["start"], 30)
        self.assertEqual(clipfile.find_game(self.cfg, back).uid, self.g.uid)
        back["game"]["uid"] = "someoneelse"                                # another copy: date + opponent
        self.assertEqual(clipfile.find_game(self.cfg, back).uid, self.g.uid)
        h = clipfile.make(self.g, "highlights")
        self.assertEqual(len(h["spec"]["clips"]), 1)
        bad = touch(self.root / "bad.json", "{}")
        with self.assertRaises(clipfile.ClipFileError):
            clipfile.read(bad)

    def test_clipset(self):
        """0.5.0: one clip list (highlights, vertical framing, tactics clips), slow motion pieces, data files per format"""
        from gcs.core import clipfile, clipset
        ed = self.g.dir / "edit"
        ed.mkdir(exist_ok=True)
        (ed / "reel.json").write_text(json.dumps({"clips": [{"start": 10, "end": 20, "replay": [14, 16], "speed": 0.5}]}))
        (ed / "tactics.json").write_text(json.dumps({"clips": [{"name": "PK", "start": 100, "length": 8, "speed": [[2, 4, 0.5]],
            "freeze": [[5, 2]], "overlays": [{"type": "ball", "from": 1, "to": 3}], "view": {"mode": "pan"}}]}))
        cl, saved = clipset.load(self.g)
        self.assertFalse(saved)
        self.assertEqual([(c["start"], c["end"], c["reel"]) for c in cl], [(10, 20, True), (100, 108, False)])
        t = cl[1]
        self.assertEqual((t["slow"], t["freeze"], t["overlays"][0]["from"]), ([[102, 104, 0.5]], [[105, 2]], 101))
        self.assertEqual(clipset.framing(t, "16:9")["mode"], "auto")
        self.assertEqual(clipset.framing(t, "9:16")["mode"], "auto")
        self.assertEqual(clipset.pieces(t), [("play", 100, 102, 1.0, False), ("play", 102, 104, 0.5, False),
                                             ("play", 104, 105, 1.0, False), ("hold", 105, 2), ("play", 105, 108, 1.0, False)])
        t2 = clipset.clean(dict(t, slow=[[102, 104, 0.5, "off"]], lang="none", replay={"a": 101, "b": 103, "sound": "slowed"},
                                overlays=[{"type": "lower", "from": 101, "to": 108, "text": "Great save", "player": ""}]))
        self.assertEqual(clipset.pieces(t2)[1], ("play", 102, 104, 0.5, True))
        self.assertEqual((t2["lang"], t2["replay"]["sound"]), ("none", "slowed"))
        self.assertIs(clipset.clean(dict(t2, replay_scoreboard=False))["replay_scoreboard"], False)
        self.assertNotIn("replay_scoreboard", t2)
        self.assertEqual(t2["overlays"], [{"type": "lower", "from": 101, "to": 108, "text": "Great save"}])
        up = clipset.upgrade({"start": 10, "end": 20, "scorer": "22"}, None)        # 0.5.0 "scorer" -> overlay
        self.assertEqual(up["overlays"], [{"type": "lower", "from": 10, "to": 20, "player": "22", "replay": True}])
        self.assertNotIn("overlays", clipset.upgrade({"start": 10, "end": 20, "scorer": "22", "lower": False}, None))
        self.assertAlmostEqual(clipset.out_length(t), 2 + 4 + 1 + 2 + 3)
        cl[0]["framing"] = {"9:16": {"mode": "keys", "keys": {"main": [{"t": 12, "cx": 0.5, "cy": 0.5, "h": 0.4}]}}}
        clipset.save(self.g, cl)
        cl2, saved = clipset.load(self.g)
        self.assertTrue(saved)
        self.assertEqual(clipset.framing(cl2[0], "9:16")["keys"][0]["t"], 12)
        self.assertEqual(clipset.legacy(cl2[0], "9:16")["replay"], [14, 16])
        d = clipfile.make(self.g, "clip", {"format": "9:16"}, index=1)
        self.assertEqual((d["version"], d["name"]), (2, "PK 9:16"))
        self.assertIn("9:16", clipfile.summary(d))
        self.assertEqual(len(clipfile.make(self.g, "highlights")["spec"]["clips"]), 1)

    def test_probe_remembered(self):
        with self.assertRaises(FileNotFoundError):
            self.g.probe("video")
        (self.g.dir / "setup").mkdir(exist_ok=True)
        (self.g.dir / "setup" / "media_info.json").write_text(json.dumps(
            {"video": {"width": 3840, "height": 2160, "fps": 25, "frames": 1000, "duration": 40.0, "codec": "hevc", "audio": True}}))
        self.assertEqual(self.g.probe("video")["fps"], 25)
        self.assertEqual(settings.game_fps(self.g), 25)


if __name__ == "__main__":
    unittest.main()
