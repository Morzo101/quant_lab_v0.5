"""Pruebas de perfiles, semilla compartida y reanudación."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from depth_profiles import PROFILES, profile_config, run_studies, trial_spec
from quantitative_config import DEPTHS, MODULES, merge_config
from simple_menu import full_analysis


class DepthTests(unittest.TestCase):
    def test_profiles_and_seed(self):
        for name in DEPTHS:
            config = profile_config(name, 123)
            self.assertEqual(config["modules"], list(MODULES))
            self.assertEqual(config["profile"], name)
            for section in ("monte_carlo", "garch", "machine_learning", "validation"):
                self.assertEqual(config[section]["seed"], 123)
            changed = merge_config({**config, "seed": 0})
            self.assertEqual(changed["garch"]["seed"], 0)
        self.assertEqual(PROFILES["detallado"]["minutes"], 15)
        self.assertEqual(PROFILES["alto"]["minutes"], 42.5)
        self.assertEqual(PROFILES["ultra"]["minutes"], 150)

    def test_designs_are_deterministic(self):
        c = profile_config("alto", 7)
        for i in range(50):
            self.assertEqual(trial_spec(i, c, 700), trial_spec(i, c, 700))
        self.assertNotEqual(trial_spec(8, c, 700), trial_spec(8, {**c, "seed": 8}, 700))

    def test_simple_menu_passes_selected_profile_and_seed(self):
        captured = {}
        def capture(script, args):
            captured.update(json.loads(Path(args[1]).read_text()))
        with patch("menu.ask_tickers", return_value=["AAA", "BBB"]), \
             patch("menu.ask_period", return_value="3y"), patch("menu.ask_int", return_value=123), \
             patch("menu.confirm_run", return_value=True), patch("menu.run_script", side_effect=capture), \
             patch("builtins.input", return_value="4"), contextlib.redirect_stdout(io.StringIO()):
            full_analysis()
        self.assertEqual(captured["profile"], "alto")
        self.assertEqual(captured["seed"], 123)
        self.assertEqual(captured["data"]["period"], "3y")
        self.assertEqual(captured["modules"], list(MODULES))

    def test_checkpoint_resume_and_budget(self):
        config = profile_config("simple", 7)
        config["modules"] = ["historical"]
        config["study"]["max_trials"] = 2
        data = {"A": pd.DataFrame({"Close": range(1, 101)})}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("depth_profiles.study_tables", return_value={"resumen": pd.DataFrame({"x": [1]})}) as calc, \
                 contextlib.redirect_stdout(io.StringIO()):
                first = run_studies(folder, config, data)
                self.assertEqual(first["trials"], 2)
                self.assertEqual(calc.call_count, 2)
                config["study"]["max_trials"] = 3
                second = run_studies(folder, config, data)
                self.assertEqual(second["trials"], 3)
                self.assertEqual(calc.call_count, 3)
            records = [json.loads(line) for line in (folder / "studies.jsonl").read_text().splitlines()]
            self.assertEqual(len({r["signature"] for r in records}), 3)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            config["study"]["budget_minutes"] = .001
            manifest = run_studies(Path(tmp), config, data, baseline_seconds=1)
            self.assertEqual(manifest["trials"], 0)
            self.assertEqual(manifest["stop_reason"], "time_budget")


if __name__ == "__main__":
    unittest.main()
