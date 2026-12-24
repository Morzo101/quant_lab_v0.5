"""Pruebas del asistente de investigación sin interacción real."""
import contextlib
import io
import unittest
from unittest.mock import patch

from quantitative_config import MODULES, default_config
from research_wizard import (ASSET_HELP, HELP, MODULE_HELP, WINDOW_HELP, ask_field,
                             choose_modules, edit_section, parse_value, research_setup)


class ResearchWizardTests(unittest.TestCase):
    def test_all_parameters_have_explanations(self):
        config = default_config("research")
        for section in ("data", *MODULES):
            self.assertIn(section, HELP)
            for key, value in config[section].items():
                if key == "window":
                    self.assertEqual(set(value), set(WINDOW_HELP))
                elif section == "fundamental" and key == "assets":
                    self.assertTrue(ASSET_HELP)
                elif section == "fundamental" and key == "dcf":
                    self.assertTrue(set(value) <= set(HELP[section]))
                else:
                    self.assertIn(key, HELP[section])
        self.assertEqual(set(MODULES), set(MODULE_HELP))

    def test_typed_answers_and_numbered_choices(self):
        self.assertEqual(parse_value("0,25", .1, "exposure", "backtest"), .25)
        self.assertEqual(parse_value("10 20 50", [20], "sma", "technical"), [10, 20, 50])
        self.assertEqual(parse_value("0.1 2 4", [1.], "search_values", "machine_learning"), [.1, 2, 4])
        self.assertIsNone(parse_value("/none", .1, "stop_loss", "backtest"))
        self.assertEqual(parse_value("aapl msft", ["AAPL"], "tickers", "data"), ["AAPL", "MSFT"])
        with patch("builtins.input", return_value="2"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ask_field("garch", "variant", "garch", "Modelo")[0], "egarch")
        with patch("builtins.input", return_value="1 3"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ask_field("monte_carlo", "models", ["gbm"], "Modelos")[0],
                             ["gbm", "student_t"])

    def test_research_can_select_one_module_and_keep_defaults(self):
        config = default_config("research")
        # Datos completos, seleccionar GARCH, aceptar sus valores predeterminados.
        answers = ["", "", "", "", "", "10", "n"]
        with patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(io.StringIO()):
            result = research_setup(config)
        self.assertEqual(result["modules"], ["garch"])

    def test_section_rejects_invalid_values_and_allows_correction(self):
        config = default_config("research")
        # Se intenta un WACC inferior al crecimiento terminal y luego se corrige.
        def fields(section, key, current, explanation, asset=False):
            if key == "growth":
                return current, False
            if key == "wacc":
                fields.calls += 1
                return (.01 if fields.calls == 1 else .1), False
            return current, False
        fields.calls = 0
        with patch("research_wizard.ask_field", side_effect=fields), \
             patch("builtins.input", return_value="4"), \
             patch("research_wizard.ask_assets", return_value={}), contextlib.redirect_stdout(io.StringIO()):
            edit_section(config, "fundamental")
        self.assertEqual(fields.calls, 2)
        self.assertEqual(config["fundamental"]["dcf"]["wacc"], .1)

    def test_uppercase_period_and_invalid_period_recovery(self):
        config = default_config("research")
        config["data"]["period"] = "2Y"
        with patch("builtins.input", side_effect=["", "", "", "", ""]), contextlib.redirect_stdout(io.StringIO()):
            edit_section(config, "data")
        self.assertEqual(config["data"]["period"], "2y")
        with patch("builtins.input", side_effect=["2years", "2Y"]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ask_field("data", "period", "5y", "Periodo")[0], "2y")
        config["data"]["period"] = "incorrecto"
        with patch("builtins.input", side_effect=["/default", "3", "2Y"]), contextlib.redirect_stdout(io.StringIO()):
            edit_section(config, "data")
        self.assertEqual(config["data"]["period"], "2y")

    def test_ml_model_switch_updates_search_grid(self):
        config = default_config("research")
        def fields(section, key, current, explanation, asset=False):
            if key == "model":
                return "random_forest", True
            return current, False
        with patch("research_wizard.ask_field", side_effect=fields), contextlib.redirect_stdout(io.StringIO()):
            edit_section(config, "machine_learning")
        self.assertEqual(config["machine_learning"]["search_values"], [2, 4, 8])


if __name__ == "__main__":
    unittest.main()
