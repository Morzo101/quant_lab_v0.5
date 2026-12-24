import unittest

import numpy as np
import pandas as pd

from report_charts import simulated_paths


class PathTests(unittest.TestCase):
    def test_reproducible_paths(self):
        dates = pd.bdate_range("2020-01-01", periods=30)
        prices = pd.DataFrame({"A": np.exp(np.arange(30) * .001 + .02 * np.sin(np.arange(30))),
                               "B": np.exp(np.arange(30) * .002 + .03 * np.cos(np.arange(30)))},
                              index=dates)
        config = {"seed": 42, "horizons": [5, 10], "models": ["gbm", "bootstrap", "student_t"],
                  "block_size": 2, "student_df": 5}
        first = list(simulated_paths(prices, config))
        second = list(simulated_paths(prices, config))
        self.assertEqual(len(first), 3)
        for (_, a), (_, b) in zip(first, second):
            self.assertEqual(a.shape, (40, 11, 2))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[:, 0, :], np.ones((40, 2)))


if __name__ == "__main__":
    unittest.main()
