
import unittest

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    TARGET,
    PREDICTION,
    KEYS,
    wape,
    mae,
    rmse,
    forecast_bias,
    baseline_improvement,
    evaluate,
    align_predictions,
    feeder_metrics,
    peak_hour_metrics,
    daily_peak_metrics,
    hierarchy_metrics,
    event_metrics,
)


class TestMetrics(unittest.TestCase):

    # ========================================================
    # PRIMARY METRIC TESTS
    # ========================================================

    def test_wape(self):
        self.assertAlmostEqual(
            wape(
                [10, 20, 30],
                [12, 18, 34]
            ),
            8 / 60 * 100
        )

    def test_perfect(self):
        self.assertEqual(
            wape([1, 2], [1, 2]),
            0
        )

    def test_zero_prediction(self):
        self.assertEqual(
            wape([1, 2], [0, 0]),
            100
        )

    def test_zero_denominator(self):
        self.assertTrue(
            np.isnan(
                wape([0, 0], [1, 2])
            )
        )

    def test_mixed_zeros(self):
        self.assertAlmostEqual(
            wape(
                [0, 10, 20],
                [2, 10, 18]
            ),
            4 / 30 * 100
        )

    # ========================================================
    # SUPPORTING METRIC TESTS
    # ========================================================

    def test_mae(self):
        self.assertAlmostEqual(
            mae(
                [10, 20, 30],
                [12, 18, 34]
            ),
            8 / 3
        )

    def test_rmse(self):
        self.assertAlmostEqual(
            rmse(
                [10, 20],
                [13, 24]
            ),
            np.sqrt(12.5)
        )

    def test_bias(self):
        self.assertAlmostEqual(
            forecast_bias(
                [10, 20],
                [9, 18]
            ),
            -10
        )

    def test_improvement(self):
        self.assertAlmostEqual(
            baseline_improvement(30, 24),
            20
        )

    # ========================================================
    # INVALID INPUT TESTS
    # ========================================================

    def test_bad_lengths(self):
        with self.assertRaises(ValueError):
            wape([1, 2], [1])

    def test_nan(self):
        with self.assertRaises(ValueError):
            mae([1, np.nan], [1, 2])

    def test_infinity(self):
        with self.assertRaises(ValueError):
            rmse([1, 2], [1, np.inf])

    # ========================================================
    # COMBINED EVALUATION TEST
    # ========================================================

    def test_evaluate(self):

        r = evaluate(
            [0, 10, 20],
            [0, 12, 18]
        )

        self.assertEqual(
            r["n"],
            3
        )

        self.assertEqual(
            r["zero_actual_count"],
            1
        )

        self.assertAlmostEqual(
            r["wape"],
            4 / 30 * 100
        )

        self.assertAlmostEqual(
            r["mae"],
            4 / 3
        )

        self.assertAlmostEqual(
            r["bias"],
            0
        )

    # ========================================================
    # SYNTHETIC FEEDER DATA
    # ========================================================

    def sample(self):

        return pd.DataFrame({

            KEYS[0]: ["A", "B"],

            KEYS[1]: pd.to_datetime(
                ["2026-08-01 19:15"] * 2
            ),

            TARGET: [10.0, 20.0],

            PREDICTION: [12.0, 18.0],

            "circle": ["C", "C"],

            "division": ["D", "D"],

            "substation": ["S", "S"],

            "event_type": ["normal", "normal"],
        })

    # ========================================================
    # PREDICTION KEY VALIDATION
    # ========================================================

    def test_alignment_order(self):

        d = self.sample()

        a = d.drop(columns=PREDICTION)

        p = d[
            KEYS + [PREDICTION]
        ].iloc[::-1]

        aligned = align_predictions(a, p)

        self.assertAlmostEqual(
            wape(
                aligned[TARGET],
                aligned[PREDICTION]
            ),
            4 / 30 * 100
        )

    def test_missing_key(self):

        d = self.sample()

        with self.assertRaises(ValueError):

            align_predictions(
                d.drop(columns=PREDICTION),
                d[KEYS + [PREDICTION]].iloc[:1]
            )

    def test_duplicate_key(self):

        d = self.sample()

        p = pd.concat(
            [d[KEYS + [PREDICTION]]] * 2
        )

        with self.assertRaises(ValueError):

            align_predictions(
                d.drop(columns=PREDICTION),
                p
            )

    # ========================================================
    # FEEDER AND PEAK-HOUR TESTS
    # ========================================================

    def test_feeder_and_peak(self):

        d = self.sample()

        self.assertEqual(
            len(feeder_metrics(d)),
            2
        )

        self.assertAlmostEqual(
            peak_hour_metrics(d)["wape"],
            4 / 30 * 100
        )

    def test_daily_peak(self):

        d = pd.DataFrame({

            KEYS[0]: ["A"] * 96,

            KEYS[1]: pd.date_range(
                "2026-08-01 00:15",
                periods=96,
                freq="15min"
            ),

            TARGET: np.ones(96),

            PREDICTION: np.ones(96),
        })

        d.loc[5, TARGET] = 10

        d.loc[7, PREDICTION] = 8

        result, _ = daily_peak_metrics(d)

        self.assertEqual(
            result["complete_feeder_days"],
            1
        )

        self.assertAlmostEqual(
            result["peak_wape"],
            20
        )

        self.assertEqual(
            result["mean_timing_error_minutes"],
            30
        )

        # Incomplete days must not be evaluated.
        result, _ = daily_peak_metrics(
            d.iloc[:-1]
        )

        self.assertEqual(
            result["complete_feeder_days"],
            0
        )

    # ========================================================
    # HIERARCHICAL EVALUATION TEST
    # ========================================================

    def test_hierarchy(self):

        summary, _ = hierarchy_metrics(
            self.sample()
        )

        system = summary.loc[
            summary.level == "system"
        ].iloc[0]

        self.assertEqual(
            system["wape"],
            0
        )

    # ========================================================
    # EVENT-SPECIFIC EVALUATION TEST
    # ========================================================

    def test_event(self):

        r = event_metrics(
            self.sample()
        )

        self.assertAlmostEqual(
            r.iloc[0]["wape"],
            4 / 30 * 100
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
