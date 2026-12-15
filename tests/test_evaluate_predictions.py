import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_predictions import (  # noqa: E402
    PRIMARY_METRIC,
    parse_point,
    parse_second,
    single_class_metrics,
)


class ProtocolParsingTests(unittest.TestCase):
    def test_temporal_standalone_integer_is_valid(self) -> None:
        self.assertEqual(parse_second("1"), 1)
        self.assertEqual(parse_second("5"), 5)
        self.assertIsNone(parse_second("6"))

    def test_point_requires_exact_one_bracketed_pair(self) -> None:
        self.assertEqual(parse_point("[100, 200]"), (100.0, 200.0))
        self.assertIsNone(parse_point("100, 200"))
        self.assertIsNone(parse_point("answer: [100, 200]"))
        self.assertIsNone(parse_point("[100, 200] [300, 400]"))

    def test_fixed_label_universe_is_used(self) -> None:
        rows = [
            {"gold": "Yes", "prediction": "Yes"},
            {"gold": "Yes", "prediction": "invalid"},
        ]
        metrics = single_class_metrics(rows, "instrument_appearance_prediction")
        self.assertEqual(metrics["parsed"], 1)
        self.assertEqual(metrics["invalid"], 1)
        self.assertEqual(set(metrics["per_label"]), {"No", "Yes"})
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.25)

    def test_primary_metric_map_covers_16_tasks(self) -> None:
        self.assertEqual(len(PRIMARY_METRIC), 16)
        self.assertEqual(
            PRIMARY_METRIC["frame_bleeding_source_point_localization"],
            "patient_macro_pck50_norm",
        )


if __name__ == "__main__":
    unittest.main()
