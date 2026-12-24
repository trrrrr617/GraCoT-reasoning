import unittest

from gracot.metrics import binary_precision, macro_kihr, micro_kihr, overall_kihr


class MetricTests(unittest.TestCase):
    def test_macro_average_uses_equal_dimension_weights(self):
        hits = {
            "a": [True, False],
            "b": [True, True, True, False],
            "c": [False, False],
            "d": [True, True, False],
        }
        expected = (0.5 + 0.75 + 0.0 + 2 / 3) / 4
        self.assertAlmostEqual(macro_kihr(hits), expected)

    def test_macro_and_micro_are_distinct(self):
        hits = {"a": [True], "b": [True, False, False, False]}
        self.assertAlmostEqual(macro_kihr(hits), 0.625)
        self.assertAlmostEqual(micro_kihr(hits), 0.4)

    def test_overall_is_not_complex(self):
        self.assertAlmostEqual(overall_kihr(0.196, 0.0), 0.098)

    def test_precision(self):
        self.assertAlmostEqual(binary_precision([True, True, False], [True, False, True]), 0.5)


if __name__ == "__main__":
    unittest.main()
