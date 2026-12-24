import unittest

from gracot.dataset import summarize_dataset


class DatasetTests(unittest.TestCase):
    def test_units_and_labels(self):
        sample = {
            "product_info": {"级别": {"A": "MPV", "B": "SUV"}},
            "exp1_key_features": [["产品A更耐用", "推理来自整车保修期限"]],
            "exp25_user_input_and_dimensions": [
                {"user_input": "正常需求", "legal": True, "dimensions": ["级别"]},
                {"user_input": "不合理需求", "legal": False, "dimensions": None},
            ],
        }
        summary = summarize_dataset([sample])
        self.assertEqual(summary["core_samples"], 1)
        self.assertEqual(summary["requirement_cases"], 2)
        self.assertEqual(summary["legal_cases"], 1)
        self.assertEqual(summary["illegal_cases"], 1)


if __name__ == "__main__":
    unittest.main()
