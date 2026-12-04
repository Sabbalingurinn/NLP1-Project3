import unittest

from src.robustness import typo
from src.robustness_evaluate import compare


class RobustnessTests(unittest.TestCase):
    def test_typos_are_repeatable_and_leave_markup_intact(self):
        text = "<br />Wonderful performances and fantastic storytelling."
        changed = typo(text, 42)
        self.assertEqual(changed, typo(text, 42))
        self.assertTrue(changed.startswith("<br />"))
        self.assertEqual(len(changed), len(text))
        self.assertNotEqual(changed, text)

    def test_paired_flips_and_mismatches(self):
        original = {"a": {"label": 1, "prediction": 1}, "b": {"label": 0, "prediction": 1}}
        modified = {"a": {"label": 1, "prediction": 0}, "b": {"label": 0, "prediction": 0}}
        result = compare(original, modified)
        self.assertEqual((result["flips"], result["correct_to_wrong"], result["wrong_to_correct"]), (2, 1, 1))
        with self.assertRaises(ValueError):
            compare(original, {"a": modified["a"]})


if __name__ == "__main__":
    unittest.main()
