import csv
import io
import unittest

from src.goemotions import EMOTIONS, binary, load_raw, load_tsv


class GoEmotionsTests(unittest.TestCase):
    def test_sentiment_mapping_and_tsv_filtering(self):
        self.assertEqual(binary(["admiration", "joy"]), 1)
        self.assertEqual(binary(["anger", "sadness"]), 0)
        for labels in (["neutral"], ["joy", "anger"], ["joy", "curiosity"], []):
            self.assertIsNone(binary(labels))
        rows, counts = load_tsv("A happy review\t17\tone\nMixed\t17,2\ttwo\nSad\t25\tthree\n")
        self.assertEqual([(r["id"], r["label"]) for r in rows], [("one", 1), ("three", 0)])
        self.assertEqual(counts["excluded_neutral_ambiguous_mixed_or_empty"], 1)

    def test_raw_uses_rater_agreement_and_excludes_conflicts(self):
        output = io.StringIO()
        fields = ["id", "text", "rater_id", "example_very_unclear", *EMOTIONS]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        def add(row_id, rater, label):
            row = {e: "0" for e in EMOTIONS}
            row[label] = "1"
            writer.writerow(dict(row, id=row_id, text=row_id, rater_id=rater, example_very_unclear="False"))
        add("ok", "1", "joy")
        add("ok", "2", "joy")
        add("conflict", "1", "joy")
        add("conflict", "2", "joy")
        add("conflict", "3", "anger")
        add("no-agreement", "1", "joy")
        add("no-agreement", "2", "love")
        rows, counts = load_raw([output.getvalue()])
        self.assertEqual([(r["id"], r["label"]) for r in rows], [("ok", 1)])
        self.assertEqual(counts["excluded_unclear_neutral_ambiguous_mixed_or_no_agreed_emotion"], 2)


if __name__ == "__main__":
    unittest.main()
