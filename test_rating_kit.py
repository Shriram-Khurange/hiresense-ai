import csv
import tempfile
import unittest
from pathlib import Path

import rating_kit
from ml_ranker import EXPANDED_DIR, load_labels


class RatingKitTests(unittest.TestCase):
    def test_export_is_blind_and_scoring_works(self):
        labels = load_labels(EXPANDED_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.csv"
            rating_kit.export(path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 50)
            self.assertNotIn("relevance_grade", rows[0])
            with self.assertRaises(SystemExit):
                rating_kit.read_ratings(path)  # not filled in yet
            for row in rows:
                row["rating"] = str(labels[(row["job_id"], row["resume_id"])])
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result = rating_kit.score([path, path])
            self.assertEqual(result["rater_agreement_weighted_kappa"], 1.0)
            self.assertEqual(result["rank_correlation_with_humans"]["written_rubric"], 1.0)


if __name__ == "__main__":
    unittest.main()
