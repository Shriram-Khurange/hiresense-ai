import tempfile
import unittest
from pathlib import Path

import pandas as pd

import auth
import recruitment_db as db
import security
from evaluation import cross_validate
from hiresense import rank_candidates
from ml_ranker import RankModel, explain_prediction, FEATURES


class TempDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.original, db.DB_PATH = db.DB_PATH, Path(self.tmp.name) / "t.db"
        db.init_db()
        auth.init_auth()

    def tearDown(self):
        db.DB_PATH = self.original
        self.tmp.cleanup()


class SecurityTests(TempDb):
    def test_login_and_lockout(self):
        auth.create_user("Asha", "correct-horse-1", "recruiter")
        self.assertTrue(auth.authenticate("asha", "correct-horse-1", now=0))
        for _ in range(auth.MAX_FAILURES):
            self.assertIsNone(auth.authenticate("asha", "wrong", now=10))
        self.assertIsNone(auth.authenticate("asha", "correct-horse-1", now=20))
        self.assertTrue(auth.authenticate("asha", "correct-horse-1", now=11 + auth.LOCK_SECONDS))

    def test_password_not_stored_and_short_one_refused(self):
        auth.create_user("asha", "correct-horse-1", "viewer")
        self.assertNotIn(b"correct-horse-1", db.DB_PATH.read_bytes())
        with self.assertRaises(ValueError):
            auth.create_user("ravi", "short", "viewer")

    def test_roles(self):
        auth.create_user("vik", "correct-horse-1", "viewer")
        user = auth.get_user("vik")
        self.assertTrue(auth.can(user, "view"))
        self.assertFalse(auth.can(user, "manage_candidates"))
        self.assertFalse(auth.can(None, "view"))

    def test_last_admin_is_protected(self):
        auth.create_user("boss", "correct-horse-1", "admin")
        with self.assertRaises(ValueError):
            auth.set_access("boss", "viewer", True)

    def test_notes_are_encrypted_and_old_plain_text_is_migrated(self):
        db.save_job("J", "Job", "", "python", 0)
        db.save_candidate("k", "k", "J", 50, "", "", 1)
        cid = db.list_candidates()[0]["id"]
        db.update_candidate(cid, "Interview", notes="SECRET-NOTE")
        self.assertNotIn(b"SECRET-NOTE", db.DB_PATH.read_bytes())
        self.assertEqual(db.list_candidates()[0]["notes"], "SECRET-NOTE")
        with db.connect() as con:
            con.execute("UPDATE candidates SET interviewer_feedback='OLD-PLAIN'")
        db.init_db()
        self.assertNotIn(b"OLD-PLAIN", db.DB_PATH.read_bytes())
        self.assertEqual(db.list_candidates()[0]["interviewer_feedback"], "OLD-PLAIN")
        security.key_path(db.DB_PATH).unlink()
        with self.assertRaises(RuntimeError):
            db.list_candidates()

    def test_csv_formulas_are_neutralised(self):
        out = security.csv_safe(pd.DataFrame({"=h": ["=1+1", "ok"], "n": [-5, 2]}))
        self.assertEqual(out.splitlines(), ["'=h,n", "'=1+1,-5", "ok,2"])


class MlTests(unittest.TestCase):
    def test_explanation_adds_up_to_prediction(self):
        X = [[i, i % 3, i % 5, i % 7, 1, 0] for i in range(30)]
        model = RankModel().fit(X, [i % 3 for i in range(30)])
        self.assertEqual(len(model.keep), len(FEATURES) - 2)  # two constant columns dropped
        why = explain_prediction(model, X[4])
        self.assertAlmostEqual(why["prediction"], float(model.predict([X[4]])[0]))

    def test_cross_validation_covers_every_pair(self):
        result = cross_validate(folds=3, repeats=2)
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), 120)

    def test_skill_outside_dictionary_can_match(self):
        job = {"required_skills": "salesforce", "minimum_years": 0}
        ranked = rank_candidates(job, [{"resume_id": "a", "text": "Skills: Salesforce"}], relevance_mode="hybrid")
        self.assertEqual(ranked[0]["matched_skills"], ["salesforce"])


if __name__ == "__main__":
    unittest.main()
