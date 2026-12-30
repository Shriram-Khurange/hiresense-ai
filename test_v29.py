import tempfile
import unittest
from pathlib import Path

import pymupdf

import recruitment_db as db
from hiresense import (decision_agreement, extract_text_from_upload, inferred_skills,
                       order_blocks, rank_candidates, skill_durations)


class Upload:
    name = "two.pdf"

    def __init__(self, data):
        self.data = data

    def getvalue(self):
        return self.data


class V29Tests(unittest.TestCase):
    def test_two_column_pdf_is_read_column_by_column(self):
        pdf = pymupdf.open()
        page = pdf.new_page()
        for y, left, right in [(100, "Skills", "Experience"), (140, "Python", "Built reports"), (180, "SQL", "Led a team")]:
            page.insert_text((50, y), left)
            page.insert_text((350, y), right)
        lines = extract_text_from_upload(Upload(pdf.tobytes())).split()
        self.assertEqual(lines[:3], ["Skills", "Python", "SQL"])

    def test_right_aligned_dates_stay_in_place(self):
        pdf = pymupdf.open()
        page = pdf.new_page()
        for i, (job, year) in enumerate([("Analyst", "2021"), ("Intern", "Jan 2020"), ("Trainee", "2019 - Present")]):
            page.insert_text((50, 100 + i * 60), job)
            page.insert_text((450, 100 + i * 60), year)
        lines = extract_text_from_upload(Upload(pdf.tobytes())).split()
        self.assertEqual(lines[:2], ["Analyst", "2021"])

    def test_duration_wordings(self):
        self.assertEqual(skill_durations("Python (2 years), SQL: 1 year"), {"python": 2.0, "sql": 1.0})
        self.assertEqual(skill_durations("2 years of Java and 4 years of SQL"), {"java": 2.0, "sql": 4.0})

    def test_single_column_order_is_unchanged(self):
        blocks = [(50, y, 500, y + 10, str(y)) for y in (30, 10, 20)]
        self.assertEqual([b[4] for b in order_blocks(blocks, 600)], ["10", "20", "30"])

    def test_inferred_and_durations(self):
        self.assertEqual(inferred_skills({"pytorch"}), {"python": "pytorch", "machine learning": "pytorch"})
        self.assertEqual(skill_durations("3 years of Python, 6 months with Docker"), {"python": 3.0, "docker": 0.5})

    def test_inferred_skills_count_only_when_asked(self):
        job = {"required_skills": "python", "minimum_years": 0}
        resume = [{"resume_id": "a", "text": "Skills: PyTorch"}]
        for flag, expected in ((False, 0), (True, 100)):
            ranked = rank_candidates(job, resume, relevance_mode="hybrid", count_inferred=flag)
            self.assertEqual(ranked[0]["skill_coverage_score"], expected)

    def test_decision_agreement(self):
        rows = [{"status": s, "job_id": "J", "fit_score": f} for s, f in [("Hired", 80), ("Rejected", 40), ("Rejected", 90)]]
        self.assertEqual(decision_agreement(rows), {"pairs": 2, "agreement": 0.5})


class ApiTests(unittest.TestCase):
    def test_api_requires_login_and_role(self):
        from fastapi.testclient import TestClient
        original = db.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            db.DB_PATH = Path(tmp) / "api.db"
            try:
                import api
                import auth
                db.init_db()
                auth.init_auth()
                auth.create_user("viewer1", "test-password-123", "viewer")
                auth.create_user("recruiter1", "test-password-123", "recruiter")
                client = TestClient(api.app)
                body = {"job": {"title": "Analyst", "required_skills": ["sql"]},
                        "resumes": [{"resume_id": "a", "text": "Skills: SQL"}]}
                self.assertEqual(client.post("/rank", json=body).status_code, 401)
                self.assertEqual(client.post("/rank", json=body, auth=("viewer1", "test-password-123")).status_code, 403)
                reply = client.post("/rank", json=body, auth=("recruiter1", "test-password-123"))
                self.assertEqual(reply.json()[0]["matched_skills"], ["sql"])
            finally:
                db.DB_PATH = original


if __name__ == "__main__":
    unittest.main()
