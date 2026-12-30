import io, tempfile, unittest
from pathlib import Path

import pymupdf
from docx import Document

import recruitment_db as db
from hiresense import (analyze_resume_profile, build_candidate_match_brief, extract_skills,
                       extract_text_from_upload, extract_years, load_dataset)

ALIASES = load_dataset()[2]
LINES = ["Skills", "Python", "SQL", "Experience: 3 years"]


class Upload:
    def __init__(self, name, data):
        self.name, self.data = name, data

    def getvalue(self):
        return self.data


class AccuracyTests(unittest.TestCase):
    def test_docx_keeps_line_breaks(self):
        doc, buf = Document(), io.BytesIO()
        for line in LINES:
            doc.add_paragraph(line)
        doc.save(buf)
        text = extract_text_from_upload(Upload("a.docx", buf.getvalue()))
        self.assertEqual(text.splitlines(), LINES)
        self.assertEqual(extract_skills(text), ["python", "sql"])

    def test_multi_page_pdf_keeps_page_breaks(self):
        pdf = pymupdf.open()
        for word in ("SQL", "Python"):
            pdf.new_page().insert_text((50, 60), "Project work and skills used on this page: " + word)
        text = extract_text_from_upload(Upload("a.pdf", pdf.tobytes()))
        self.assertEqual(extract_skills(text), ["python", "sql"])

    def test_word_count(self):
        profile = analyze_resume_profile("Developed Python applications for many users. " * 40)
        self.assertEqual(profile["word_count_estimate"], 240)

    def test_skills(self):
        cases = {
            "Expert in C++ and C#": ["c#", "c++"],
            "Skills: C, Python": ["c", "python"],
            "Eager to go the extra mile": [],
            "Skills: Go, SQL": ["go", "sql"],
            "- Go\n- C": ["c", "go"],
            "Built services in Golang": ["go"],
            "Built apps with React.js": ["react"],
            "Skills: JS, HTML5, CSS3": ["css", "html", "javascript"],
            "I excel at teamwork": [],
            "Skills: MS Excel": ["excel"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_skills(text, ALIASES), expected)

    def test_experience(self):
        cases = {
            "3+ years of experience": 3, "Experience: 6 months": 0.5,
            "5 years' experience": 5, "4 yrs experience": 4,
            "2 years 6 months of experience": 2.5,
            "4 years of Python experience": 4,
            "Experience: 2019 - 2021": 0, "3 year degree course": 0,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_years(text), expected)

    def test_match_brief_finds_alias(self):
        brief = build_candidate_match_brief({"required_skills": "javascript"}, {"text": "Skills: JS"}, ALIASES)
        self.assertEqual(brief["requirements"][0]["Status"], "Evidence found")

    def test_same_file_name_different_people(self):
        self.assertNotEqual(db.candidate_key_for("resume", "Asha, Python"),
                            db.candidate_key_for("resume", "Ravi, SQL"))

    def test_scorecard_does_not_replace_feedback(self):
        original = db.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            try:
                db.DB_PATH = Path(tmp) / "t.db"
                db.init_db()
                db.save_job("J", "Job", "", "python", 0)
                db.save_candidate("k", "k", "J", 50, "", "", 1)
                cid = db.list_candidates()[0]["id"]
                db.update_candidate(cid, "Interview", feedback="Panel feedback")
                db.save_scorecard(cid, {"communication": 4}, "Scorecard evidence")
                row = db.list_candidates()[0]
                self.assertEqual(row["interviewer_feedback"], "Panel feedback")
                self.assertEqual(row["scorecard_notes"], "Scorecard evidence")
            finally:
                db.DB_PATH = original


if __name__ == "__main__":
    unittest.main()
