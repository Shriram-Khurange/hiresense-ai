"""Regression tests for the HireSense ranking and parsing engine."""
import unittest
from hiresense import extract_skills, extract_years, parse_resume, rank_candidates, extract_text_from_upload, _ranking_text


class ParsingTests(unittest.TestCase):
    def test_experience_patterns(self):
        self.assertEqual(extract_years("Relevant experience: 3.5 years"), 3.5)
        self.assertEqual(extract_years("5+ years of professional experience"), 5.0)
        self.assertEqual(extract_years("Worked for 2 years"), 2.0)
        self.assertEqual(extract_years("Graduated in 2022"), 0.0)

    def test_aliases_and_phrase_skills(self):
        skills = extract_skills("Built apps with ReactJS, JS, Amazon Web Services and Postgre SQL", {
            "reactjs": "react", "js": "javascript", "amazon web services": "aws", "postgre sql": "postgresql"
        })
        self.assertTrue({"react", "javascript", "aws", "postgresql"}.issubset(set(skills)))

    def test_contact_extraction(self):
        parsed = parse_resume("Email: test@example.com\nPhone: +1 202 555 0123\nExperience: 4 years")
        self.assertEqual(parsed["years_experience"], 4.0)
        self.assertEqual(parsed["email"], "test@example.com")
        self.assertIsNotNone(parsed["phone"])


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.job = {"title": "Data Analyst", "description": "Data analyst Python SQL Excel statistics", "required_skills": "python|sql", "minimum_years": "2"}

    def test_extra_skills_do_not_reduce_required_coverage(self):
        basic = {"resume_id": "A", "text": "Experience: 2 years\nSkills: Python, SQL"}
        extra = {"resume_id": "B", "text": "Experience: 2 years\nSkills: Python, SQL, Docker, AWS, React"}
        ranked = rank_candidates(self.job, [basic, extra], {}, weights=(0, 0, 1))
        scores = {r["resume_id"]: r["score"] for r in ranked}
        self.assertEqual(scores["A"], 100.0)
        self.assertEqual(scores["B"], 100.0)
        self.assertEqual(next(r for r in ranked if r["resume_id"] == "B")["skill_jaccard_score"], 40.0)

    def test_missing_required_skill_is_explained(self):
        resume = {"resume_id": "C", "text": "Experience: 1 year\nSkills: Python"}
        result = rank_candidates(self.job, [resume])[0]
        self.assertEqual(result["matched_skills"], ["python"])
        self.assertEqual(result["missing_skills"], ["sql"])
        self.assertEqual(result["skill_coverage_score"], 50.0)
        self.assertIn("sql", result["explanation"])

    def test_job_required_skill_alias_is_normalized(self):
        job = dict(self.job, required_skills="python|structured query language")
        resume = {"resume_id": "A", "text": "Experience: 2 years\\nSkills: Python, SQL"}
        ranked = rank_candidates(job, [resume], {"structured query language": "sql"}, weights=(0, 0, 1))
        self.assertEqual(ranked[0]["score"], 100.0)

    def test_weight_validation(self):
        with self.assertRaises(ValueError):
            rank_candidates(self.job, [], {}, weights=(0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            rank_candidates(self.job, [], {}, weights=(-0.1, 0.5, 0.6))

    def test_ranking_text_preserves_short_resume_sections_and_titles(self):
        text = """Priya Nair
Data Analyst
PROFILE
Analyst with 3 years of experience turning business data into clear decisions.
SKILLS
SQL, Excel, Python, Statistics
EXPERIENCE
Built sales dashboards and automated reporting.
"""
        cleaned = _ranking_text(text)
        for expected in ("Data Analyst", "PROFILE", "Python", "automated reporting"):
            self.assertIn(expected, cleaned)
        self.assertGreater(len(cleaned), 100)

    def test_required_skills_contribute_to_text_relevance_when_description_is_blank(self):
        job = {
            "title": "Data Analyst",
            "description": "",
            "required_skills": "python|sql",
            "minimum_years": "2",
        }
        resume = {
            "resume_id": "MATCH",
            "text": "Data Analyst\\nExperience: 2 years\\nSkills: Python, SQL",
        }
        result = rank_candidates(job, [resume])[0]
        self.assertGreater(result["text_relevance_score"], 0.0)

    def test_generic_description_does_not_hide_title_and_required_skills(self):
        job = {
            "title": "Data Analyst",
            "description": "Build reliable systems and collaborate with teams.",
            "required_skills": "python|sql",
            "minimum_years": "2",
        }
        resume = {
            "resume_id": "MATCH",
            "text": "Data Analyst\\nExperience: 2 years\\nSkills: Python, SQL",
        }
        result = rank_candidates(job, [resume])[0]
        self.assertGreater(result["text_relevance_score"], 0.0)

    def test_resume_text_relevance_is_not_zero_for_matching_resume(self):
        resume = {"resume_id": "P", "text": """Priya Nair
Data Analyst
PROFILE
Analyst with 3 years of experience turning business data into clear decisions.
SKILLS
SQL, Excel, Python, Statistics
EXPERIENCE
Built sales dashboards and automated reporting.
"""}
        result = rank_candidates(self.job, [resume])[0]
        self.assertGreater(result["text_relevance_score"], 0.0)

    def test_contextual_phrase_matching_recognizes_related_work_descriptions(self):
        job = {
            "title": "Data Analyst",
            "description": "Create data visualizations and dashboards for business analysis",
            "required_skills": "python|sql",
            "minimum_years": "1",
        }
        resume = {
            "resume_id": "CONTEXT",
            "text": "Experience: 1 year\nUsed Python and SQL. Built interactive charts and automated reports to analyze business data.",
        }
        result = rank_candidates(job, [resume])[0]
        self.assertGreater(result["text_relevance_score"], 0.0)
        self.assertEqual(result["score_method"], "Hybrid lexical/contextual relevance + experience + required-skill coverage")

    def test_contextual_matching_is_deterministic(self):
        resume = {"resume_id": "A", "text": "Built dashboards and charts for reporting."}
        first = rank_candidates(self.job, [resume])[0]["text_relevance_score"]
        second = rank_candidates(self.job, [resume])[0]["text_relevance_score"]
        self.assertEqual(first, second)

    def test_name_and_contact_invariance(self):
        original = {"resume_id": "A", "text": "Anonymous candidate A\nExperience: 3 years\nSkills: Python, SQL"}
        changed = {"resume_id": "A", "text": "Name: Different Person\nEmail: person@example.com\nPhone: +1 202 555 0101\nExperience: 3 years\nSkills: Python, SQL"}
        a = rank_candidates(self.job, [original])[0]
        b = rank_candidates(self.job, [changed])[0]
        self.assertEqual(a["score"], b["score"])
        self.assertEqual(a["matched_skills"], b["matched_skills"])


class UploadExtractionTests(unittest.TestCase):
    class FakeUpload:
        def __init__(self, name, content):
            self.name = name
            self._content = content
        def getvalue(self):
            return self._content

    def test_txt_extraction_reports_quality_and_keeps_legacy_return(self):
        upload = self.FakeUpload("candidate.txt", b"Experience: 3 years\\nSkills: Python, SQL. " + b"Project details. " * 8)
        text = extract_text_from_upload(upload)
        self.assertIsInstance(text, str)
        extracted, metadata = extract_text_from_upload(upload, return_metadata=True)
        self.assertEqual(text, extracted)
        self.assertEqual(metadata["status"], "ok")
        self.assertGreater(metadata["characters"], 80)

    def test_low_text_is_flagged_instead_of_looking_like_a_valid_resume(self):
        upload = self.FakeUpload("empty.txt", b"Name")
        text, metadata = extract_text_from_upload(upload, return_metadata=True)
        self.assertEqual(text, "Name")
        self.assertEqual(metadata["status"], "low text")
        self.assertGreaterEqual(len(metadata["message"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class ProfileIntelligenceTests(unittest.TestCase):
    def test_project_and_experience_sections_are_extracted(self):
        from hiresense import analyze_resume_profile
        text = '''PROJECTS\nBuilt a sales dashboard using Python and SQL for monthly reporting.\nEXPERIENCE\nData Analyst Intern at ABC, automated weekly reports.\n'''
        profile = analyze_resume_profile(text)
        self.assertTrue(profile['projects'])
        self.assertTrue(profile['experience_evidence'])

    def test_measurable_achievement_evidence_is_detected(self):
        from hiresense import analyze_resume_profile
        profile = analyze_resume_profile('ACHIEVEMENTS\nReduced report generation time by 35% through Python automation.')
        self.assertTrue(profile['achievement_evidence'])
        self.assertIn('35%', profile['achievement_evidence'][0])

    def test_education_and_certification_evidence_are_extracted(self):
        from hiresense import analyze_resume_profile
        profile = analyze_resume_profile('EDUCATION\nBachelor of Computer Science, 2024\nCERTIFICATIONS\nAWS Certified Cloud Practitioner')
        self.assertTrue(profile['education_evidence'])
        self.assertTrue(profile['certification_evidence'])

    def test_ranking_includes_profile_intelligence_without_changing_score_formula(self):
        from hiresense import analyze_resume_profile
        job = {'title':'Data Analyst','description':'Python SQL data analysis','required_skills':'python|sql','minimum_years':'2'}
        resume = {'resume_id':'A','text':'Data Analyst\nExperience: 2 years\nSkills: Python SQL\nPROJECTS\nBuilt a Python dashboard for sales analysis.'}
        result = rank_candidates(job, [resume])[0]
        self.assertIn('profile_analysis', result)
        self.assertEqual(result['project_evidence_count'], len(result['profile_analysis']['projects']))
        expected = 100 * (0.50 * result['text_relevance_score']/100 + 0.30 * result['experience_score']/100 + 0.20 * result['skill_coverage_score']/100)
        self.assertAlmostEqual(result['score'], round(expected, 2), delta=0.02)

class RecruitmentDatabaseTests(unittest.TestCase):
    def test_local_recruitment_crud_workflow(self):
        import tempfile
        from pathlib import Path
        import recruitment_db as db
        original_path = db.DB_PATH
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db.DB_PATH = Path(tmp) / 'test_hiresense.sqlite3'
                db.init_db()
                db.save_job('TEST-01', 'QA Analyst', 'Test role', 'python|sql', 1)
                jobs = db.list_jobs()
                self.assertEqual(jobs[0]['title'], 'QA Analyst')
                db.save_candidate('candidate-a', 'Candidate A', 'TEST-01', 82.5, 'python', 'sql', 2)
                candidates = db.list_candidates('TEST-01')
                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0]['status'], 'New')
                db.update_candidate(candidates[0]['id'], 'Interview', 'Strong communication', '2026-12-22 10:00', 'Good fundamentals')
                updated = db.list_candidates('TEST-01')[0]
                self.assertEqual(updated['status'], 'Interview')
                self.assertEqual(updated['interviewer_feedback'], 'Good fundamentals')
                db.delete_job('TEST-01')
                self.assertEqual(db.list_jobs(), [])
                self.assertEqual(db.list_candidates(), [])
        finally:
            db.DB_PATH = original_path


class JobIntelligenceTests(unittest.TestCase):
    def test_job_description_analysis_extracts_skills_and_experience(self):
        from hiresense import analyze_job_description
        result = analyze_job_description(
            "Data Analyst with 2 years of experience. Required: Python, SQL and Excel.",
            {}
        )
        self.assertEqual(result["explicit_experience_years"], 2.0)
        self.assertTrue({"python", "sql", "excel"}.issubset(set(result["detected_skills"])))
        self.assertGreater(result["word_count"], 5)


class InterviewScorecardTests(unittest.TestCase):
    def test_interview_scorecard_is_saved_and_validated(self):
        import tempfile
        from pathlib import Path
        import recruitment_db as db
        original_path = db.DB_PATH
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db.DB_PATH = Path(tmp) / 'scorecard.sqlite3'
                db.init_db()
                db.save_job('SC-01', 'Analyst', 'Role', 'python|sql', 1)
                db.save_candidate('candidate-1', 'Candidate 1', 'SC-01', 80, 'python', 'sql', 2)
                candidate = db.list_candidates('SC-01')[0]
                average = db.save_scorecard(candidate['id'], {
                    'role_knowledge': 4, 'problem_solving': 5, 'communication': 3
                }, 'Explained a clear project example.')
                self.assertEqual(average, 4.0)
                updated = db.list_candidates('SC-01')[0]
                self.assertEqual(updated['scorecard_score'], 4.0)
                self.assertIn('problem_solving', updated['scorecard_json'])
                with self.assertRaises(ValueError):
                    db.save_scorecard(candidate['id'], {'communication': 6})
        finally:
            db.DB_PATH = original_path


class TalentPoolInsightsTests(unittest.TestCase):
    def test_skill_gap_report_counts_coverage_and_missing_candidates(self):
        from hiresense import build_skill_gap_report
        report = build_skill_gap_report([
            {"resume_id": "A", "matched_skills": ["python"], "missing_skills": ["sql"]},
            {"resume_id": "B", "matched_skills": ["python", "sql"], "missing_skills": []},
            {"resume_id": "C", "matched_skills": [], "missing_skills": ["python", "sql"]},
        ])
        self.assertEqual(report["candidate_count"], 3)
        self.assertEqual(report["skill_count"], 2)
        by_skill = {x["Required skill"]: x for x in report["summary"]}
        self.assertEqual(by_skill["python"]["Candidates with detected skill"], 2)
        self.assertEqual(by_skill["python"]["Coverage rate (%)"], 66.7)
        self.assertEqual(by_skill["sql"]["Candidates to review"], "A, C")
        self.assertEqual(report["matrix"][0]["python"], "Detected")
        self.assertEqual(report["matrix"][0]["sql"], "Not detected")

    def test_skill_gap_report_handles_empty_candidate_pool(self):
        from hiresense import build_skill_gap_report
        report = build_skill_gap_report([])
        self.assertEqual(report["candidate_count"], 0)
        self.assertEqual(report["summary"], [])
        self.assertEqual(report["matrix"], [])

class CandidateMatchLabTests(unittest.TestCase):
    def setUp(self):
        from hiresense import build_candidate_match_brief, generate_interview_kit
        self.build_brief = build_candidate_match_brief
        self.generate_kit = generate_interview_kit
        self.job = {
            'job_id': 'TEST', 'title': 'Data Analyst',
            'required_skills': 'python|sql|excel', 'minimum_years': 2,
            'description': 'Analyse datasets and build dashboards.'
        }
        self.resume = {
            'resume_id': 'CAND-1',
            'text': 'Relevant experience: 3 years\nSkills: Python and SQL\nProjects\nBuilt a sales dashboard using Python.'
        }

    def test_match_brief_reports_evidence_and_gaps(self):
        brief = self.build_brief(self.job, self.resume, {})
        statuses = {row['Requirement']: row['Status'] for row in brief['requirements']}
        self.assertEqual(statuses['python'], 'Evidence found')
        self.assertEqual(statuses['sql'], 'Evidence found')
        self.assertEqual(statuses['excel'], 'Not detected')
        self.assertEqual(statuses['Experience: 2+ years'], 'Meets stated duration')
        self.assertEqual(brief['missing_skills'], ['excel'])

    def test_interview_kit_is_job_related_and_has_evidence_guidance(self):
        brief = self.build_brief(self.job, self.resume, {})
        kit = self.generate_kit(self.job, brief)
        self.assertTrue(any(row['Focus'] == 'Validate excel' for row in kit))
        self.assertTrue(all(row['Interview question'] and row['Evidence to listen for'] for row in kit))
        self.assertLessEqual(len(kit), 10)

    def test_match_brief_handles_empty_resume_text(self):
        brief = self.build_brief(self.job, {'resume_id': 'EMPTY', 'text': ''}, {})
        self.assertEqual(set(brief['missing_skills']), {'python', 'sql', 'excel'})
        self.assertEqual(brief['experience_years'], 0.0)


class SemanticEngineIntegrationTests(unittest.TestCase):
    def test_hybrid_mode_reports_lexical_backend_and_embedding_field(self):
        from hiresense import rank_candidates
        job = {"title": "Data Analyst", "description": "Python SQL analytics",
               "required_skills": "python|sql", "minimum_years": 1}
        resume = {"resume_id": "SEM-1", "text": "Experience: 2 years\\nSkills: Python SQL"}
        result = rank_candidates(job, [resume], relevance_mode="hybrid")[0]
        self.assertIsNone(result["embedding_similarity_score"])
        self.assertGreaterEqual(result["lexical_relevance_score"], 0)
        self.assertIn("TF-IDF", result["relevance_backend"])

    def test_invalid_relevance_mode_is_rejected(self):
        from hiresense import rank_candidates
        with self.assertRaises(ValueError):
            rank_candidates({"title": "Analyst"}, [], relevance_mode="unknown")
