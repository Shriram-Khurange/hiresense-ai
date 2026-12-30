import unittest

from hiresense import (_ranking_text, draft_outreach, extract_skills, load_dataset,
                       rank_candidates, similar_candidates)

ALIASES = load_dataset()[2]


class V28Tests(unittest.TestCase):
    def test_google_cloud_is_gcp(self):
        self.assertEqual(extract_skills("Skills: Google Cloud", ALIASES), ["gcp"])

    def test_partial_credit_is_optional(self):
        job = {"required_skills": "vue", "minimum_years": 0}
        resume = [{"resume_id": "a", "text": "Skills: React"}]
        plain = rank_candidates(job, resume, ALIASES, relevance_mode="hybrid")[0]
        partial = rank_candidates(job, resume, ALIASES, relevance_mode="hybrid", related_credit=0.7)[0]
        self.assertEqual(plain["skill_coverage_score"], 0)
        self.assertEqual(partial["skill_coverage_score"], 70)
        self.assertEqual(partial["related_skills"], {"vue": "react"})

    def test_personal_details_removed_but_experience_kept(self):
        text = _ranking_text("Gender: female\nB.Tech, 2022\nlinkedin.com/in/asha-k\n3 years of experience in Python")
        for hidden in ("female", "2022", "asha"):
            self.assertNotIn(hidden, text)
        self.assertIn("3 years of experience in Python", text)

    def test_similar_candidates(self):
        pool = [{"resume_id": i, "text": t} for i, t in
                [("a", "Python SQL dashboards"), ("b", "Python SQL reports"), ("c", "React CSS pages")]]
        self.assertEqual(similar_candidates("a", pool)[0]["resume_id"], "b")

    def test_outreach_draft(self):
        mail = draft_outreach({"title": "Data Analyst"}, ["sql"], [])
        self.assertIn("Data Analyst", mail)
        self.assertIn("sql", mail)


if __name__ == "__main__":
    unittest.main()
