import unittest

from hiresense import extract_skills, load_dataset

ALIASES = load_dataset()[2]


class NotHeldSkillTests(unittest.TestCase):
    def test_skills_not_held_are_ignored(self):
        cases = {
            "No experience with Docker yet.": [],
            "No prior knowledge of Docker or AWS.": [],
            "Currently planning to learn Kubernetes.": [],
            "I am learning React.": [],
            "Not familiar with SQL, but strong in Python.": ["python"],
            "Never worked with Java. Daily user of Linux.": ["linux"],
            "No experience with AWS\nSkills: Docker": ["docker"],
            "Planning to learn Go. Skills: SQL": ["sql"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_skills(text, ALIASES), expected)

    def test_skills_held_are_still_found(self):
        cases = {
            "Machine learning with Python": ["machine learning", "python"],
            "No experience with AWS. Built AWS pipelines at university.": ["aws"],
            "Skills: Deep Learning, PyTorch": ["deep learning", "pytorch"],
            "Built an e-learning platform in React": ["react"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_skills(text, ALIASES), expected)


if __name__ == "__main__":
    unittest.main()
