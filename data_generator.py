"""Generate the expanded SYNTHETIC dataset in data/expanded/ (deterministic).

Every resume is fictional. Relevance grades come from a written rubric applied to
the facts used to generate each resume, NOT from human recruiters and NOT from
the app's parser. Scores on this data show whether the pipeline recovers those
facts from varied wording. They say nothing about real hiring validity.

Rubric per (job, resume):
    points = 0.6 * share of required skills truly held
           + 0.3 * min(true years / minimum years, 1)
           + 0.1 if a project uses at least one required skill
           + small random noise (stands in for grader disagreement)
    grade 2 if points >= 0.75, grade 1 if points >= 0.50, else 0.
    A resume holding none of the required skills is always grade 0.
"""
import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "expanded"

JOBS = [
    ("J01", "Data Analyst", "python|sql|excel|statistics", 2),
    ("J02", "Frontend Developer", "react|javascript|html|css", 2),
    ("J03", "Platform Engineer", "linux|docker|aws|networking", 3),
    ("J04", "Machine Learning Engineer", "python|machine learning|pytorch|docker", 3),
    ("J05", "Backend Developer", "java|postgresql|rest api|git", 2),
    ("J06", "Business Intelligence Analyst", "sql|power bi|excel|data visualization", 1),
    ("J07", "DevOps Engineer", "kubernetes|terraform|jenkins|linux", 4),
    ("J08", "Digital Marketing Specialist", "seo|google analytics|content writing|excel", 2),
    ("J09", "HR Executive", "recruitment|onboarding|payroll|excel", 2),
    ("J10", "Accountant", "tally|gst|bookkeeping|excel", 3),
]

# How a skill may be written. The first entry is the plain name.
WORDING = {
    "javascript": ["JavaScript", "JS"], "aws": ["AWS", "Amazon Web Services"],
    "sql": ["SQL", "Structured Query Language"], "excel": ["Excel", "MS Excel", "Microsoft Excel"],
    "power bi": ["Power BI", "PowerBI"], "kubernetes": ["Kubernetes", "K8s"],
    "postgresql": ["PostgreSQL", "Postgres"], "machine learning": ["Machine Learning", "ML"],
    "pytorch": ["PyTorch", "Py Torch"], "react": ["React", "ReactJS", "React.js"],
    "html": ["HTML", "HTML5"], "css": ["CSS", "CSS3"],
    # Deliberately phrased in ways the parser does not know, to expose its limits.
    "data visualization": ["data visualization", "building charts"],
    "recruitment": ["recruitment", "hiring"], "bookkeeping": ["bookkeeping", "maintaining ledgers"],
}

FIRST_LINES = ["Anonymous candidate {i}", "Candidate reference: {i}", "Profile {i}"]


def word(rng, skill):
    options = WORDING.get(skill, [skill.upper() if skill in {"seo", "gst"} else skill.title()])
    return options[0] if rng.random() < 0.7 else rng.choice(options)


def make_resume(rng, i, all_skills):
    target = rng.choice(JOBS)
    required = target[2].split("|")
    held = rng.sample(required, rng.choice([1, 2, 2, 3, 3, 4, 4]))
    held += rng.sample([s for s in all_skills if s not in held], rng.randint(0, 3))
    years = rng.choice([0, 0.5, 1, 1, 2, 2, 3, 3, 4, 5, 6, 8])
    project_skills = rng.sample(held, min(len(held), 2)) if rng.random() < 0.6 else []
    traits = []
    lines = [rng.choice(FIRST_LINES).format(i=f"E{i:03d}")]

    months = int(round(years * 12))
    if years == 0:
        lines.append(rng.choice(["Fresher seeking a first role.", "Recent graduate."]))
    else:
        duration = f"{months} months" if years < 1 else f"{years:g} years"
        lines.append(rng.choice([
            f"Relevant experience: {duration}",
            f"{duration} of experience in industry.",
            f"Worked for {duration} in a small team.",
        ]))

    words = [word(rng, s) for s in held]
    style = rng.choice(["list", "bullets", "sentence"])
    if style == "list":
        lines.append("Skills: " + ", ".join(words) + ".")
    elif style == "bullets":
        lines += ["Skills"] + [f"- {w}" for w in words]
    else:
        lines.append("Day to day I work with " + " and ".join(words) + ".")

    # Distractors: skills mentioned but NOT held.
    other = rng.choice([s for s in required if s not in held] or [None])
    if other and rng.random() < 0.15:
        lines.append(f"No experience with {word(rng, other)} yet.")
        traits.append("negated_skill")
    elif other and rng.random() < 0.15:
        lines.append(f"Currently planning to learn {word(rng, other)}.")
        traits.append("aspirational_skill")

    if project_skills:
        lines += ["Projects", "Built a working project using "
                  + " and ".join(word(rng, s) for s in project_skills)
                  + rng.choice([", which reduced manual work by 30%.", " and documented it for the team.",
                                " used by 50 users."])]
    if rng.random() < 0.5:
        lines += ["Education", rng.choice(["B.Tech in Computer Science, 2022", "Bachelor of Commerce, 2021",
                                           "MBA in Human Resources, 2023", "BSc Statistics, 2020"])]
    if any(w not in {word_list[0] for word_list in WORDING.values()} for w in words):
        traits.append("variant_wording")
    facts = {"held": set(held), "years": years, "project": set(project_skills)}
    return "\n".join(lines), facts, traits or ["plain"]


def grade(rng, job, facts):
    required = set(job[2].split("|"))
    share = len(required & facts["held"]) / len(required)
    if share == 0:
        return 0
    points = (0.6 * share + 0.3 * min(1.0, facts["years"] / job[3])
              + 0.1 * bool(required & facts["project"]) + rng.gauss(0, 0.04))
    return 2 if points >= 0.75 else 1 if points >= 0.50 else 0


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(count=240, seed=42):
    rng = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    all_skills = sorted({s for job in JOBS for s in job[2].split("|")})
    resumes, labels = [], []
    for i in range(1, count + 1):
        text, facts, traits = make_resume(rng, i, all_skills)
        split = "train" if i <= count * 0.7 else "validation" if i <= count * 0.85 else "test"
        resumes.append({"resume_id": f"E{i:03d}", "text": text, "split": split, "traits": "|".join(traits)})
        labels += [{"job_id": j[0], "resume_id": f"E{i:03d}", "relevance_grade": grade(rng, j, facts)} for j in JOBS]
    write("resumes.csv", resumes)
    write("relevance.csv", labels)
    write("jobs.csv", [{"job_id": j, "title": t, "required_skills": s, "minimum_years": y,
                        "description": f"{t}. Required skills: {s.replace('|', ', ')}. "
                                       f"At least {y} years relevant experience."} for j, t, s, y in JOBS])
    print(f"Wrote {len(resumes)} resumes, {len(JOBS)} jobs, {len(labels)} labels to {OUT}")


if __name__ == "__main__":
    main()
