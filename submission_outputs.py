"""Create the four items the course pack asks for, in submission/.

    python submission_outputs.py

Writes top-five predictions, NDCG@5 per job, a parsing accuracy check and an
error analysis, for the validation and test candidate pools.
"""
import csv
import re
from collections import Counter
from pathlib import Path

from hiresense import load_dataset, ndcg_at_k, parse_resume, rank_candidates, _cosine_tfidf

OUT = Path(__file__).resolve().parent / "submission"


def keyword_overlap(job, pool):
    """The course pack's baseline: share of required skill words present."""
    required = set(job["required_skills"].split("|"))
    scored = [(r["resume_id"], len(required & set(re.findall(r"[a-z]+", r["text"].lower()))) / len(required))
              for r in pool]
    return [rid for rid, _ in sorted(scored, key=lambda x: (-x[1], x[0]))]


def tfidf_cosine(job, pool):
    scores = _cosine_tfidf(job["description"], [r["text"] for r in pool])
    return [r["resume_id"] for r, _ in sorted(zip(pool, scores), key=lambda x: (-x[1], x[0]["resume_id"]))]


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parsing_check(resumes, aliases):
    """Compare the parser with what each resume literally states."""
    rows = []
    for r in resumes:
        years = float(re.search(r"Relevant experience: (\d+(?:\.\d+)?)", r["text"]).group(1))
        line = re.search(r"Skills: (.*?)\.\s*$", r["text"], re.M).group(1)
        written = sorted(s.strip().lower() for s in line.split(","))
        parsed = parse_resume(r["text"], aliases)
        found = sorted(parsed["skills"])
        rows.append({"resume_id": r["resume_id"], "stated_years": years, "parsed_years": parsed["years_experience"],
                     "stated_skills": "|".join(written), "parsed_skills": "|".join(found),
                     "years_correct": years == parsed["years_experience"], "skills_correct": written == found})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    resumes, jobs, aliases = load_dataset()
    with (Path(__file__).resolve().parent / "data" / "relevance.csv").open(encoding="utf-8") as f:
        truth = {(r["job_id"], r["resume_id"]): int(r["relevance_grade"]) for r in csv.DictReader(f)}
    predictions, metrics, errors = [], [], []
    for split in ("validation", "test"):
        pool = [r for r in resumes if r["split"] == split]
        for job in jobs:
            jid = job["job_id"]
            ranked = rank_candidates(job, pool, aliases, relevance_mode="hybrid")
            orders = {"keyword_overlap_baseline": keyword_overlap(job, pool),
                      "tfidf_cosine": tfidf_cosine(job, pool),
                      "final_hybrid_50_30_20": [c["resume_id"] for c in ranked],
                      "hybrid_tuned_10_10_80": [c["resume_id"] for c in rank_candidates(
                          job, pool, aliases, (0.1, 0.1, 0.8), relevance_mode="hybrid")]}
            for method, ids in orders.items():
                metrics.append({"split": split, "job_id": jid, "method": method,
                                "ndcg_at_5": round(ndcg_at_k(ids, truth, jid, k=5), 4)})
            ideal = sorted((truth[jid, r["resume_id"]] for r in pool), reverse=True)
            for rank, c in enumerate(ranked[:5], 1):
                grade = truth[jid, c["resume_id"]]
                predictions.append({"split": split, "job_id": jid, "job_title": job["title"], "rank": rank,
                                    "resume_id": c["resume_id"], "fit_score": c["score"],
                                    "matched_skills": "|".join(c["matched_skills"]),
                                    "missing_skills": "|".join(c["missing_skills"]),
                                    "years_experience": c["years_experience"], "explanation": c["explanation"]})
                if grade != ideal[rank - 1]:
                    errors.append((split, jid, rank, c, grade, ideal[rank - 1], job["minimum_years"]))
    parsing = parsing_check(resumes, aliases)
    write_csv("predictions_top5.csv", predictions)
    write_csv("metrics_ndcg_at_5.csv", metrics)
    write_csv("parsing_check.csv", parsing)

    means = {}
    for m in metrics:
        means.setdefault((m["split"], m["method"]), []).append(m["ndcg_at_5"])
    text = ["# Error analysis", "", "## Mean NDCG@5", "", "| Split | Method | NDCG@5 |", "|---|---|---|"]
    text += [f"| {s} | {m} | {sum(v) / len(v):.4f} |" for (s, m), v in means.items()]
    text += ["", "## Parsing check", "",
             f"Years read correctly: {sum(p['years_correct'] for p in parsing)} of {len(parsing)}. "
             f"Skill lists read exactly: {sum(p['skills_correct'] for p in parsing)} of {len(parsing)}.",
             "This compares the parser with the written lines. These resumes have a very simple format, "
             "so it does not show accuracy on real resumes.",
             "", "## Positions where the final ranking differs from the best order", "",
             "| Split | Job | Rank | Candidate | Given grade | Best possible here | Years / minimum | Missing skills |",
             "|---|---|---|---|---|---|---|---|"]
    text += [f"| {s} | {j} | {rank} | {c['resume_id']} | {g} | {best} | {c['years_experience']:g} / {mn} | "
             f"{', '.join(c['missing_skills']) or 'none'} |" for s, j, rank, c, g, best, mn in errors]
    higher = sum(g < best for *_, g, best, _ in errors)
    text += ["", f"{len(errors)} positions differ; in {higher} a weaker candidate took a place a stronger one deserved.",
             "", "The formula adds experience and skill coverage separately, so long experience can lift a candidate "
             "who has fewer required skills above one the rubric grades higher. The pools hold only 6 candidates, "
             "so one swap changes NDCG@5 a lot."]
    counts = Counter(truth.values())
    text += ["", "## Note on the labels", "",
             f"The pack's rubric describes grades 0 to 3, but the labels contain only {dict(sorted(counts.items()))} "
             "(grade: number of pairs), because no candidate here meets the grade 3 condition.",
             "", "The labels come from this rule, which depends mostly on skill coverage. That is why the simple "
             "keyword baseline and the coverage-heavy tuned weights score highest, above the default 50/30/20 formula."]
    (OUT / "error_analysis.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
