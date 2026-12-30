"""Collect blind human ratings and compare them with the models.

    python rating_kit.py export                      -> ratings_to_fill.csv
    python rating_kit.py score rater1.csv rater2.csv ...

Raters see the job and a fictional resume, never a model score. They fill the
"rating" column: 0 = not a match, 1 = partial match, 2 = strong match.
"""
import argparse
import csv
import random
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from ml_ranker import EXPANDED_DIR, RankModel, load_labels, make_rows
from hiresense import load_dataset


def export(path="ratings_to_fill.csv", count=50, seed=7):
    resumes, jobs, _ = load_dataset(EXPANDED_DIR)
    texts = {r["resume_id"]: r["text"] for r in resumes}
    by_job = {j["job_id"]: j for j in jobs}
    labels, rng = load_labels(EXPANDED_DIR), random.Random(seed)
    # Take similar numbers of each rubric grade, so the file is not almost all zeros.
    pairs = []
    for grade, wanted in zip((0, 1, 2), (count - 2 * (count // 3), count // 3, count // 3)):
        pairs += rng.sample(sorted(k for k, v in labels.items() if v == grade), wanted)
    rng.shuffle(pairs)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["job_id", "resume_id", "job_title", "required_skills", "minimum_years", "resume_text", "rating"])
        for job_id, rid in pairs:
            job = by_job[job_id]
            writer.writerow([job_id, rid, job["title"], job["required_skills"].replace("|", ", "),
                             job["minimum_years"], texts[rid], ""])
    print(f"Wrote {len(pairs)} pairs to {path}")


def read_ratings(path):
    ratings = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            value = row["rating"].strip()
            if value not in {"0", "1", "2"}:
                raise SystemExit(f"{path}, row {line}: rating must be 0, 1 or 2, got '{value}'")
            ratings[(row["job_id"], row["resume_id"])] = int(value)
    return ratings


def score(paths):
    raters = [read_ratings(p) for p in paths]
    keys = sorted(set.intersection(*(set(r) for r in raters)))
    if not keys:
        raise SystemExit("The files have no pairs in common.")
    human = np.array([np.median([r[k] for r in raters]) for k in keys])
    result = {"pairs": len(keys), "raters": len(raters)}
    kappas = [cohen_kappa_score([a[k] for k in keys], [b[k] for k in keys], weights="quadratic", labels=[0, 1, 2])
              for a, b in combinations(raters, 2)]
    if kappas:
        result["rater_agreement_weighted_kappa"] = round(float(np.mean(kappas)), 3)

    rows, labels = make_rows("all", EXPANDED_DIR), load_labels(EXPANDED_DIR)
    index = {(r["job_id"], r["resume_id"]): r for r in rows}
    rated = {rid for _, rid in keys}
    train = [r for r in rows if r["resume_id"] not in rated]  # no rated resume is used for training
    model = RankModel().fit([r["features"] for r in train], [labels[(r["job_id"], r["resume_id"])] for r in train])
    columns = {"written_rubric": [labels[k] for k in keys],
               "hybrid_formula": [index[k]["baseline_score"] for k in keys],
               "ridge_model": model.predict([index[k]["features"] for k in keys])}
    result["rank_correlation_with_humans"] = {n: round(float(spearmanr(human, v).statistic), 3)
                                              for n, v in columns.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "score"])
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    if args.command == "export":
        export()
    else:
        if not args.files:
            parser.error("give at least one filled ratings file")
        for key, value in score(args.files).items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
