"""Cross-validation, unseen-job test, confusion matrix, stability and error analysis.

Folds are grouped by resume, so one person's text is never in both training and
testing. Run:  python evaluation.py --data expanded
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from hiresense import DATA_DIR
from ml_ranker import EXPANDED_DIR, RankModel, load_labels, make_rows, ranking_metrics

GRADES = [0, 1, 2]
METRICS = ["mean_ndcg_at_5", "mean_precision_at_5", "mean_recall_at_5", "mean_average_precision"]
NAMES = {"skill_only": "Required-skill coverage only", "hybrid": "Hybrid 50/30/20 formula",
         "ridge_old": "Ridge, old 8 features", "ridge": "Ridge, de-duplicated features"}


def _folds(ids, k, seed):
    order = np.random.default_rng(seed).permutation(sorted(ids))
    return [set(part) for part in np.array_split(order, min(k, len(order)))]


def _old_features(row):
    text, exp, cov, prec, proj, ach = row["features"]
    return [text, row["lexical"], exp, cov, prec, row["years"], proj, ach]


def _fit_predict(train, test, labels, features=lambda r: r["features"]):
    y = [labels[(r["job_id"], r["resume_id"])] for r in train]
    return RankModel().fit([features(r) for r in train], y).predict([features(r) for r in test])


def cross_validate(data_dir=DATA_DIR, folds=5, repeats=3) -> dict:
    rows, labels = make_rows("all", data_dir), load_labels(data_dir)
    ids = {r["resume_id"] for r in rows}
    scores = {name: [] for name in NAMES}
    out_of_fold = [dict() for _ in range(repeats)]
    for repeat in range(repeats):
        for held_out in _folds(ids, folds, seed=repeat):
            train = [r for r in rows if r["resume_id"] not in held_out]
            test = [r for r in rows if r["resume_id"] in held_out]
            predictions = {
                "skill_only": [r["coverage"] for r in test],
                "hybrid": [r["baseline_score"] for r in test],
                "ridge_old": _fit_predict(train, test, labels, _old_features),
                "ridge": _fit_predict(train, test, labels),
            }
            for name, values in predictions.items():
                scores[name].append(ranking_metrics(
                    [{**r, "predicted_score": float(v)} for r, v in zip(test, values)], labels))
            for r, v in zip(test, predictions["ridge"]):
                out_of_fold[repeat][(r["job_id"], r["resume_id"])] = float(v)

    summary = [{"Model": NAMES[n], **{m: round(float(np.mean([s[m] for s in runs])), 4) for m in METRICS},
                "ndcg_std": round(float(np.std([s["mean_ndcg_at_5"] for s in runs])), 4)}
               for n, runs in scores.items()]

    # Unseen job AND unseen candidates: the hardest generalisation test here.
    unseen = []
    for job_id in sorted({r["job_id"] for r in rows}):
        fold_scores = []
        for held_out in _folds(ids, folds, seed=0):
            train = [r for r in rows if r["job_id"] != job_id and r["resume_id"] not in held_out]
            test = [r for r in rows if r["job_id"] == job_id and r["resume_id"] in held_out]
            result = ranking_metrics([{**r, "predicted_score": float(v)} for r, v in
                                      zip(test, _fit_predict(train, test, labels))], labels)
            if job_id in result["per_job_ndcg_at_5"]:
                fold_scores.append(result["per_job_ndcg_at_5"][job_id])
        if fold_scores:
            unseen.append({"Job": job_id, "NDCG@5 on unseen job": round(float(np.mean(fold_scores)), 4)})

    # Confusion matrix from out-of-fold predictions of the first repeat.
    matrix = [[0] * len(GRADES) for _ in GRADES]
    for key, value in out_of_fold[0].items():
        matrix[labels[key]][int(np.clip(round(value), 0, 2))] += 1
    total = sum(map(sum, matrix))
    per_grade = []
    for g in GRADES:
        predicted = sum(row[g] for row in matrix)
        actual = sum(matrix[g])
        per_grade.append({"Grade": g, "Actual pairs": actual,
                          "Precision": round(matrix[g][g] / predicted, 3) if predicted else 0.0,
                          "Recall": round(matrix[g][g] / actual, 3) if actual else 0.0})

    # Stability: does the ranking change when the training sample changes?
    by_job = defaultdict(list)
    for job_id, rid in out_of_fold[0]:
        by_job[job_id].append(rid)
    taus, overlaps = [], []
    for job_id, rids in by_job.items():
        for a in range(repeats):
            for b in range(a + 1, repeats):
                va = [out_of_fold[a][(job_id, r)] for r in rids]
                vb = [out_of_fold[b][(job_id, r)] for r in rids]
                taus.append(kendalltau(va, vb).statistic)
                top = [{r for _, r in sorted(zip(v, rids), key=lambda x: (-x[0], x[1]))[:5]} for v in (va, vb)]
                overlaps.append(len(top[0] & top[1]) / min(5, len(rids)))

    # Error analysis.
    errors = []
    by_trait = defaultdict(list)
    for r in rows:
        key = (r["job_id"], r["resume_id"])
        error = out_of_fold[0][key] - labels[key]
        for trait in (r["traits"] or "not recorded").split("|"):
            by_trait[trait].append(abs(error))
        errors.append({"Job": r["job_id"], "Candidate": r["resume_id"], "True grade": labels[key],
                       "Predicted": round(out_of_fold[0][key], 2),
                       "Type": "over-rated" if error > 0 else "under-rated", "abs_error": round(abs(error), 3),
                       "Skills found": ", ".join(r["matched"]), "Skills not found": ", ".join(r["missing"]),
                       "Resume text": r["text"]})
    errors.sort(key=lambda e: -e["abs_error"])

    return {
        "resumes": len(ids), "jobs": len(by_job), "pairs": total, "folds": folds, "repeats": repeats,
        "model_comparison": summary, "unseen_job": unseen, "confusion_matrix": matrix,
        "accuracy": round(sum(matrix[g][g] for g in GRADES) / total, 4),
        "always_grade_0_accuracy": round(sum(matrix[0]) / total, 4), "per_grade": per_grade,
        "stability": {"mean_kendall_tau": round(float(np.nanmean(taus)), 4) if taus else None,
                      "mean_top5_overlap": round(float(np.mean(overlaps)), 4) if overlaps else None},
        "error_by_resume_trait": sorted(
            [{"Trait": t, "Pairs": len(v), "Mean absolute error": round(float(np.mean(v)), 3)}
             for t, v in by_trait.items()], key=lambda x: -x["Mean absolute error"]),
        "worst_errors": errors[:20],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=["original", "expanded"], default="expanded")
    args = parser.parse_args()
    result = cross_validate(EXPANDED_DIR if args.data == "expanded" else DATA_DIR)
    out = Path(__file__).resolve().parent / "reports"
    out.mkdir(exist_ok=True)
    (out / f"cross_validation_{args.data}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "worst_errors"}, indent=2))


if __name__ == "__main__":
    main()
