"""Supervised ranking experiment (Ridge regression) for HireSense AI v2.6.

The model learns relevance grades from training resumes only. Held-out labels
are used to report metrics, never as inputs.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from hiresense import DATA_DIR, load_csv, load_dataset, rank_candidates, ndcg_at_k

EXPANDED_DIR = DATA_DIR / "expanded"

# v2.5 used eight features. Two were redundant and are gone:
#   lexical_relevance_score: identical to text_relevance_score (correlation 1.00)
#   years_experience:        restates experience_score (correlation 0.91)
# Features that never vary in a training set are also dropped at fit time.
FEATURES = [
    "text_relevance_score",
    "experience_score",
    "skill_coverage_score",
    "skill_precision_score",
    "project_evidence_count",
    "achievement_evidence_count",
]
FEATURE_LABELS = {
    "text_relevance_score": "Wording similarity to the job",
    "experience_score": "Experience against the minimum",
    "skill_coverage_score": "Required skills found",
    "skill_precision_score": "Share of listed skills this job needs",
    "project_evidence_count": "Project evidence",
    "achievement_evidence_count": "Achievement statements",
}


class RankModel:
    """Standardise, then Ridge. Linear, so every prediction splits exactly into parts."""

    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.keep = np.flatnonzero(X.std(axis=0) > 1e-9)
        kept = X[:, self.keep]
        self.mean, self.scale = kept.mean(axis=0), kept.std(axis=0)
        self.ridge = Ridge(alpha=self.alpha).fit((kept - self.mean) / self.scale, y)
        return self

    def contributions(self, X):
        X = np.asarray(X, dtype=float)[:, self.keep]
        return (X - self.mean) / self.scale * self.ridge.coef_

    def predict(self, X):
        return self.ridge.intercept_ + self.contributions(X).sum(axis=1)


@lru_cache(maxsize=4)
def _cached_rows(data_dir: str, split: str):
    resumes, jobs, aliases = load_dataset(data_dir)
    chosen = [r for r in resumes if split == "all" or r["split"] == split]
    traits = {r["resume_id"]: r.get("traits", "") for r in chosen}
    texts = {r["resume_id"]: r["text"] for r in chosen}
    rows = []
    for job in jobs:
        for c in rank_candidates(job, chosen, aliases, relevance_mode="hybrid"):
            rows.append({
                "job_id": job["job_id"], "job_title": job["title"], "resume_id": c["resume_id"],
                "baseline_score": float(c["score"]), "coverage": float(c["skill_coverage_score"]),
                "features": [float(c.get(f) or 0.0) for f in FEATURES],
                "lexical": float(c["lexical_relevance_score"]), "years": float(c["years_experience"]),
                "matched": c["matched_skills"], "missing": c["missing_skills"],
                "traits": traits[c["resume_id"]], "text": texts[c["resume_id"]],
            })
    return tuple(rows)


def make_rows(split: str = "all", data_dir: Path | str = DATA_DIR):
    return list(_cached_rows(str(data_dir), split))


def load_labels(data_dir: Path | str = DATA_DIR) -> dict:
    return {(r["job_id"], r["resume_id"]): int(r["relevance_grade"])
            for r in load_csv("relevance.csv", data_dir)}


def ranking_metrics(rows, truth):
    by_job = defaultdict(list)
    for row in rows:
        by_job[row["job_id"]].append(row)
    per_job, precision, recall, ap = {}, [], [], []
    for job_id, candidates in by_job.items():
        ordered = sorted(candidates, key=lambda x: (-x["predicted_score"], x["resume_id"]))
        ids = [x["resume_id"] for x in ordered]
        grades = [truth.get((job_id, rid), 0) for rid in ids]
        relevant = sum(g > 0 for g in grades)
        if not relevant:
            continue  # nothing to find: ranking metrics are undefined for this job
        per_job[job_id] = round(ndcg_at_k(ids, truth, job_id, k=5), 4)
        hits = sum(g > 0 for g in grades[:5])
        precision.append(hits / min(5, len(grades)))
        recall.append(hits / relevant)
        seen, total = 0, 0.0
        for rank, g in enumerate(grades, start=1):
            if g > 0:
                seen += 1
                total += seen / rank
        ap.append(total / relevant)

    def mean(values):
        return round(float(np.mean(values)), 4) if len(values) else 0.0

    return {"per_job_ndcg_at_5": per_job, "mean_ndcg_at_5": mean(list(per_job.values())),
            "mean_precision_at_5": mean(precision), "mean_recall_at_5": mean(recall),
            "mean_average_precision": mean(ap)}


def explain_prediction(model: RankModel, features) -> dict:
    """Exact breakdown: prediction = average grade + sum of feature contributions."""
    parts = model.contributions([features])[0]
    rows = [{"Factor": FEATURE_LABELS[FEATURES[i]], "Candidate value": round(float(features[i]), 2),
             "Training average": round(float(mean), 2), "Effect on score": round(float(part), 4)}
            for i, mean, part in zip(model.keep, model.mean, parts)]
    rows.sort(key=lambda r: -abs(r["Effect on score"]))
    return {"average": float(model.ridge.intercept_), "parts": rows,
            "prediction": float(model.ridge.intercept_ + parts.sum())}


def evaluate_supervised(split: str = "test", data_dir: Path | str = DATA_DIR) -> dict[str, Any]:
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be 'validation' or 'test'.")
    train_rows, eval_rows = make_rows("train", data_dir), make_rows(split, data_dir)
    if not train_rows or not eval_rows:
        raise ValueError("Training or evaluation split contains no candidate pairs.")
    labels = load_labels(data_dir)
    y_train = np.asarray([labels[(r["job_id"], r["resume_id"])] for r in train_rows], dtype=float)
    model = RankModel().fit([r["features"] for r in train_rows], y_train)
    predictions = model.predict([r["features"] for r in eval_rows])
    ml = [{**r, "predicted_score": float(p)} for r, p in zip(eval_rows, predictions)]
    base = [{**r, "predicted_score": r["baseline_score"]} for r in eval_rows]
    used = [FEATURES[i] for i in model.keep]
    return {
        "split": split, "training_pairs": len(train_rows), "evaluation_pairs": len(eval_rows),
        "features": used, "dropped_constant_features": [f for f in FEATURES if f not in used],
        "training_label_distribution": {str(int(v)): int(np.sum(y_train == v)) for v in sorted(set(y_train))},
        "baseline": ranking_metrics(base, labels), "supervised_ridge": ranking_metrics(ml, labels),
        "predictions": [{
            "job_id": r["job_id"], "job_title": r["job_title"], "resume_id": r["resume_id"],
            "baseline_score": round(r["baseline_score"], 3), "ml_score": round(float(p), 4),
            "relevance_grade_for_evaluation_only": labels.get((r["job_id"], r["resume_id"]), 0),
        } for r, p in zip(eval_rows, predictions)],
        "explanations": {(r["job_id"], r["resume_id"]): explain_prediction(model, r["features"])
                         for r in eval_rows},
        "coefficients": {f: round(float(c), 5) for f, c in zip(used, model.ridge.coef_)},
        "limitations": [
            "The supplied data is synthetic; metrics are not evidence of real hiring validity.",
            "The model estimates relevance grades, not candidate quality or job performance.",
            "Use human review; do not use this prototype to make employment decisions.",
        ],
    }
