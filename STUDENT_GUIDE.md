# Internship Project: Step-by-Step Implementation Guide

## Project title
**HireSense AI — Resume Parsing and Intelligent Candidate Ranking System**

## Step 1 — Understand the problem
Traditional keyword filters can miss relevant skills when candidates use aliases or different wording. The project converts resume text into structured information and compares it with a job description. The supplied data is fictional and intended for learning.

## Step 2 — Inspect the data
Read `data/resumes.csv`, `data/jobs.csv`, `data/relevance.csv`, and `data/skill_aliases.csv`. The dataset has 30 anonymous resumes, four jobs, 120 relevance labels, and train/validation/test splits. A candidate's job pairs stay in the same split.

## Step 3 — Establish a baseline
Run `python baseline.py`. This executes simple required-keyword overlap and writes `rankings.csv` and `metrics.json`. It is the reference model to compare with.

## Step 4 — Parse resumes
`parse_resume()` extracts years of experience, supported skills, email and phone. Contact fields are for parser demonstration only; email/phone strings and clearly labelled/first-line display-name fields are excluded from text similarity. This is not full PII removal. The skill parser maps aliases to canonical labels using `data/skill_aliases.csv`.

## Step 5 — Normalize skills
For example, the alias table maps `JS` to `javascript`, `ReactJS` to `react`, `Amazon Web Services` to `aws`, and `Structured Query Language` to `sql`. This avoids treating known aliases as unrelated strings.

## Step 6 — Build job-specific features
For each job, read its required skill set and minimum years. For each resume, extract detected skills and experience. Calculate:
- TF-IDF cosine similarity between the job description and sanitized resume text.
- Experience ratio, capped at 1.0.
- Required-skill coverage: matched required skills divided by all required skills. Extra skills do not reduce this component. A Jaccard diagnostic is also reported but is not used in the fit score.

## Step 7 — Calculate the fit score
The updated default configuration uses 50% TF-IDF lexical relevance, 30% experience and 20% required-skill coverage. TF-IDF is not true semantic understanding. The optional 10/10/80 configuration was selected by trying weights on validation only. Do not describe the tuned weights as universally better: this small synthetic dataset is not representative of hiring in general.

## Step 8 — Explain each ranking
The explanation lists matched required skills, missing required skills, extracted years and the job's minimum years. The system must not invent accomplishments or infer protected characteristics.

## Step 9 — Evaluate correctly
Run:
```bash
python evaluate_model.py --split validation --model brief
python evaluate_model.py --split test --model brief
python evaluate_model.py --split validation --model tuned
python evaluate_model.py --split test --model tuned
```
Use validation for model/weight selection. Freeze the selected configuration before final test reporting. NDCG@5 measures the ordering of graded relevance labels within the candidate pool for each job. Labels are used only for evaluation, never as ranking inputs.

## Step 10 — Test invariance
Run `python test_invariance.py`. It changes a synthetic display name and adds email/phone-like text, then checks that the score and skill matches do not change. This is a basic software test, not a full fairness audit.

## Step 11 — Launch the dashboard
```bash
python -m venv .venv
.venv\\Scripts\\activate        # Windows PowerShell
pip install -r requirements.txt
streamlit run app.py
```
Use the Overview, Rank Candidates, Upload Resumes, Resume Parser, Model Evaluation and About & Methodology sections.

## Step 12 — Prepare the internship presentation
Explain the problem, dataset, preprocessing, alias normalization, formulas, architecture, dashboard, baseline comparison, NDCG@5, invariance test, limitations and future scope. Show one real run from your local application. Do not claim OCR/NER/LLM/knowledge-graph features are implemented unless you separately build and test them.

## Suggested viva questions
1. Why is resume parsing an NLP problem?
2. What is the difference between keyword matching and TF-IDF?
3. What does cosine similarity measure?
4. Why do we normalize skill aliases?
5. What is Jaccard similarity?
6. Why cap the experience score at 1?
7. What is NDCG@5 and why is it suitable for ranking?
8. Why must test labels not be used for model tuning?
9. What is the purpose of removing contact information before ranking?
10. What are the limitations of a small synthetic dataset?


## Step 13 — Supervised ML Ranking Lab (v2.4)
The new ML Lab trains a Ridge regression model using only the 72 labelled training pairs in the supplied dataset. It learns from eight transparent features and is evaluated on the separate validation or test split. Run `python evaluate_ml_ranker.py --split validation` while exploring and reserve `--split test` for final reporting after choices are frozen. The dashboard compares NDCG@5, Precision@5, Recall@5 and MAP against the existing hybrid ranking method.

In your viva, explain why a supervised model needs relevance labels, why the scaler is fitted only on training data, how held-out labels are kept out of model inputs, and why strong scores on a tiny synthetic dataset do not prove real-world performance.
