# Viva guide

Say these in your own words. Open the file named and check that you understand it.

**What problem does it solve?** Ranking resumes against a job and showing why, so a person can review faster.

**How is the fit score calculated?** 50% text relevance, 30% experience (years / minimum, capped at 1), 20% required skills found. (`hiresense.py`, `rank_candidates`)

**What is TF-IDF?** It weighs words that are frequent in one document but rare across documents, then compares texts by cosine similarity. It matches words, not meaning.

**Why Ridge regression?** Little data and related features. Ridge shrinks coefficients to reduce overfitting, and a linear model can be explained exactly. It is used to estimate a 0/1/2 grade, then rank by it.

**What is NDCG@5?** How good the order of the top five is, giving more credit to strong matches placed higher. 1.0 is the best possible order.

**Why group cross-validation by resume?** So the same resume is never in both training and testing (data leakage).

**Which features did you remove, and why?** Lexical relevance was an exact copy of text relevance; years of experience largely repeated the experience score.

**How is a prediction explained?** Prediction = average training grade + one effect per feature (coefficient times standardised value). (`ml_ranker.py`, `explain_prediction`)

**How are passwords stored?** Never as text: a random salt and an scrypt hash. Five wrong tries lock the account for 15 minutes. (`auth.py`)

**Difference between authentication and authorization?** Who you are, against what your role allows.

**Biggest limitation?** Synthetic data graded by a rule, so results may not hold for real resumes.

**Could it be biased?** Yes. Names and contacts are removed from text matching, but other clues remain and no fairness audit was done.

**What would you do next?** Real human ratings, better skill recognition, a fairness check.

**Did you use AI help?** Answer honestly, say which parts, and show that you understand them.
