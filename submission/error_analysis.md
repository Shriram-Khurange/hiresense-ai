# Error analysis

## Mean NDCG@5

| Split | Method | NDCG@5 |
|---|---|---|
| validation | keyword_overlap_baseline | 1.0000 |
| validation | tfidf_cosine | 1.0000 |
| validation | final_hybrid_50_30_20 | 0.8827 |
| validation | hybrid_tuned_10_10_80 | 1.0000 |
| test | keyword_overlap_baseline | 1.0000 |
| test | tfidf_cosine | 0.8203 |
| test | final_hybrid_50_30_20 | 0.9496 |
| test | hybrid_tuned_10_10_80 | 1.0000 |

## Parsing check

Years read correctly: 30 of 30. Skill lists read exactly: 30 of 30.
This compares the parser with the written lines. These resumes have a very simple format, so it does not show accuracy on real resumes.

## Positions where the final ranking differs from the best order

| Split | Job | Rank | Candidate | Given grade | Best possible here | Years / minimum | Missing skills |
|---|---|---|---|---|---|---|---|
| validation | J1 | 3 | R020 | 0 | 1 | 3 / 2 | python, sql, statistics |
| validation | J4 | 3 | R021 | 0 | 1 | 7 / 3 | docker, sql, statistics |
| test | J1 | 4 | R030 | 0 | 1 | 6 / 2 | excel, python, sql |
| test | J2 | 3 | R028 | 0 | 1 | 4 / 2 | html, javascript, react |
| test | J2 | 5 | R025 | 1 | 0 | 0 / 2 | css, javascript |
| test | J4 | 4 | R026 | 0 | 1 | 6 / 3 | docker, sql, statistics |

6 positions differ; in 5 a weaker candidate took a place a stronger one deserved.

The formula adds experience and skill coverage separately, so long experience can lift a candidate who has fewer required skills above one the rubric grades higher. The pools hold only 6 candidates, so one swap changes NDCG@5 a lot.

## Note on the labels

The pack's rubric describes grades 0 to 3, but the labels contain only {0: 61, 1: 49, 2: 10} (grade: number of pairs), because no candidate here meets the grade 3 condition.

The labels come from this rule, which depends mostly on skill coverage. That is why the simple keyword baseline and the coverage-heavy tuned weights score highest, above the default 50/30/20 formula.
