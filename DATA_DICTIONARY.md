# Data dictionary
CSV headers and representative values are shown below. IDs are join keys, not predictive features. Numeric zeros are observed zero, not missing data. Dates are ISO format; currency is fictional USD. Multi-value fields use |.

## resumes
- `resume_id`: e.g. `R001`
- `text`: e.g. `Anonymous candidate R001
Relevant experience: 5 years
Skills: sql, python, linux.
Project: Built a documented internal tool and tested its behaviour with sample inputs.`
- `split`: e.g. `train`

## jobs
- `job_id`: e.g. `J1`
- `title`: e.g. `Data Analyst`
- `required_skills`: e.g. `python|sql|excel|statistics`
- `minimum_years`: e.g. `2`
- `description`: e.g. `Data Analyst. Build reliable systems, explain your decisions and collaborate. Required skills: python, sql, excel, statistics. At least 2 years relevant experience.`

## relevance
- `job_id`: e.g. `J1`
- `resume_id`: e.g. `R001`
- `relevance_grade`: e.g. `1`

## skill_aliases
- `alias`: e.g. `JS`
- `canonical`: e.g. `javascript`

See README for target, units, split and leakage rules.
