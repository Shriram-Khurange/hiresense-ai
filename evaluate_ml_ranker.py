import argparse
import json
from pathlib import Path

from ml_ranker import evaluate_supervised

parser = argparse.ArgumentParser(description="Evaluate the HireSense supervised ranking experiment")
parser.add_argument("--split", choices=["validation", "test"], default="test")
args = parser.parse_args()
result = evaluate_supervised(args.split)
Path("reports").mkdir(exist_ok=True)
Path(f"reports/{args.split}_supervised_ml_evaluation.json").write_text(
    json.dumps({k: v for k, v in result.items() if k not in ("predictions", "explanations")}, indent=2),
    encoding="utf-8",
)
Path(f"reports/{args.split}_supervised_ml_predictions.csv").write_text(
    "job_id,job_title,resume_id,baseline_score,ml_score,relevance_grade_for_evaluation_only\n" +
    "".join(
        f'"{r["job_id"]}","{r["job_title"]}","{r["resume_id"]}",{r["baseline_score"]},{r["ml_score"]},{r["relevance_grade_for_evaluation_only"]}\n'
        for r in result["predictions"]
    ), encoding="utf-8",
)
print(json.dumps({k: v for k, v in result.items() if k not in ("predictions", "explanations")}, indent=2))
